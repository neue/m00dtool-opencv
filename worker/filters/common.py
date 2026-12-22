"""What the detector nodes share: boxes, masks, outlines, the number outputs and the
status text that box_body.py reads back.

Boxes are (x, y, w, h) in the pixels of the image as sent; status and number outputs give
them in full-resolution pixels."""

import hashlib

import cv2
import numpy as np

from pixels import Colour, srgb_decode, srgb_encode, to8

from .blur import gaussian

LISTED = 32  # things whose coordinates the status spells out; all of them are masked
# Straight linear colours of the outlines: the chosen ones, and the rest.
CHOSEN = (0.0, 1.0, 0.1)
OTHER = (0.25, 0.25, 0.25)

_last = {}  # (node, input digest) -> status, to show while the image is worked on again


def shown(src):
    """The image as something to look at: linear RGB with what is see-through over black
    or white, whichever its own colours stand out against, so that flat text or a shape
    cut out of its background can still be seen."""
    alpha = np.clip(src[..., 3], 0.0, 1.0)
    if (alpha >= 1.0).all():
        return src[..., :3]
    light = float((Colour(src, "Gamma").luma() * alpha).sum()) > 0.5 * float(alpha.sum())
    return src[..., :3] if light else src[..., :3] + (1.0 - alpha)[..., None]


def bgr8(src):
    """The image as a network or a reader wants it: 8-bit, sRGB encoded, BGR."""
    rgb = to8(srgb_encode(np.ascontiguousarray(shown(src), np.float32)))
    return np.ascontiguousarray(rgb[..., ::-1])


def resized(picture, shrink):
    """A picture scaled by `shrink`, at least one pixel a side."""
    height, width = picture.shape[:2]
    if shrink == 1.0:
        return picture
    size = (max(1, round(width * shrink)), max(1, round(height * shrink)))
    how = cv2.INTER_AREA if shrink < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(picture, size, interpolation=how).reshape(size[1], size[0], *picture.shape[2:])


def overlap(a, b):
    """How much of the smaller box lies in the other."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min(a[2] * a[3], b[2] * b[3])


def grown(box, amount):
    """The box scaled about its centre by `1 + amount`, in whole pixels. It may reach
    past the image: drawing cuts it there, which keeps an ellipse's shape."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    w, h = w * (1 + amount), h * (1 + amount)
    left, top = round(cx - w / 2), round(cy - h / 2)
    return left, top, round(cx + w / 2) - left, round(cy + h / 2) - top


def inside(box, width, height):
    """The part of the box on the image."""
    x, y, w, h = box
    left, top = max(0, x), max(0, y)
    return left, top, max(0, min(width, x + w) - left), max(0, min(height, y + h) - top)


def full_size(box, scale):
    """A box in full-resolution pixels."""
    return tuple(round(v / scale) for v in box)


def draw_shape(canvas, box, shape, value, thickness):
    """A rectangle or an ellipse on a box of whole pixels; filled for thickness -1."""
    x, y, w, h = box
    if w == 0 or h == 0:
        return
    if shape == "Ellipse":
        # In sixteenths of a pixel, so that the ellipse sits on the box exactly.
        centre = (int(round((x + w / 2 - 0.5) * 16)), int(round((y + h / 2 - 0.5) * 16)))
        axes = (int(round((w / 2) * 16)), int(round((h / 2) * 16)))
        cv2.ellipse(canvas, centre, axes, 0, 0, 360, value, thickness, cv2.LINE_AA, 4)
    else:
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), value, thickness)


def mask_image(coverage):
    """A mask output from coverage (h, w) 0..1. m00d reads a mask as it is shown (grey
    128 is 50 %), so coverage is stored encoded; alpha is 1."""
    coverage = np.ascontiguousarray(coverage, np.float32)
    mask = np.ones((*coverage.shape, 4), np.float32)
    mask[..., :3] = srgb_decode(coverage)[..., None]
    return mask


def soften(request, coverage):
    """Coverage with the node's `feather` and `invert` params applied."""
    feather = max(0.0, request.number("feather"))
    if feather > 0:
        coverage = gaussian(coverage, feather, feather).reshape(coverage.shape)
    if request.flag("invert"):
        coverage = 1.0 - coverage
    return np.clip(coverage, 0.0, 1.0)


def cutout(src, coverage):
    """The image kept where coverage is 1 and transparent where it is 0 (premultiplied)."""
    return np.ascontiguousarray(src * coverage[..., None], np.float32)


def outlined(src, shapes, chosen, draw):
    """The image with every shape outlined and numbered from 1, the chosen ones on top.
    `draw(canvas, shape, thickness)` outlines one shape in 255 and returns the (x, y) on
    the image to number it at."""
    height, width = src.shape[:2]
    out = np.array(src, dtype=np.float32)
    thickness = max(1, round(max(width, height) / 400))
    text_size = max(0.6, max(width, height) / 1200)
    for colour, wanted in ((OTHER, False), (CHOSEN, True)):
        canvas = np.zeros((height, width), np.uint8)
        for number, shape in enumerate(shapes, 1):
            if (number in chosen) != wanted:
                continue
            x, y = draw(canvas, shape, thickness)
            baseline = y - 2 * thickness if y > 30 * text_size else y + round(26 * text_size)
            cv2.putText(canvas, str(number), (int(x) + 2 * thickness, int(baseline)),
                        cv2.FONT_HERSHEY_SIMPLEX, text_size, 255, thickness, cv2.LINE_AA)
        drawn = canvas > 0
        coverage = (canvas[drawn].astype(np.float32) / 255.0)[:, None]
        out[drawn] = out[drawn] * (1.0 - coverage) + np.float32((*colour, 1.0)) * coverage
    return out


def overlay(src, boxes, chosen, shape):
    """The image with every box outlined as `shape` and numbered."""
    height, width = src.shape[:2]

    def draw(canvas, box, thickness):
        draw_shape(canvas, box, shape, 255, thickness)
        return inside(box, width, height)[:2]

    return outlined(src, boxes, chosen, draw)


def choose(request, key, count):
    """The number the param asks for (0 is all of them) and the set of chosen numbers."""
    wanted = max(0, request.integer(key, 0))
    everyone = set(range(1, count + 1))
    return wanted, everyone if wanted == 0 else {wanted} & everyone


def numbers_of(boxes, wanted):
    """The number outputs x, y, width, height and count: box `wanted`, or the first for
    0. With no such box they are no value, so that what they are wired to keeps its own."""
    number = max(wanted, 1)
    box = boxes[number - 1] if number <= len(boxes) else (None,) * 4
    return {**dict(zip(("x", "y", "width", "height"), box)), "count": len(boxes)}


def plural(count, noun):
    return f"{count} {noun}{'' if count == 1 else 's'}"


def describe(noun, boxes, wanted, labels=None):
    """The status text, which box_body.py reads back: how many, which was chosen, and
    each box (given in full-resolution pixels) with its label if it has one (letters,
    digits, spaces and hyphens)."""
    head = plural(len(boxes), noun)
    if wanted > len(boxes):
        head = f"{noun} {wanted} not found, {head}"
    elif wanted > 0:
        head = f"{head}, chose #{wanted}"
    numbers = list(range(1, min(len(boxes), LISTED) + 1))
    if LISTED < wanted <= len(boxes):
        numbers.append(wanted)
    parts = []
    for number in numbers:
        x, y, w, h = boxes[number - 1]
        label = f" {labels[number - 1]}" if labels else ""
        parts.append(f"#{number} {x},{y} {w}x{h}{label}")
    return f"{head}: {'; '.join(parts)}" if parts else head


def _digest(src):
    return hashlib.sha1(np.ascontiguousarray(src[::8, ::8]).tobytes()).hexdigest()


def show_last(request, src):
    """Call before slow work: while this image is looked at again, the node shows what it
    found last time, marked, so that the old numbers are not read as the new ones."""
    last = _last.get((request.node, _digest(src)))
    if last is not None:
        head, colon, rest = last.partition(":")
        request.progress(0.0, f"{head} (updating){colon}{rest}")


def publish(request, src, status):
    request.status = status
    if len(_last) >= 32:
        _last.clear()
    _last[(request.node, _digest(src))] = status


def expanded(coverage, pixels):
    """Coverage grown by `pixels` (shrunk for a negative value), edges kept soft."""
    radius = int(round(abs(pixels)))
    if radius == 0:
        # A distance that is on stays at least one pixel in a small preview.
        radius = 1 if abs(pixels) > 0.0 else 0
    if radius == 0:
        return coverage
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    operation = cv2.dilate if pixels > 0 else cv2.erode
    return operation(np.ascontiguousarray(coverage, np.float32), element).reshape(coverage.shape)


def bounds(coverage, scale):
    """The number outputs x, y, width and height of what is more than half covered, in
    full-resolution pixels; no value when nothing is."""
    over = coverage > 0.5
    columns, rows = np.flatnonzero(over.any(axis=0)), np.flatnonzero(over.any(axis=1))
    if not columns.size:
        return dict.fromkeys(("x", "y", "width", "height"))
    box = (columns[0], rows[0], columns[-1] + 1 - columns[0], rows[-1] + 1 - rows[0])
    return dict(zip(("x", "y", "width", "height"), full_size((int(v) for v in box), scale)))

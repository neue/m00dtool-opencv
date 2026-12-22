"""Point or box segmentation with EfficientSAM (node select-object).

The point or box is the prompt; the model gives three masks and how good it takes each to
be, and the best one is used. Image outputs: the mask, the cutout, and the image with the
selection tinted and the prompt drawn on it, which the node's body (select_body.py) shows
and takes clicks on. The status starts with the image's full size, which the body needs
to turn a click into pixels."""

import hashlib

import cv2
import numpy as np

import models
from pixels import srgb_encode, to8

from . import node
from .common import CHOSEN, bounds, cutout, expanded, mask_image, shown, soften

SIDE = 1024  # what the model is run at, whatever the image's size and shape
PLACES = 6  # points the model's prompt has room for; unused ones are labelled -1
SPECK = 0.01  # a piece of the mask this small beside the largest one is noise
_net = None
_last = (None, None)  # what the model was last asked, and its mask


def net():
    global _net
    if _net is None:
        _net = cv2.dnn.readNet(models.path("efficientsam"))
    return _net


def picture(src):
    """The image as the model takes it: SIDE square, 8-bit sRGB, RGB."""
    how = cv2.INTER_AREA if max(src.shape[:2]) > SIDE else cv2.INTER_LINEAR
    small = cv2.resize(src, (SIDE, SIDE), interpolation=how)
    return to8(srgb_encode(np.ascontiguousarray(shown(small), np.float32)))


def prompt(request, width, height):
    """The prompt in the image's pixels as (points, labels), or None when it is off the
    image. A negative x or y (-1, scaled with the preview) is the middle of that axis."""
    x, y = request.number("x", -1.0), request.number("y", -1.0)
    if request.text("prompt", "Point") != "Box":
        x = x if x >= 0 else width / 2
        y = y if y >= 0 else height / 2
        # A preview rounds the image's size, so the last pixel may land just outside.
        if x >= width + 1 or y >= height + 1:
            return None
        return [(min(x, width - 0.5), min(y, height - 0.5))], [1]
    w, h = request.number("width", 256.0), request.number("height", 256.0)
    left = x if x >= 0 else (width - w) / 2
    top = y if y >= 0 else (height - h) / 2
    right, bottom = min(left + w, width), min(top + h, height)
    left, top = max(left, 0.0), max(top, 0.0)
    if right <= left or bottom <= top:
        return None
    return [(left, top), (right, bottom)], [2, 3]  # the model's two box corners


def despeckle(logits):
    """Drops the stray specks, which would stretch the selection's x, y, width and height."""
    _, pieces, stats, _ = cv2.connectedComponentsWithStats((logits > 0).astype(np.uint8))
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size:
        logits[np.isin(pieces, np.flatnonzero(areas < SPECK * areas.max()) + 1)] = -1.0
    return logits


def segment(rgb, points, labels):
    """The model's best mask for a prompt given on the SIDE square: logits, inside above
    0. The last one is kept, so that growing or feathering does not run the model again."""
    global _last
    coords = np.zeros((1, 1, PLACES, 2), np.float32)
    kinds = np.full((1, 1, PLACES, 1), -1.0, np.float32)
    coords[0, 0, : len(points)] = points
    kinds[0, 0, : len(labels), 0] = labels
    asked = hashlib.sha1(rgb.tobytes() + coords.tobytes() + kinds.tobytes()).digest()
    if _last[0] != asked:
        network = net()
        network.setInput(cv2.dnn.blobFromImage(rgb.astype(np.float32) / 255.0), "batched_images")
        network.setInput(coords, "batched_point_coords")
        network.setInput(kinds, "batched_point_labels")
        masks, scores = network.forward(["output_masks", "iou_predictions"])
        _last = (asked, despeckle(np.array(masks[0, 0, int(np.argmax(scores[0, 0]))])))
    return _last[1]


def select(request, src, prompted):
    """Coverage of the selected thing, at the image's size."""
    height, width = src.shape[:2]
    points, labels = prompted
    rgb = picture(src)
    request.check_cancelled()
    logits = segment(rgb, [(x * SIDE / width, y * SIDE / height) for x, y in points], labels)
    full = cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)
    # Cut where the logits cross 0, with about a pixel of softness, and 0 outside.
    return np.clip(full.reshape(height, width) * 2.0 + 0.5, 0.0, 1.0)


def drawn(src, coverage, prompted):
    """The image with the selection tinted and the point or box drawn on it."""
    height, width = src.shape[:2]
    out = np.array(src, np.float32)
    tint = np.float32(CHOSEN) * out[..., 3:]
    out[..., :3] += (tint - out[..., :3]) * (coverage * 0.5)[..., None]
    if prompted is None:
        return out
    points, labels = prompted
    # Sized by the image, to be seen on the body's small preview too.
    line = max(1, round(max(width, height) / 300))
    radius = max(3, round(max(width, height) / 90))
    corners = [(int(x), int(y)) for x, y in points]
    # Black under white shows on anything.
    for value, extra in ((0.0, 2 * line), (1.0, 0)):
        canvas = np.zeros((height, width), np.uint8)
        if labels == [1]:
            cv2.circle(canvas, corners[0], radius + extra // 2, 255, -1, cv2.LINE_AA)
        else:
            (left, top), (right, bottom) = corners
            cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), 255, line + extra)
        marked = canvas > 0
        weight = (canvas[marked].astype(np.float32) / 255.0)[:, None]
        out[marked] = out[marked] * (1.0 - weight) + np.float32((value,) * 3 + (1.0,)) * weight
    return out


@node("select-object")
def select_object(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    scale = request.scale if request.scale > 0 else 1.0
    size = f"{round(width / scale)}x{round(height / scale)} image"
    prompted = prompt(request, width, height)

    coverage = np.zeros((height, width), np.float32)
    if prompted is not None:
        # Also gives the body the size while the model works.
        request.progress(0.0, f"{size}, selecting")
        coverage = select(request, src, prompted)
    coverage = expanded(coverage, request.number("expand"))
    # Measured before feather and invert, which are about the mask, not the thing.
    box = request.values = bounds(coverage, scale)
    coverage = soften(request, coverage)
    if prompted is None:
        request.status = f"{size}, prompt outside it"
    elif box["x"] is None:
        request.status = f"{size}, nothing selected"
    else:
        request.status = f"{size}, {box['width']}x{box['height']} at {box['x']},{box['y']}"
    return mask_image(coverage), cutout(src, coverage), drawn(src, coverage, prompted)

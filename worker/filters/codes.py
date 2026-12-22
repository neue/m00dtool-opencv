"""Reading QR codes (node read-qr).

A code that is located but cannot be read still counts, is masked, boxed and has its box
on the number outputs; only its text is no value."""

import cv2
import numpy as np

from pixels import srgb_encode, to8

from . import node
from .common import (choose, describe, full_size, inside, mask_image, numbers_of, outlined,
                     publish, show_last, soften)


def grey_over(src, backdrop):
    """8-bit grey of the image over white (1) or black (0). Codes are often saved with a
    transparent background, where the colour alone says nothing."""
    alpha = np.clip(src[..., 3:4], 0.0, 1.0)
    rgb = np.ascontiguousarray(src[..., :3] + (1.0 - alpha) * np.float32(backdrop))
    encoded = to8(srgb_encode(rgb))
    return cv2.cvtColor(encoded, cv2.COLOR_RGB2GRAY).reshape(src.shape[:2])


def text_of(data):
    """The bytes of a code as text: UTF-8; or else Shift-JIS when it gives Japanese kana;
    or else Latin-1, the QR standard's own default, which takes any bytes."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        japanese = data.decode("cp932")
    except UnicodeDecodeError:
        japanese = ""
    if any("\u3040" <= letter <= "\u30ff" for letter in japanese):
        return japanese
    return data.decode("latin-1")


def read(detector, grey):
    """(quad, bytes) of every code the detector locates; b"" for one it cannot read."""
    try:
        _, texts, points = detector.detectAndDecodeBytesMulti(grey)[:3]
    except cv2.error:
        # A code that breaks the decoder takes the whole answer with it: locate them and
        # read them one by one.
        texts, points = read_each(detector, grey)
    if points is None:
        return []
    texts = list(texts) + [b""] * len(points)
    return [(np.float32(quad).reshape(4, 2), bytes(data)) for quad, data in zip(points, texts)]


def read_each(detector, grey):
    try:
        points = detector.detectMulti(grey)[1]
    except cv2.error:
        return [], None
    texts = []
    for quad in points if points is not None else ():
        try:
            texts.append(detector.decodeBytes(grey, quad[None])[0] or b"")
        except cv2.error:
            texts.append(b"")
    return texts, points


def read_curved(grey, quad=None):
    """(quad, bytes) of one code on a bent surface: the one at `quad`, or any."""
    detector = cv2.QRCodeDetector()
    try:
        if quad is None:
            text, points, _ = detector.detectAndDecodeCurved(grey)
        else:
            text, points = detector.decodeCurved(grey, quad[None])[0], quad
    except (cv2.error, UnicodeError):
        return None
    if not text or points is None:
        return None
    return np.float32(points).reshape(4, 2), text.encode("utf-8", "replace")


def merged(found):
    """One entry per code, as (quad, bytes, grey it was seen in). The same code comes
    from several detectors; a read one stands for it."""
    kept = []
    for quad, data, grey in sorted(found, key=lambda code: not code[1]):  # read ones first
        if not np.isfinite(quad).all():
            continue
        hull = cv2.convexHull(quad)
        area = cv2.contourArea(hull)
        if area < 64.0:
            continue
        centre = tuple(float(v) for v in quad.mean(axis=0))
        for other, _, _ in kept:
            other_hull = cv2.convexHull(other)
            middle = tuple(float(v) for v in other.mean(axis=0))
            if (cv2.pointPolygonTest(other_hull, centre, False) >= 0
                    or cv2.pointPolygonTest(hull, middle, False) >= 0):
                break
            # An unread outline across a read code is a wrong grouping of its corners.
            if not data:
                shared = cv2.intersectConvexConvex(hull, other_hull)[0]
                if shared > 0.1 * min(area, cv2.contourArea(other_hull)):
                    break
        else:
            kept.append((quad, data, grey))
    return kept


def detect(request, src):
    """Codes as (quad, bytes), the largest first."""
    if min(src.shape[:2]) < 21:  # a code is at least 21 modules a side
        return []
    # A light code on a dark page is read from the negative.
    greys = [grey_over(src, 1.0)]
    if request.flag("try_inverted", True):
        greys.append(255 - grey_over(src, 0.0))

    cv2.setRNGSeed(0)  # the detectors cluster with OpenCV's random numbers
    found = []
    for grey in greys:
        # Each of the two reads codes that the other misses.
        for detector in (cv2.QRCodeDetector(), cv2.QRCodeDetectorAruco()):
            request.check_cancelled()
            found += [(quad, data, grey) for quad, data in read(detector, grey)]
    codes = merged(found)

    # Last resort, for codes on bent surfaces.
    bent = []
    for quad, data, grey in codes:
        if not data:
            request.check_cancelled()
            again = read_curved(grey, quad)
            if again:
                bent.append((*again, grey))
    if not bent and not any(data for _, data, _ in codes):
        for grey in greys:
            request.check_cancelled()
            again = read_curved(grey)
            if again:
                bent.append((*again, grey))
                break
    if bent:
        codes = merged(bent + codes)

    return sorted(((quad, data) for quad, data, _ in codes),
                  key=lambda c: (-cv2.contourArea(cv2.convexHull(c[0])),
                                 float(c[0][:, 1].min()), float(c[0][:, 0].min())))


def box_of(quad):
    """The pixels a quad spans; the detectors give the outermost pixels themselves."""
    left, top = (int(v) for v in np.rint(quad.min(axis=0)))
    right, bottom = (int(v) for v in np.rint(quad.max(axis=0)))
    return left, top, right - left + 1, bottom - top + 1


@node("read-qr")
def read_qr(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    show_last(request, src)

    codes = detect(request, src)
    wanted, chosen = choose(request, "code", len(codes))
    scale = request.scale if request.scale > 0 else 1.0
    seen = [full_size(inside(box_of(quad), width, height), scale) for quad, _ in codes]
    number = max(wanted, 1)
    data = codes[number - 1][1] if number <= len(codes) else b""
    request.values = {**numbers_of(seen, wanted), "text": text_of(data) if data else None}
    labels = ["read" if data else "unreadable" for _, data in codes]
    publish(request, src, describe("code", seen, wanted, labels))

    amount = 1.0 + request.number("grow")
    coverage = np.zeros((height, width), np.uint8)
    for picked in sorted(chosen):
        quad = codes[picked - 1][0]
        centre = quad.mean(axis=0)
        hull = cv2.convexHull(np.float32(centre + (quad - centre) * amount))
        cv2.fillConvexPoly(coverage, np.int32(np.rint(hull * 16)), 255, cv2.LINE_AA, 4)
    coverage = soften(request, coverage.astype(np.float32) / 255.0)

    def draw(canvas, quad, thickness):
        points = np.int32(np.rint(quad))
        cv2.polylines(canvas, [points], True, 255, thickness, cv2.LINE_AA)
        left, top = points.min(axis=0)
        return min(max(int(left), 0), width - 1), min(max(int(top), 0), height - 1)

    return mask_image(coverage), outlined(src, [quad for quad, _ in codes], chosen, draw)

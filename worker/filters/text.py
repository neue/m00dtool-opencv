"""Text detection with PaddleOCR's PP-OCRv3 detector, run by OpenCV's DB model. It finds
lines of text, also turned ones; it does not read them.

A line is a quadrilateral, which the mask and the outlines follow. The numbers and the
status give its upright bounding box."""

import cv2
import numpy as np

import models

from . import node
from .common import (bgr8, choose, describe, full_size, inside, mask_image, numbers_of,
                     outlined, publish, resized, show_last, soften)

# ImageNet's statistics, applied to BGR as PaddleOCR does.
MEAN = (123.675, 116.28, 103.53)
SPREAD = (0.229, 0.224, 0.225)
_net = None


def network():
    global _net
    if _net is None:
        net = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(models.path("text")))
        net.setBinaryThreshold(0.3)
        net.setMaxCandidates(1000)
        net.setInputMean(MEAN)
        net.setInputScale(tuple(1.0 / 255.0 / s for s in SPREAD))
        _net = net
    return _net


def upright(quad):
    """The box (x, y, w, h) in whole pixels around a quadrilateral."""
    left, top = np.floor(quad.min(axis=0)).astype(int).tolist()
    right, bottom = np.ceil(quad.max(axis=0)).astype(int).tolist()
    return left, top, right - left, bottom - top


def reading_order(quads):
    """Top to bottom, then left to right. A line whose centre is within half its own
    thickness of a row's is in that row."""
    rows = []  # (centre of its first line, lines)
    for quad in sorted(quads, key=lambda q: (q[:, 1].mean(), q[:, 0].mean())):
        thickness = min(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
        centre = quad[:, 1].mean()
        if rows and centre - rows[-1][0] < thickness / 2:
            rows[-1][1].append(quad)
        else:
            rows.append((centre, [quad]))
    return [quad for _, row in rows for quad in sorted(row, key=lambda q: q[:, 0].mean())]


def detect(request, src):
    """Lines of text as (4, 2) float32 corners in the image's pixels, in reading order."""
    height, width = src.shape[:2]
    # The longer side becomes `detect_size`, up or down, so that a preview and the full
    # render show the network about the same picture. A tiny image is not blown up to it.
    size = max(32, request.integer("detect_size", 736))
    small = resized(bgr8(src), min(4.0, size / max(width, height)))
    rows, columns = small.shape[:2]
    # The network takes sides that are multiples of 32: padded with the mean colour, not
    # stretched.
    wide, high = (columns + 31) // 32 * 32, (rows + 31) // 32 * 32
    canvas = cv2.copyMakeBorder(small, 0, high - rows, 0, wide - columns, cv2.BORDER_CONSTANT,
                                value=[round(v) for v in MEAN])

    net = network()
    net.setInputSize(wide, high)
    net.setPolygonThreshold(request.number("confidence", 0.5))
    net.setUnclipRatio(request.number("spread", 1.6))
    request.check_cancelled()
    found, _ = net.detect(canvas)
    request.check_cancelled()

    back = np.float32((width / columns, height / rows))
    quads = [np.float32(quad).reshape(4, 2) * back for quad in found]
    return reading_order([q for q in quads if all(inside(upright(q), width, height)[2:])])


@node("text-detect")
def text_detect(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    show_last(request, src)

    quads = detect(request, src)
    wanted, chosen = choose(request, "line", len(quads))
    scale = request.scale if request.scale > 0 else 1.0
    seen = [full_size(inside(upright(quad), width, height), scale) for quad in quads]
    request.values = numbers_of(seen, wanted)
    publish(request, src, describe("line", seen, wanted))

    coverage = np.zeros((height, width), np.uint8)
    for number in chosen:
        # In sixteenths of a pixel; one at a time, so that lines that cross stay filled.
        cv2.fillConvexPoly(coverage, np.int32(np.rint(quads[number - 1] * 16)), 255,
                           cv2.LINE_AA, 4)
    coverage = soften(request, coverage.astype(np.float32) / 255.0)

    def draw(canvas, quad, thickness):
        cv2.polylines(canvas, [np.int32(np.rint(quad))], True, 255, thickness, cv2.LINE_AA)
        # At the line's own corner: that of its upright box can be far from a turned line.
        x, y = quad[np.argmin(quad.sum(axis=1))]
        return max(0, min(width - 1, int(x))), max(0, min(height - 1, int(y)))

    return mask_image(coverage), outlined(src, quads, chosen, draw)

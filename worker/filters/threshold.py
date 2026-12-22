"""Black and white by threshold, on straight luma in the node's domain."""

import cv2
import numpy as np

from pixels import REPLICATE, Colour, pixel_radius, to8

from . import node


def black_and_white(colour, white, invert):
    out = white.astype(np.float32)
    return colour.compose(1.0 - out if invert else out)


@node("threshold")
def threshold(request):
    src = request.inputs["image"]
    colour = Colour(src, request.domain)
    luma = colour.luma()
    method = request.text("method", "Manual")
    level = request.number("level", 0.5)
    if method != "Manual":
        covered = luma[colour.covered]
        if covered.size:
            kind = cv2.THRESH_OTSU if method == "Otsu" else cv2.THRESH_TRIANGLE
            found, _ = cv2.threshold(to8(covered).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | kind)
            level = (found + 0.5) / 255.0
    request.status = f"level {level:.3f}"
    return black_and_white(colour, luma > level, request.flag("invert"))


@node("adaptive-threshold")
def adaptive_threshold(request):
    """White where a pixel is brighter than its surroundings less `offset`. OpenCV's own
    takes 8 bits; this is the same rule on floats, with its filters."""
    src = request.inputs["image"]
    colour = Colour(src, request.domain)
    luma = colour.luma()
    radius = max(1, pixel_radius(request.number("radius")))
    size = 2 * radius + 1
    if request.text("method") == "Mean":
        local = cv2.boxFilter(luma, -1, (size, size), borderType=REPLICATE)
    else:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8  # as cv2.adaptiveThreshold has it
        local = cv2.GaussianBlur(luma, (size, size), sigma, borderType=REPLICATE)
    white = luma > local.reshape(luma.shape) - request.number("offset")
    return black_and_white(colour, white, request.flag("invert"))

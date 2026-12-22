"""Edges and relief, found on straight colour in the node's domain. A full step from
black to white counts as 1."""

import math

import cv2
import numpy as np

from pixels import REPLICATE, Colour, blend, pixel_radius, to8

from . import node
from .blur import gaussian

# What OpenCV's Sobel gives across a step of 1, by aperture.
SOBEL_STEP = {3: 4.0, 5: 48.0, 7: 640.0}


@node("canny")
def canny(request):
    src = request.inputs["image"]
    colour = Colour(src, request.domain)
    grey = colour.luma()
    sigma = max(0.0, request.number("blur"))
    if sigma > 0:
        grey = gaussian(grey, sigma, sigma)
    aperture = int(request.text("aperture", "3"))
    unit = SOBEL_STEP[aperture] * 255.0
    low, high = sorted((request.number("low"), request.number("high")))
    edges = cv2.Canny(
        to8(grey), low * unit, high * unit, apertureSize=aperture, L2gradient=request.flag("l2")
    )
    thickness = pixel_radius(request.number("thickness", 1.0))
    if thickness > 1:
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
        edges = cv2.dilate(edges, shape)
    out = edges.astype(np.float32) / 255.0
    if request.flag("invert"):
        out = 1.0 - out
    return colour.compose(out)


@node("gradient-edges")
def gradient_edges(request):
    """Sobel, Scharr or Laplacian magnitude: soft edges, not Canny's thin ones."""
    src = request.inputs["image"]
    colour = Colour(src, request.domain)
    image = colour.rgb if request.flag("per_channel") else colour.luma()
    sigma = max(0.0, request.number("blur"))
    if sigma > 0:
        image = gaussian(image, sigma, sigma)
    operator = request.text("derivative", "Sobel")
    if operator == "Laplacian":
        size = cv2.Laplacian(image, cv2.CV_32F, ksize=1, borderType=REPLICATE)
        size = np.abs(size).reshape(image.shape)
    else:
        if operator == "Scharr":
            derive = lambda dx, dy: cv2.Scharr(image, cv2.CV_32F, dx, dy, borderType=REPLICATE)
            step = 16.0
        else:
            derive = lambda dx, dy: cv2.Sobel(
                image, cv2.CV_32F, dx, dy, ksize=3, borderType=REPLICATE
            )
            step = SOBEL_STEP[3]
        size = cv2.magnitude(derive(1, 0), derive(0, 1)).reshape(image.shape) / step
    out = size * np.float32(request.number("strength", 1.0))
    if request.flag("invert"):
        out = 1.0 - out
    return colour.compose(out)


def shifted(image, dx, dy):
    """`image` sampled `(dx, dy)` pixels away."""
    height, width = image.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=REPLICATE,
    ).reshape(image.shape)


@node("emboss")
def emboss(request):
    """A relief lit from `angle`, clockwise on screen: what rises towards the light is
    bright. It is the difference of the image shifted both ways."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    angle = request.number("angle")
    distance = max(0.0, request.number("distance"))
    dx, dy = distance * math.cos(angle), distance * math.sin(angle)  # towards the light
    keep = request.text("style") == "Colour"
    image = colour.rgb if keep else colour.luma()
    relief = (shifted(image, -dx, -dy) - shifted(image, dx, dy)) * np.float32(
        request.number("strength", 1.0)
    )
    if keep:
        out = colour.rgb + relief
    else:
        out = np.repeat((0.5 + relief)[..., None], 3, axis=2)
    return colour.compose(blend(colour.rgb, out, mix))

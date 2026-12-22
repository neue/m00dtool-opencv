"""Morphology: a geometric operation, so on premultiplied linear values."""

import cv2
import numpy as np

from pixels import REPLICATE, blend, pixel_radius

from . import node

SHAPES = {"Ellipse": cv2.MORPH_ELLIPSE, "Rectangle": cv2.MORPH_RECT, "Cross": cv2.MORPH_CROSS}
OPERATIONS = {
    "Erode": cv2.MORPH_ERODE,
    "Dilate": cv2.MORPH_DILATE,
    "Open": cv2.MORPH_OPEN,
    "Close": cv2.MORPH_CLOSE,
    "Gradient": cv2.MORPH_GRADIENT,
    "Top hat": cv2.MORPH_TOPHAT,
    "Black hat": cv2.MORPH_BLACKHAT,
}
# These give a difference of two images, which of alpha would be see-through nearly
# everywhere. They keep the input's alpha and work on colour.
DIFFERENCES = {"Gradient", "Top hat", "Black hat"}


@node("morphology")
def morphology(request):
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    name = request.text("operation", "Erode")
    scaled = request.number("radius")
    radius = pixel_radius(scaled)
    iterations = max(1, request.integer("iterations", 1))
    if radius and request.scale < 1:
        # A preview's radius is rounded, or held at 1. Repeating it would repeat that
        # error, so the preview goes for the full render's total reach instead.
        reach = pixel_radius(scaled / request.scale) * iterations * request.scale
        iterations = max(1, int(round(reach / radius)))
    kernel = cv2.getStructuringElement(
        SHAPES.get(request.text("shape"), cv2.MORPH_ELLIPSE), (2 * radius + 1, 2 * radius + 1)
    )
    image = np.ascontiguousarray(src[..., :3]) if name in DIFFERENCES else src
    out = cv2.morphologyEx(
        image,
        OPERATIONS.get(name, cv2.MORPH_ERODE),
        kernel,
        iterations=iterations,
        borderType=REPLICATE,
    ).reshape(image.shape)
    if name in DIFFERENCES:
        out = np.dstack((out, src[..., 3]))
    return blend(src, out, mix)

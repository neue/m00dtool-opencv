"""Inpainting: fills what the mask marks from what surrounds it."""

import cv2
import numpy as np

from pixels import ALPHA_EPSILON, luma, pixel_radius, sanitize, srgb_decode, srgb_encode

from . import node


def regions(hole, reach):
    """The parts of the hole that can be filled apart from each other, each as a window of
    the image, the hole in it, and the known pixels within `reach` of that hole."""
    square = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * reach + 1, 2 * reach + 1))
    around = cv2.dilate(hole, square)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(around)
    for label in range(1, count):
        x, y, width, height = stats[label, :4]
        window = (slice(y, y + height), slice(x, x + width))
        inside = labels[window] == label
        marked = hole[window] != 0
        yield window, (inside & marked).astype(np.uint8), inside & ~marked


def telea(plane, hole, known, radius):
    """`cv2.inpaint`'s Telea method, which gives garbage on floats (OpenCV 4.14), at 16
    bits spread over the range of the `known` pixels around the hole."""
    low, high = float(plane[known].min()), float(plane[known].max())
    if high - low < 1e-7:
        return np.full_like(plane, low)
    scaled = np.clip((plane - low) * (65535.0 / (high - low)), 0.0, 65535.0)
    filled = cv2.inpaint(np.rint(scaled).astype(np.uint16), hole, radius, cv2.INPAINT_TELEA)
    return filled.astype(np.float32) * ((high - low) / 65535.0) + low


def marks(mask):
    """How strongly each pixel of the mask marks, as the eye reads it: the encoded luma of
    its colour, so mid grey is 0.5, times its coverage."""
    alpha = mask[..., 3]
    divisor = np.where(np.abs(alpha) > ALPHA_EPSILON, alpha, 1.0)
    colour = srgb_encode(mask[..., :3] / divisor[..., None])
    return np.ascontiguousarray(luma(colour, "Gamma") * np.clip(alpha, 0.0, 1.0))


@node("inpaint")
def inpaint(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    marked = marks(sanitize(request.inputs["mask"]))
    if marked.shape != (height, width):
        marked = cv2.resize(marked, (width, height), interpolation=cv2.INTER_LINEAR)
        marked = marked.reshape(height, width)
    hole = (marked > request.number("threshold", 0.5)).astype(np.uint8)
    grow = pixel_radius(request.number("grow"))
    if grow:
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        hole = cv2.dilate(hole, shape)
    count = int(np.count_nonzero(hole))
    request.status = f"{count} pixels filled"
    if count == 0:
        return src
    if count == hole.size:
        request.status = "the mask covers everything: nothing to fill from"
        return src

    radius = max(1, pixel_radius(request.number("radius")))
    method = request.text("method", "Telea")
    parts = list(regions(hole, radius + 2)) if method == "Telea" else []
    out = np.array(src, dtype=np.float32)
    for channel in range(4):
        request.check_cancelled()
        request.progress(channel / 4)
        plane = np.ascontiguousarray(src[..., channel])
        if method != "Telea":  # Navier-Stokes is sound on floats.
            filled = cv2.inpaint(plane, hole, radius, cv2.INPAINT_NS)
            out[..., channel] = np.where(hole != 0, filled, plane)
            continue
        if channel < 3:  # colour in perceptual steps, alpha as it is
            plane = srgb_encode(plane)
        for window, part, known in parts:
            request.check_cancelled()
            filled = telea(plane[window], part, known, radius)[part != 0]
            out[..., channel][window][part != 0] = srgb_decode(filled) if channel < 3 else filled
    return out

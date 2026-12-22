"""Blurs. All but the bilateral one are convolutions, so they work on premultiplied
linear values, alpha included, as m00d's own do."""

import math

import cv2
import numpy as np

from pixels import REPLICATE, Colour, blend, pixel_radius, srgb_decode, srgb_encode

from . import node


def gaussian(src, sigma_x, sigma_y):
    """A Gaussian of any width. A wide one is blurred smaller and enlarged again, which
    costs much the same however wide it is."""
    h, w = src.shape[:2]
    fx = max(1, min(int(sigma_x // 8), w))
    fy = max(1, min(int(sigma_y // 8), h))
    small = src
    if fx > 1 or fy > 1:
        # The border is repeated out before shrinking: shrunk first, the edge the blur
        # repeats would be the mean of a strip rather than the edge itself.
        left = int(math.ceil(3 * sigma_x / fx)) * fx if fx > 1 else 0
        top = int(math.ceil(3 * sigma_y / fy)) * fy if fy > 1 else 0
        right = left + (-(w + 2 * left)) % fx
        bottom = top + (-(h + 2 * top)) % fy
        padded = cv2.copyMakeBorder(src, top, bottom, left, right, REPLICATE)
        full = (w + left + right, h + top + bottom)
        size = (full[0] // fx, full[1] // fy)
        small = cv2.resize(padded, size, interpolation=cv2.INTER_AREA).reshape(
            (size[1], size[0]) + src.shape[2:]
        )
    sx, sy = sigma_x / fx, sigma_y / fy
    ksize = tuple(2 * int(math.ceil(3 * s)) + 1 if s > 0 else 1 for s in (sx, sy))
    out = cv2.GaussianBlur(
        small, ksize, sigmaX=max(sx, 1e-3), sigmaY=max(sy, 1e-3), borderType=REPLICATE
    ).reshape(small.shape)
    if small is not src:
        out = cv2.resize(out, full, interpolation=cv2.INTER_LINEAR)
        out = np.ascontiguousarray(out[top : top + h, left : left + w]).reshape(src.shape)
    return out


@node("gaussian-blur")
def gaussian_blur(request):
    src = request.inputs["image"]
    sigma = max(0.0, request.number("sigma"))
    direction = request.text("direction", "Both")
    sigma_x = 0.0 if direction == "Vertical" else sigma
    sigma_y = 0.0 if direction == "Horizontal" else sigma
    if sigma_x == 0 and sigma_y == 0:
        return src
    return gaussian(src, sigma_x, sigma_y)


@node("box-blur")
def box_blur(request):
    src = request.inputs["image"]
    radius = pixel_radius(request.number("radius"))
    if radius == 0:
        return src
    size = 2 * radius + 1
    out = src
    passes = max(1, request.integer("passes", 1))
    for index in range(passes):
        request.check_cancelled()
        out = cv2.boxFilter(out, -1, (size, size), borderType=REPLICATE).reshape(src.shape)
        request.progress((index + 1) / passes)
    return out


def median(src, size, request=None):
    """Median of each channel. OpenCV takes floats up to 5x5; past that only 8 bits, so
    each channel is spread over 256 levels of its own range (perceptual ones for colour),
    which keeps HDR and negative values."""
    if size <= 5:
        return cv2.medianBlur(np.ascontiguousarray(src), size).reshape(src.shape)
    out = np.empty_like(src)
    for channel in range(4):
        if request is not None:
            request.check_cancelled()
            request.progress(channel / 4)
        plane = np.ascontiguousarray(src[..., channel])
        encoded = srgb_encode(plane) if channel < 3 else plane
        low, high = float(encoded.min()), float(encoded.max())
        if high - low < 1e-7:
            out[..., channel] = plane
            continue
        levels = np.rint((encoded - low) * (255.0 / (high - low))).astype(np.uint8)
        filtered = cv2.medianBlur(levels, size).reshape(levels.shape)
        filtered = filtered.astype(np.float32) * ((high - low) / 255.0) + low
        out[..., channel] = srgb_decode(filtered) if channel < 3 else filtered
    return out


@node("median-blur")
def median_blur(request):
    src = request.inputs["image"]
    radius = pixel_radius(request.number("radius"))
    if radius == 0:
        return src
    return median(src, 2 * radius + 1, request)


def motion_kernel(length, angle):
    """A line of `length` pixels through the centre, `angle` radians from horizontal,
    antialiased. Clockwise on screen, as m00d's dial and Motion Blur turn."""
    half = length / 2.0
    reach = int(math.ceil(half))
    size = 2 * reach + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    steps = max(2, int(length * 4) + 1)
    t = np.linspace(-half, half, steps)
    x = np.clip(reach + t * math.cos(angle), 0, size - 1)
    y = np.clip(reach + t * math.sin(angle), 0, size - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, size - 1), np.minimum(y0 + 1, size - 1)
    fx, fy = x - x0, y - y0
    for yy, xx, weight in (
        (y0, x0, (1 - fx) * (1 - fy)),
        (y0, x1, fx * (1 - fy)),
        (y1, x0, (1 - fx) * fy),
        (y1, x1, fx * fy),
    ):
        np.add.at(kernel, (yy, xx), weight.astype(np.float32))
    return kernel / kernel.sum()


@node("motion-blur")
def motion_blur(request):
    src = request.inputs["image"]
    length = max(0.0, request.number("length"))
    if length == 0:
        return src
    kernel = motion_kernel(length, request.number("angle"))
    return cv2.filter2D(src, -1, kernel, borderType=REPLICATE).reshape(src.shape)


@node("bilateral")
def bilateral(request):
    """Smooths flat areas and keeps edges: a colour filter, in the node's domain."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    sigma_space = max(0.0, request.number("sigma_space"))
    sigma_color = request.number("sigma_color")
    if mix == 0 or sigma_space == 0 or sigma_color <= 0:
        return src
    colour = Colour(src, request.domain)
    diameter = 2 * int(math.ceil(2 * sigma_space)) + 1
    passes = max(1, request.integer("passes", 1))
    out = colour.rgb
    for index in range(passes):
        request.check_cancelled()
        out = cv2.bilateralFilter(
            out, diameter, sigma_color, sigma_space, borderType=REPLICATE
        ).reshape(colour.rgb.shape)
        request.progress((index + 1) / passes)
    return colour.compose(blend(colour.rgb, out, mix))

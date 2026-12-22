"""Painterly filters, in the node's domain."""

import cv2
import numpy as np

from pixels import REPLICATE, Colour, blend, pixel_radius, to8

from . import node


@node("stylization")
def stylization(request):
    """OpenCV's watercolour look. It works in 8 bits, so what is above white or below
    black is added back afterwards."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    painted = cv2.stylization(
        np.ascontiguousarray(to8(colour.rgb)[..., ::-1]),
        sigma_s=float(np.clip(request.number("sigma_s"), 1.0, 200.0)),
        sigma_r=float(np.clip(request.number("sigma_r"), 0.01, 1.0)),
    )[..., ::-1]
    rgb = painted.astype(np.float32) / 255.0 + (colour.rgb - np.clip(colour.rgb, 0.0, 1.0))
    return colour.compose(blend(colour.rgb, rgb, mix))


@node("pencil-sketch")
def pencil_sketch(request):
    """A drawing of the image: graphite, or coloured pencils."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    image = to8(colour.rgb)
    # OpenCV's sketch goes dark on noise and grain, so they are smoothed off first.
    smooth = max(0.0, request.number("pre_blur", 1.0))
    if smooth > 0:
        image = cv2.GaussianBlur(image, (0, 0), smooth, borderType=REPLICATE).reshape(image.shape)
    grey, coloured = cv2.pencilSketch(
        np.ascontiguousarray(image[..., ::-1]),
        sigma_s=float(np.clip(request.number("sigma_s"), 1.0, 200.0)),
        sigma_r=float(np.clip(request.number("sigma_r"), 0.01, 1.0)),
        shade_factor=float(np.clip(request.number("shade"), 0.0, 0.1)),
    )
    if request.text("style") == "Colour":
        rgb = coloured[..., ::-1].astype(np.float32) / 255.0
    else:
        rgb = np.repeat(grey[..., None], 3, axis=2).astype(np.float32) / 255.0
    return colour.compose(blend(colour.rgb, rgb, mix))


@node("kuwahara")
def kuwahara(request):
    """Each pixel takes the mean of whichever of the four squares around it varies
    least: flat strokes with sharp edges. Built from OpenCV's box filter."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    radius = pixel_radius(request.number("radius"))
    if mix == 0 or radius == 0:
        return src
    colour = Colour(src, request.domain)
    luma = colour.luma().astype(np.float64)
    squared = luma * luma
    size = (radius + 1, radius + 1)
    best = np.full(luma.shape, np.inf)
    out = np.empty_like(colour.rgb)
    anchors = ((radius, radius), (0, radius), (radius, 0), (0, 0))
    for index, anchor in enumerate(anchors):
        request.check_cancelled()

        def mean(image):
            return cv2.boxFilter(image, -1, size, anchor=anchor, borderType=REPLICATE).reshape(
                image.shape
            )

        centre = mean(luma)
        variance = mean(squared) - centre * centre
        better = variance < best
        best[better] = variance[better]
        out[better] = mean(colour.rgb)[better]
        request.progress((index + 1) / len(anchors))
    return colour.compose(blend(colour.rgb, out, mix))


def nearest(pixels, centres):
    """The index of the closest centre for each row of `pixels`."""
    distance = (centres * centres).sum(axis=1) - 2.0 * (pixels @ centres.T)
    return np.argmin(distance, axis=1)


@node("color-quantize")
def color_quantize(request):
    """Posterizes to the image's own main colours, found by k-means."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    pixels = colour.rgb.reshape(-1, 3)
    samples = pixels[colour.covered.reshape(-1)]
    if len(samples) < 2:  # nothing to choose between (and OpenCV misreads one row of 3)
        return src
    # A sample is enough to find the colours, and much faster. Picked at random, with a
    # fixed seed: every nth pixel would read only a few columns of a 4096 wide image.
    if len(samples) > 65536:
        samples = samples[np.random.default_rng(0).integers(0, len(samples), 65536)]
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    count = min(max(2, request.integer("colors", 8)), len(samples))

    request.progress(0.1, "finding colours")
    cv2.setRNGSeed(0)  # m00d caches results, so the same request must give the same one.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centres = cv2.kmeans(samples, count, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centres = centres.astype(np.float32)

    out = np.empty_like(pixels)
    chunk = 1 << 18
    for start in range(0, len(pixels), chunk):
        request.check_cancelled()
        part = pixels[start : start + chunk]
        out[start : start + chunk] = centres[nearest(part, centres)]
    request.status = f"{count} colours"
    return colour.compose(blend(colour.rgb, out.reshape(colour.rgb.shape), mix))

"""Noise and detail: colour filters in the node's domain."""

import cv2
import numpy as np

from pixels import Colour, blend, luma, to8

from . import node
from .blur import gaussian


@node("nl-means-denoise")
def nl_means_denoise(request):
    """Non-local means on luma and chroma apart. OpenCV works in 8 bits; only the change
    it makes is added to the float image."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    strength = max(0.0, request.number("strength"))
    chroma = max(0.0, request.number("colour_strength"))
    if mix == 0 or (strength == 0 and chroma == 0):
        return src
    patch = request.integer("patch_size", 7) | 1
    search = request.integer("search", 21) | 1
    colour = Colour(src, request.domain)
    ycc = cv2.cvtColor(colour.rgb, cv2.COLOR_RGB2YCrCb)

    def denoised(plane, h):
        before = to8(plane)
        after = cv2.fastNlMeansDenoising(before, None, h, patch, search).reshape(before.shape)
        return (after.astype(np.float32) - before) / 255.0

    out = ycc.copy()
    if strength > 0:
        request.progress(0.05, "denoising luma")
        out[..., 0] += denoised(np.ascontiguousarray(ycc[..., 0]), strength)
    request.check_cancelled()
    if chroma > 0:
        request.progress(0.5, "denoising colour")
        out[..., 1:] += denoised(np.ascontiguousarray(ycc[..., 1:]), chroma)
    rgb = cv2.cvtColor(out, cv2.COLOR_YCrCb2RGB)
    return colour.compose(blend(colour.rgb, rgb, mix))


@node("unsharp-mask")
def unsharp_mask(request):
    src = request.inputs["image"]
    amount = request.number("amount")
    sigma = max(0.0, request.number("radius"))
    if amount == 0 or sigma == 0:
        return src
    threshold = max(0.0, request.number("threshold"))
    colour = Colour(src, request.domain)
    detail = colour.rgb - gaussian(colour.rgb, sigma, sigma)
    if threshold > 0:
        # Eases in from the threshold to twice it, so that no hard outline shows.
        size = np.abs(luma(detail, request.domain))
        detail = detail * np.clip(size / threshold - 1.0, 0.0, 1.0)[..., None]
    return colour.compose(colour.rgb + np.float32(amount) * detail)


def eight_bit_change(colour, filtered8, original8):
    """The float image with the change an 8-bit filter made to its 8-bit copy."""
    return colour.rgb + (filtered8.astype(np.float32) - original8) / 255.0


@node("detail-enhance")
def detail_enhance(request):
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    before = to8(colour.rgb)
    after = cv2.detailEnhance(
        np.ascontiguousarray(before[..., ::-1]),
        sigma_s=float(np.clip(request.number("sigma_s"), 1.0, 200.0)),
        sigma_r=float(np.clip(request.number("sigma_r"), 0.01, 1.0)),
    )[..., ::-1]
    rgb = eight_bit_change(colour, after, before)
    return colour.compose(blend(colour.rgb, rgb, mix))


@node("edge-preserving")
def edge_preserving(request):
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    before = to8(colour.rgb)
    flags = cv2.NORMCONV_FILTER if request.text("method") == "Normalized" else cv2.RECURS_FILTER
    after = cv2.edgePreservingFilter(
        np.ascontiguousarray(before[..., ::-1]),
        flags=flags,
        sigma_s=float(np.clip(request.number("sigma_s"), 1.0, 200.0)),
        sigma_r=float(np.clip(request.number("sigma_r"), 0.01, 1.0)),
    )[..., ::-1]
    rgb = eight_bit_change(colour, after, before)
    return colour.compose(blend(colour.rgb, rgb, mix))

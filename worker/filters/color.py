"""Tone and colour mapping."""

import cv2
import numpy as np

from pixels import Colour, blend, to8

from . import node

COLORMAPS = {
    "Viridis": cv2.COLORMAP_VIRIDIS,
    "Magma": cv2.COLORMAP_MAGMA,
    "Inferno": cv2.COLORMAP_INFERNO,
    "Plasma": cv2.COLORMAP_PLASMA,
    "Cividis": cv2.COLORMAP_CIVIDIS,
    "Turbo": cv2.COLORMAP_TURBO,
    "Jet": cv2.COLORMAP_JET,
    "Hot": cv2.COLORMAP_HOT,
    "Bone": cv2.COLORMAP_BONE,
    "Ocean": cv2.COLORMAP_OCEAN,
    "Twilight": cv2.COLORMAP_TWILIGHT,
    "Parula": cv2.COLORMAP_PARULA,
}


@node("clahe")
def clahe(request):
    """Contrast limited adaptive histogram equalization of luma. The change in luma is
    added to all three channels, so hues hold and highlights above white survive."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    before = to8(colour.luma())
    height, width = before.shape
    tiles = max(1, request.integer("tiles", 8))
    equalizer = cv2.createCLAHE(
        clipLimit=max(0.01, request.number("clip_limit", 2.0)),
        tileGridSize=(min(tiles, width), min(tiles, height)),
    )
    change = (equalizer.apply(before).astype(np.float32) - before) / 255.0
    rgb = colour.rgb + change[..., None]
    return colour.compose(blend(colour.rgb, rgb, mix))


@node("color-map")
def color_map(request):
    """False colour by luma, with OpenCV's colormaps."""
    src = request.inputs["image"]
    mix = request.number("mix", 1.0)
    if mix == 0:
        return src
    colour = Colour(src, request.domain)
    low, high = request.number("low"), request.number("high", 1.0)
    span = high - low
    if abs(span) < 1e-6:
        span = 1e-6
    at = np.clip((colour.luma() - low) / span, 0.0, 1.0) * 255.0  # a table coordinate
    if request.flag("reverse"):
        at = 255.0 - at

    code = COLORMAPS.get(request.text("map"), cv2.COLORMAP_VIRIDIS)
    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    table = cv2.applyColorMap(ramp, code)[:, 0, ::-1].astype(np.float32) / 255.0
    below = np.floor(at).astype(np.int32)
    above = np.minimum(below + 1, 255)
    fraction = (at - below)[..., None].astype(np.float32)
    mapped = table[below] * (1.0 - fraction) + table[above] * fraction

    # The table holds display (sRGB) colours whatever the node's domain is.
    original = Colour(src, "Gamma")
    return original.compose(blend(original.rgb, mapped, mix))

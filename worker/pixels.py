"""m00d's pixel contract, for OpenCV.

Images arrive as float32 RGBA: scene-linear Rec.709, premultiplied, unbounded. Two ways
to filter them:

- Geometric and convolution filters (blur, morphology) work on the premultiplied linear
  values as they are.
- Colour filters work on straight colour in the node's domain: `Colour(src, domain)`,
  filter `.rgb`, then `.compose(rgb)`. Alpha comes out exactly as it went in.

Many OpenCV filters take 8 bits only. `to8` makes their input; adding back the change
they made (`(out8 - in8) / 255`) to the float original keeps HDR values and the precision
below one 8-bit step.
"""

import cv2
import numpy as np

# Below this alpha, colour is left as it is rather than divided: additive light can have
# colour with no coverage.
ALPHA_EPSILON = 1e-6

# Inf in the input is held to this, the largest half float, so that sums stay finite.
HUGE = 65504.0

REPLICATE = cv2.BORDER_REPLICATE


def sanitize(image):
    """The image itself, or a copy with NaN and infinities replaced: several OpenCV
    filters build tables from the value range and fail on them."""
    if np.isfinite(image).all():
        return image
    return np.nan_to_num(image, nan=0.0, posinf=HUGE, neginf=-HUGE)


def _power(x, exponent):
    # Over twice as fast as np.power on an image.
    return cv2.pow(x, exponent).reshape(x.shape)


def srgb_encode(x):
    """Extended sRGB: odd-symmetric and unbounded, so HDR and negatives survive."""
    a = np.abs(x)
    y = _power(a, 1.0 / 2.4)
    y *= 1.055
    y -= 0.055
    np.copyto(y, a * np.float32(12.92), where=a <= 0.0031308)
    return np.copysign(y, x, out=y)


def srgb_decode(x):
    a = np.abs(x)
    y = a + np.float32(0.055)
    y /= np.float32(1.055)
    y = _power(y, 2.4)
    np.copyto(y, a / np.float32(12.92), where=a <= 0.04045)
    return np.copysign(y, x, out=y)


def to_domain(rgb, domain):
    return srgb_encode(rgb) if domain == "Gamma" else rgb


def from_domain(rgb, domain):
    return srgb_decode(rgb) if domain == "Gamma" else rgb


def luma(rgb, domain):
    """(h, w) luma: Rec.601 on encoded values in Gamma, Rec.709 on linear ones."""
    r, g, b = (0.299, 0.587, 0.114) if domain == "Gamma" else (0.2126, 0.7152, 0.0722)
    return rgb[..., 0] * r + rgb[..., 1] * g + rgb[..., 2] * b


def to8(x):
    """8 bits of 0..1 for an OpenCV filter that takes nothing else."""
    return np.rint(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def pixel_radius(value):
    """A whole radius from a `pixels = true` param. A radius that is on stays at least 1
    in a small preview, so the preview does not show the filter switched off."""
    return max(1, int(round(value))) if value > 0 else 0


def blend(original, filtered, amount):
    if amount >= 1.0:
        return filtered
    return original + (filtered - original) * np.float32(amount)


def bleed(rgb, covered):
    """Fills the colour of pixels with no coverage from their surroundings, so that a
    neighbourhood filter does not pull black (or junk) into soft edges."""
    if covered.all() or not covered.any():
        return rgb
    weight = covered.astype(np.float32)
    levels = [(rgb * weight[..., None], weight)]
    while max(levels[-1][1].shape) > 1:
        colour, weight = levels[-1]
        size = (max(1, weight.shape[1] // 2), max(1, weight.shape[0] // 2))
        levels.append(
            (
                cv2.resize(colour, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], 3),
                cv2.resize(weight, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0]),
            )
        )
    filled = None
    for colour, weight in reversed(levels):
        own = colour / np.maximum(weight, 1e-12)[..., None]
        if filled is None:
            filled = own
            continue
        size = (weight.shape[1], weight.shape[0])
        below = cv2.resize(filled, size, interpolation=cv2.INTER_LINEAR).reshape(own.shape)
        filled = np.where((weight > 1e-6)[..., None], own, below)
    return np.where(covered[..., None], rgb, filled).astype(np.float32)


class Colour:
    """An image as straight colour in a domain: `rgb` is (h, w, 3) float32."""

    def __init__(self, src, domain):
        self.src = src
        self.domain = domain
        self.alpha = src[..., 3]
        self.covered = np.abs(self.alpha) >= ALPHA_EPSILON
        divisor = np.where(self.covered, self.alpha, 1.0)
        rgb = src[..., :3] / divisor[..., None]
        self.rgb = np.ascontiguousarray(to_domain(bleed(rgb, self.covered), domain))

    def luma(self):
        return np.ascontiguousarray(luma(self.rgb, self.domain))

    def compose(self, rgb, domain=None):
        """Back to linear premultiplied RGBA. `rgb` is (h, w, 3) or (h, w) grey."""
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        linear = from_domain(rgb.astype(np.float32), domain or self.domain)
        out = np.array(self.src, dtype=np.float32)
        out[..., :3] = np.where(
            self.covered[..., None], linear * self.alpha[..., None], self.src[..., :3]
        )
        return out

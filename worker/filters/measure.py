"""Numbers and colours from an image (nodes mask-bounds, dominant-colors)."""

import cv2
import numpy as np

from pixels import srgb_encode

from . import node
from .common import choose, full_size, mask_image, overlay, plural
from .repair import marks

OUTLINED = 200  # more shapes than this are masked and counted, but not all boxed

SAMPLE = 160  # colours are looked for in a copy no longer than this
TRIES = 10  # k-means runs; the best one is nearly the same for every seed
SAME = 0.02  # OKLab distance under which two colours look alike
# Linear Rec.709 to OKLab (Ottosson), in which distances follow what the eye sees. Its
# cube roots take HDR and negative values as they come.
TO_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)


@node("mask-bounds")
def mask_bounds(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    scale = request.scale if request.scale > 0 else 1.0
    alpha = np.clip(src[..., 3], 0.0, 1.0)
    dark = request.flag("dark")
    if request.text("source") == "Alpha":
        value = alpha
    else:
        value = marks(src)  # encoded luma, over black
        if dark:
            value = value + (1.0 - alpha)  # over white: what is empty is not a dark shape
    threshold = request.number("threshold", 0.5)
    over = value <= threshold if dark else value > threshold

    _, labels, stats, centres = cv2.connectedComponentsWithStats(over.astype(np.uint8))
    # A share of the image, so that a preview ignores the same shapes. Label 0 is the rest.
    least = request.number("min_area", 0.0005) * width * height
    found = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= least)
    found = found[found != 0]
    x, y, w, h, area = stats[found].T
    found = found[np.lexsort((x, y, -area))]  # largest first

    wanted, chosen = choose(request, "region", len(found))
    picked = found[[number - 1 for number in sorted(chosen)]]
    values = dict.fromkeys(("x", "y", "width", "height", "center_x", "center_y", "area"))
    if picked.size:
        x, y, w, h, area = stats[picked].T
        box = (x.min(), y.min(), (x + w).max() - x.min(), (y + h).max() - y.min())
        values.update(zip(("x", "y", "width", "height"), full_size(map(int, box), scale)))
        # Half a pixel on, from pixel indices to the coordinates the box is in.
        centre = (centres[picked] * area[:, None]).sum(axis=0) / area.sum() + 0.5
        values["center_x"], values["center_y"] = (round(float(c) / scale, 2) for c in centre)
        values["area"] = round(int(area.sum()) / scale**2)
    request.values = {**values, "count": len(found)}
    missing = f"shape {wanted} not found, " if wanted > len(found) else ""
    request.status = missing + plural(len(found), "shape")

    lit = np.zeros(len(stats), np.float32)
    lit[picked] = 1.0
    boxes = [tuple(map(int, stats[label, :4])) for label in found[: max(OUTLINED, wanted)]]
    return mask_image(lit[labels]), overlay(src, boxes, chosen, "Rectangle")


def alike_joined(group, points):
    """The grouping with groups whose mean colours look alike made one."""
    while True:
        names = np.unique(group)
        means = np.array([points[group == name].mean(axis=0) for name in names])
        apart = np.linalg.norm(means[:, None] - means[None], axis=2)
        np.fill_diagonal(apart, np.inf)
        i, j = np.unravel_index(apart.argmin(), apart.shape)
        if apart[i, j] >= SAME:
            return group
        group = np.where(group == names[j], names[i], group)


def grouped(points, count, seed):
    """Which of at most `count` colour groups each OKLab point (n, 3) is in."""
    # k-means must not be asked for more groups than there are colours: it would make up
    # the rest from copies.
    steps = np.rint(points / (SAME / 4)).astype(np.int64)
    colours, group = np.unique(steps @ np.array([1 << 40, 1 << 20, 1]), return_inverse=True)
    if len(colours) > count:
        cv2.setRNGSeed(seed)
        stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        group = cv2.kmeans(points, count, None, stop, TRIES, cv2.KMEANS_PP_CENTERS)[1]
    return alike_joined(group.ravel(), points)


def reduced(src):
    """A small copy to look for colours in."""
    height, width = src.shape[:2]
    shrink = min(1.0, SAMPLE / max(width, height))
    if shrink == 1.0:
        return src
    size = (max(1, round(width * shrink)), max(1, round(height * shrink)))
    picked, averaged = (cv2.resize(src, size, interpolation=how).reshape(size[1], size[0], 4)
                        for how in (cv2.INTER_NEAREST_EXACT, cv2.INTER_AREA))
    # A photo is averaged, as a preview of it is, so that both give the same colours. A
    # drawing in flat colours has pixels picked: averaging would make up a colour along
    # every border. It is flat if the two mostly agree.
    apart = np.abs(srgb_encode(picked[..., :3]) - srgb_encode(averaged[..., :3])).max(axis=2)
    return picked if (apart < 2 / 255).mean() > 0.9 else averaged


def palette(src, count, order, seed):
    """The main colours as (straight linear rgb, share of what covers the image)."""
    pixels = np.ascontiguousarray(reduced(src), np.float32).reshape(-1, 4)
    pixels = pixels[pixels[:, 3] > 1 / 255]  # what is transparent has no say
    if not len(pixels):
        return []
    straight = pixels[:, :3] / pixels[:, 3:]
    points = np.ascontiguousarray(np.cbrt(straight @ TO_LMS.T) @ TO_LAB.T)
    group = grouped(points, min(count, len(points)), seed)

    total = pixels[:, 3].sum(dtype=np.float64)
    found = []  # (lightness, share, colour)
    for name in np.unique(group):
        members = group == name
        summed = pixels[members].sum(axis=0, dtype=np.float64)
        colour = [float(c) for c in np.maximum(summed[:3] / summed[3], 0.0)]
        found.append((float(points[members, 0].mean()), float(summed[3] / total), colour))
    found.sort(key=(lambda f: f[0]) if order == "Darkest first" else (lambda f: (-f[1], f[0])))
    return [(colour, share) for _, share, colour in found]


@node("dominant-colors")
def dominant_colors(request):
    src = request.inputs["image"]
    count = min(max(request.integer("colors", 5), 1), 5)
    colours = palette(src, count, request.text("order"), max(0, request.integer("seed")))
    request.values = {f"color{n}": None for n in range(1, 6)}
    request.values.update({f"color{n}": colour for n, (colour, _) in enumerate(colours, 1)})

    swatches = np.zeros_like(src)
    edges = np.rint(np.cumsum([0.0] + [share for _, share in colours]) * src.shape[1]).astype(int)
    for (colour, _), left, right in zip(colours, edges, edges[1:]):
        swatches[:, left:right] = (*colour, 1.0)
    return swatches

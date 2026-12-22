"""Checks of CV Mask Bounds and CV Dominant Colors."""

import cv2
import numpy as np

from harness import PACK, VALUES, answer, picture, srgb_decode

COVERS = {"mask-bounds", "dominant-colors"}

NUMBERS = ("x", "y", "width", "height", "center_x", "center_y", "area")


def shown(grey):
    """An opaque image from grey values as they are displayed (0..1, (h, w))."""
    out = np.ones((*grey.shape, 4), np.float32)
    out[..., :3] = srgb_decode(grey.astype(np.float32))[..., None]
    return out


def shapes():
    """An L (the largest), a square and a speck, white on black, 200 by 300."""
    grey = np.zeros((200, 300), np.float32)
    grey[20:120, 30:50] = 1.0  # 2000 pixels
    grey[100:120, 50:130] = 1.0  # 1600 more: the L
    grey[40:80, 200:250] = 1.0  # 2000
    grey[180:182, 10:12] = 1.0  # 4
    return grey


def numbers():
    return [VALUES[key] for key in NUMBERS]


L_SHAPE = [30, 20, 100, 100, 62.22, 87.78, 3600]
SQUARE = [200, 40, 50, 40, 225.0, 60.0, 2000]


def test_bounds_of_each_shape_and_of_all():
    image = shown(shapes())
    for number, expected in ((1, L_SHAPE), (2, SQUARE)):
        (mask, boxes), _ = answer("mask-bounds", image, region=number)
        assert numbers() == expected and VALUES["count"] == 2, (number, VALUES)
        x, y, w, h = expected[:4]
        assert mask[..., 0].sum() == expected[6] and mask[y : y + h, x : x + w, 0].any()
        assert not np.array_equal(boxes, image)
    (mask, _), _ = answer("mask-bounds", image)
    assert numbers()[:4] == [30, 20, 220, 100] and VALUES["area"] == 5600, VALUES
    ys, xs = np.nonzero(mask[..., 0])
    assert abs(VALUES["center_x"] - (xs.mean() + 0.5)) < 0.01
    assert abs(VALUES["center_y"] - (ys.mean() + 0.5)) < 0.01


def test_bounds_ignores_small_shapes_by_share_of_the_image():
    image = shown(shapes())
    answer("mask-bounds", image, min_area=0.0, region=3)
    assert VALUES["count"] == 3 and numbers()[:4] == [10, 180, 2, 2], VALUES
    answer("mask-bounds", image, min_area=0.05)  # 3000 pixels: only the L
    assert VALUES["count"] == 1 and numbers() == L_SHAPE, VALUES


def test_bounds_with_nothing_to_give():
    for image, region, count in ((shown(np.zeros((40, 60))), 0, 0), (shown(shapes()), 9, 2)):
        (mask, _), status = answer("mask-bounds", image, region=region)
        assert numbers() == [None] * 7 and VALUES["count"] == count, VALUES
        assert not mask[..., 0].any()
    assert status == "shape 9 not found, 2 shapes"


def test_bounds_threshold_reads_the_shown_grey():
    grey = np.zeros((40, 60), np.float32)
    grey[10:20, 10:30] = 128 / 255
    for threshold, count in ((0.49, 1), (0.51, 0)):
        answer("mask-bounds", shown(grey), threshold=threshold)
        assert VALUES["count"] == count, (threshold, VALUES)


def test_bounds_dark_shapes_and_empty_pixels():
    answer("mask-bounds", shown(1.0 - shapes()), dark=True, region=1)
    assert numbers() == L_SHAPE, VALUES
    # A black drawing on nothing: what is empty is neither a light nor a dark shape.
    drawing = np.zeros((200, 300, 4), np.float32)
    drawing[..., 3] = shapes()
    answer("mask-bounds", drawing, dark=True, region=1)
    assert numbers() == L_SHAPE and VALUES["count"] == 2, VALUES
    answer("mask-bounds", drawing)
    assert VALUES["count"] == 0
    answer("mask-bounds", drawing, source="Alpha", region=1)
    assert numbers() == L_SHAPE, VALUES
    answer("mask-bounds", drawing, source="Alpha", dark=True)
    assert numbers()[:4] == [0, 0, 300, 200] and VALUES["area"] == 60000 - 5604, VALUES


def test_bounds_numbers_are_full_resolution_in_a_preview():
    half = cv2.resize(shown(shapes()), (150, 100), interpolation=cv2.INTER_NEAREST)
    for number, expected in ((1, L_SHAPE), (2, SQUARE)):
        answer("mask-bounds", half, preview=0.5, region=number)
        assert numbers()[:4] == expected[:4], VALUES
        assert np.allclose(numbers()[4:6], expected[4:6], atol=0.5) and VALUES["area"] == expected[6]


def bands(*colours, widths, height=60):
    """Upright bands of straight linear colours."""
    out = np.ones((height, sum(widths), 4), np.float32)
    left = 0
    for colour, width in zip(colours, widths):
        out[:, left : left + width, :3] = colour
        left += width
    return out


def colours():
    return [VALUES[f"color{n}"] for n in range(1, 6)]


RED, GREEN, BLUE = (0.8, 0.05, 0.02), (0.1, 0.4, 0.1), (0.01, 0.02, 0.3)


def test_colors_of_flat_bands():
    image = bands(RED, GREEN, BLUE, widths=(20, 50, 30))
    (swatches,), _ = answer("dominant-colors", image)
    found = colours()
    assert np.allclose(found[:3], [GREEN, BLUE, RED], atol=1e-6) and found[3:] == [None, None], found
    # Bars in the same order, each as wide as its share.
    assert np.allclose(swatches[0], bands(GREEN, BLUE, RED, widths=(50, 30, 20))[0], atol=1e-6)
    answer("dominant-colors", image, order="Darkest first")
    assert np.allclose(colours()[:3], [BLUE, RED, GREEN], atol=1e-6), colours()
    answer("dominant-colors", image, colors=2)
    assert colours()[2:] == [None] * 3 and None not in colours()[:2]


def test_colors_of_a_drawing_have_no_blends():
    """Averaging a large drawing down would make up a colour along its border."""
    image = bands(RED, widths=(800,), height=500)
    yy, xx = np.mgrid[0:500, 0:800]
    image[(xx - 300) ** 2 + (yy - 250) ** 2 < 180**2, :3] = BLUE
    answer("dominant-colors", image)
    assert np.allclose(colours()[:2], [RED, BLUE], atol=1e-6) and colours()[2:] == [None] * 3, colours()


def test_colors_merge_what_looks_alike():
    """Noise is not several colours: each band is one, however many are asked for."""
    image = bands(RED, BLUE, widths=(120, 80), height=100)
    noise = np.random.default_rng(2).normal(0, 0.004, image[..., :3].shape)
    image[..., :3] = np.maximum(image[..., :3] + noise, 0).astype(np.float32)
    answer("dominant-colors", image)
    assert colours()[2:] == [None] * 3, colours()
    assert np.allclose(colours()[:2], [RED, BLUE], atol=0.005), colours()


def test_colors_ignore_what_is_transparent_and_weigh_by_cover():
    image = bands(RED, GREEN, BLUE, widths=(50, 30, 20))
    image[:, :50] = (0.5, 0.0, 0.5, 0.0)  # colour with no coverage
    image[:, 50:80] *= 0.5  # half covered: its own colour, half the say
    (swatches,), _ = answer("dominant-colors", image)
    assert np.allclose(colours()[:2], [BLUE, GREEN], atol=1e-6) and colours()[2] is None, colours()
    assert (np.abs(swatches[0, :, :3] - BLUE).max(axis=1) < 1e-5).sum() == 57  # 20 to 15
    (swatches,), _ = answer("dominant-colors", np.zeros((20, 30, 4), np.float32))
    assert colours() == [None] * 5 and not swatches.any()


def test_colors_never_below_zero():
    answer("dominant-colors", bands((-0.2, 0.5, 3.0), widths=(20,)))
    assert np.allclose(colours()[0], (0.0, 0.5, 3.0), atol=1e-6), colours()


def test_colors_are_stable_on_a_photo():
    bgr = cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))
    photo = np.ones((*bgr.shape[:2], 4), np.float32)
    photo[..., :3] = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    answer("dominant-colors", photo)
    first = colours()
    assert None not in first
    answer("dominant-colors", picture())  # other work in between moves OpenCV's generator
    answer("dominant-colors", photo)
    assert colours() == first
    half = cv2.resize(photo, (256, 256), interpolation=cv2.INTER_AREA)
    answer("dominant-colors", half, preview=0.5)
    for colour in colours():
        assert min(np.abs(np.subtract(colour, other)).max() for other in first) < 0.06, (colour, first)

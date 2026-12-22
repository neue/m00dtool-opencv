"""Checks of CV Subject Mask."""

import cv2
import numpy as np

from harness import PACK, VALUES, answer, picture, srgb_decode, srgb_encode

COVERS = {"subject-mask"}
NUMBERS = ("x", "y", "width", "height")


def linear(bgr):
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    return np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)


def photo():
    """A public-domain NASA portrait, 512 square."""
    return linear(cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg")))


def disc():
    """A red disc on a pale sky, and the pixels it covers."""
    y, x = np.mgrid[0:480, 0:640]
    bgr = np.dstack((255 - y // 8, 200 - y // 6, 120 + y // 10)).astype(np.uint8)
    cv2.circle(bgr, (400, 240), 110, (30, 40, 200), -1)
    return linear(bgr), (x - 400) ** 2 + (y - 240) ** 2 <= 110**2


def shown(mask):
    """A mask output as m00d reads it."""
    return srgb_encode(mask[..., 0])


def measured(coverage):
    rows, columns = np.nonzero(coverage > 0.5)
    return [columns.min(), rows.min(), columns.max() + 1 - columns.min(), rows.max() + 1 - rows.min()]


def test_subject_of_a_portrait():
    src = photo()
    (mask, cut), _ = answer("subject-mask", src)
    coverage = shown(mask)
    assert coverage[114, 222] > 0.95 and coverage[440, 256] > 0.95, "face and suit"
    assert coverage[40, 385] < 0.05 and coverage[200, 30] < 0.05, "shuttle and flag"
    assert 0.4 < (coverage > 0.5).mean() < 0.7
    assert np.allclose(cut, src * coverage[..., None], atol=2e-3)
    assert np.abs(np.subtract([VALUES[k] for k in NUMBERS], measured(coverage))).max() <= 1


def test_subject_is_the_shape_on_a_plain_ground():
    src, truth = disc()
    (mask, _), _ = answer("subject-mask", src)
    found = shown(mask) > 0.5
    assert (found & truth).sum() / (found | truth).sum() > 0.95
    assert np.abs(np.subtract([VALUES[k] for k in NUMBERS], (290, 130, 221, 221))).max() <= 4, VALUES


def test_subject_none_where_there_is_none():
    y, x = np.mgrid[0:360, 0:480]
    noise = np.random.default_rng(3).integers(0, 256, (360, 480, 3), np.uint8)
    for name, bgr in {"grey": np.full((360, 480, 3), 128, np.uint8),
                      "black": np.zeros((360, 480, 3), np.uint8),
                      "white": np.full((360, 480, 3), 255, np.uint8),
                      "gradient": np.dstack([x * 255 // 479] * 3).astype(np.uint8),
                      "noise": noise}.items():
        src = linear(bgr)
        (mask, cut), _ = answer("subject-mask", src)
        assert not mask[..., 0].any() and not cut.any(), name
        assert VALUES == dict.fromkeys(NUMBERS), (name, VALUES)
        (mask, cut), _ = answer("subject-mask", src, invert=True)
        assert np.all(mask[..., 0] == 1.0) and np.array_equal(cut, src), name


def test_subject_threshold_grow_feather_and_invert():
    src, truth = disc()
    hard = shown(answer("subject-mask", src, threshold=0.5)[0][0])
    assert set(np.unique(np.round(hard, 4))) == {0.0, 1.0}
    box = [VALUES[k] for k in NUMBERS]
    grown = shown(answer("subject-mask", src, threshold=0.5, expand=10.0)[0][0])
    assert grown.sum() > hard.sum()
    assert np.abs(np.subtract([VALUES[k] for k in NUMBERS], np.add(box, (-10, -10, 20, 20)))).max() <= 1
    shrunk = shown(answer("subject-mask", src, threshold=0.5, expand=-10.0)[0][0])
    assert shrunk.sum() < hard.sum()
    soft = shown(answer("subject-mask", src, threshold=0.5, feather=6.0)[0][0])
    assert abs(soft[240, 290] - 0.5) < 0.1 and [VALUES[k] for k in NUMBERS] == box
    inverted = shown(answer("subject-mask", src, threshold=0.5, invert=True)[0][0])
    assert np.allclose(inverted + hard, 1.0, atol=1e-5) and [VALUES[k] for k in NUMBERS] == box


def test_subject_numbers_are_full_resolution_in_a_preview():
    answer("subject-mask", photo())
    full = [VALUES[k] for k in NUMBERS]
    half = cv2.resize(photo(), (256, 256), interpolation=cv2.INTER_AREA)
    answer("subject-mask", half, preview=0.5)
    assert np.abs(np.subtract([VALUES[k] for k in NUMBERS], full)).max() <= 8, (full, VALUES)


def test_subject_of_a_picture_of_any_shape():
    for height, width in ((1, 40), (40, 1), (64, 900)):
        (mask, cut), _ = answer("subject-mask", picture(height, width))
        assert mask.shape == cut.shape == (height, width, 4) and np.isfinite(mask).all()

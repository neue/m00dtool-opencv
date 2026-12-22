"""Checks of CV Find Object."""

import cv2
import numpy as np

from harness import VALUES, answer, picture, srgb_decode, srgb_encode

COVERS = {"find-object"}


def texture(height, width, seed, shapes=140):
    """Overlapping flat shapes: plenty of corners, no two places alike."""
    rng = np.random.default_rng(seed)
    grey = np.full((height, width, 3), 128, np.uint8)
    for _ in range(shapes):
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        size = int(rng.integers(6, max(8, min(height, width) // 5)))
        if rng.random() < 0.5:
            cv2.rectangle(grey, (x, y), (x + size, y + int(size * rng.uniform(0.4, 1.6))), colour, -1)
        else:
            cv2.circle(grey, (x, y), size // 2 + 2, colour, -1, cv2.LINE_AA)
    return grey


def linear(rgb8, alpha=None):
    rgb = srgb_decode(rgb8.astype(np.float32) / 255.0)
    image = np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)
    if alpha is not None:
        image *= alpha[..., None]
    return image


OBJECT = texture(240, 320, seed=1)


def scene(corners, seed=2, size=(600, 800)):
    """The object seen with its corners at `corners` (TL, TR, BR, BL, continuous pixels)
    in front of other shapes."""
    height, width = size
    page = texture(height, width, seed)
    h, w = OBJECT.shape[:2]
    own = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - 0.5
    homography = cv2.getPerspectiveTransform(own, np.float32(corners) - 0.5)
    seen = cv2.warpPerspective(OBJECT, homography, (width, height), flags=cv2.INTER_LINEAR)
    covered = cv2.warpPerspective(np.full((h, w), 255, np.uint8), homography, (width, height))
    return linear(np.where(covered[..., None] > 127, seen, page))


def turned(degrees, scale=1.0, centre=(400.0, 300.0)):
    """The object's corners turned `degrees` counter-clockwise on screen."""
    h, w = OBJECT.shape[:2]
    around = np.float32([[-w, -h], [w, -h], [w, h], [-w, h]]) * scale / 2
    a = np.radians(degrees)
    turn = np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return around @ turn.T + centre


def find(image, thing=None, **changes):
    outputs, status = answer("find-object", image, other=linear(OBJECT) if thing is None else thing,
                             **changes)
    return outputs, status, dict(VALUES)


def assert_at(values, corners, slack=3):
    low, high = corners.min(axis=0), corners.max(axis=0)
    wanted = (*low, *(high - low))
    got = [values[k] for k in ("x", "y", "width", "height")]
    assert max(abs(a - b) for a, b in zip(got, wanted)) <= slack, (got, wanted)


def test_found_turned_and_scaled_by_every_method():
    for method in ("SIFT", "AKAZE", "ORB"):
        for degrees, scale in ((0, 1.0), (30, 0.8), (-75, 1.3), (180, 1.0)):
            corners = turned(degrees, scale)
            (mask, boxes, aligned, flattened), status, values = find(scene(corners), method=method)
            where = (method, degrees, scale, status)
            assert values["found"] == 1 and values["matches"] >= 10, where
            assert_at(values, corners)
            off = (values["angle"] - degrees + 180) % 360 - 180
            assert abs(off) < 1.0, (where, values["angle"])
            expected = np.zeros(mask.shape[:2], np.uint8)
            cv2.fillConvexPoly(expected, np.int32(np.rint((corners - 0.5) * 16)), 255, cv2.LINE_8, 4)
            agree = (mask[..., 0] > 0.5) & (expected > 0)
            union = (mask[..., 0] > 0.5) | (expected > 0)
            assert agree.sum() / union.sum() > 0.97, where
            assert status.startswith("found: "), where


def test_aligned_and_flattened():
    corners = np.float32([[180, 120], [560, 90], [600, 430], [150, 390]])
    image = scene(corners)
    (mask, boxes, aligned, flattened), _, values = find(image)
    assert values["found"] == 1
    thing = linear(OBJECT)
    assert aligned.shape == image.shape and flattened.shape == thing.shape
    # Aligned lies on the object in the image, and is transparent elsewhere.
    inside = cv2.erode((mask[..., 0] > 0.99).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    outside = cv2.dilate((mask[..., 0] > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    assert np.abs(aligned[inside] - image[inside]).mean() < 0.03
    assert not aligned[outside].any() and np.all(aligned[inside][:, 3] > 0.999)
    # Flattened is the object again.
    assert np.abs(flattened[4:-4, 4:-4] - thing[4:-4, 4:-4]).mean() < 0.03
    assert np.abs(flattened[..., 3] - 1.0).mean() < 0.01
    assert not np.array_equal(boxes, image)
    inverted = find(image, invert=True)[0][0]
    # Masks are read as displayed.
    assert np.allclose(srgb_encode(inverted[..., 0]) + srgb_encode(mask[..., 0]), 1.0, atol=1e-5)


def test_large_object_small_in_the_image():
    big = cv2.resize(OBJECT, (1280, 960), interpolation=cv2.INTER_CUBIC)
    corners = turned(12, 0.6)
    (_, _, aligned, flattened), status, values = find(scene(corners), linear(big))
    assert values["found"] == 1, status
    assert_at(values, corners)
    assert flattened.shape[:2] == (960, 1280) and aligned.shape[:2] == (600, 800)


def test_half_off_the_image():
    corners = turned(10, 1.0, centre=(60.0, 300.0))
    _, status, values = find(scene(corners))
    assert values["found"] == 1, status
    assert values["x"] == 0 and values["width"] < 320, values


def test_cut_out_object():
    """The colour under a transparent background must not count."""
    h, w = OBJECT.shape[:2]
    alpha = np.zeros((h, w), np.float32)
    cv2.circle(alpha, (w // 2, h // 2), 110, 1.0, -1)
    _, status, values = find(scene(turned(20)), linear(OBJECT, alpha))
    assert values["found"] == 1, status
    # What is measured is the disc's own square (220 wide, at the centre), turned.
    turn = np.radians(20)
    side = 220 * (np.cos(turn) + np.sin(turn))
    low = np.float32([400 - side / 2, 300 - side / 2])
    assert_at(values, np.array([low, low + side]), slack=5)


def test_nothing_to_find():
    other = linear(texture(240, 320, seed=9))
    image = scene(turned(0))
    for thing, shown in ((other, image), (np.ones_like(other), image), (other, picture(300, 400))):
        for method in ("SIFT", "AKAZE", "ORB"):
            (mask, boxes, aligned, flattened), status, values = find(shown, thing, method=method)
            assert values["found"] == 0 and status.startswith("not found: "), (method, status)
            assert [values[k] for k in ("x", "y", "width", "height", "angle")] == [None] * 5
            assert not mask[..., 0].any() and not aligned.any() and not flattened.any()
            assert flattened.shape == thing.shape and np.array_equal(boxes, shown)


def test_mirrored_is_not_found():
    _, status, values = find(scene(turned(0))[:, ::-1].copy())
    assert values["found"] == 0, status


def test_matches_needed():
    image = scene(turned(0))
    _, _, values = find(image)
    many = values["matches"]
    assert many > 30
    _, status, values = find(image, min_matches=200)
    assert values["found"] == int(many >= 200), (many, status)


def test_preview_gives_full_resolution_numbers():
    corners = turned(25)
    half = lambda picture8: cv2.resize(picture8, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    image, thing = half(scene(corners)), half(linear(OBJECT))
    _, status, values = find(image, thing, preview=0.5)
    assert values["found"] == 1, status
    assert_at(values, corners, slack=6)


def test_nan_in_the_object():
    thing = linear(OBJECT)
    thing[10:14, 10:14] = (np.nan, np.inf, -np.inf, 1.0)
    (_, _, aligned, flattened), status, values = find(scene(turned(0)), thing)
    assert values["found"] == 1, status
    assert np.isfinite(aligned).all() and np.isfinite(flattened).all()


def test_a_cut_out_on_a_large_canvas_is_measured_as_the_object():
    """Such as Select Object's cutout: the canvas around it is not part of the object."""
    import cv2
    import numpy as np

    from harness import PACK, VALUES, answer, srgb_decode

    bgr = cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    photo = np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)
    piece = photo[40:240, 150:310]
    for canvas_height, canvas_width in ((200, 160), (640, 480), (1500, 2000)):
        canvas = np.zeros((canvas_height, canvas_width, 4), np.float32)
        y, x = (canvas_height - 200) // 2, (canvas_width - 160) // 2
        canvas[y : y + 200, x : x + 160] = piece
        outputs, status = answer("find-object", photo, other=canvas)
        where = [VALUES[k] for k in ("x", "y", "width", "height")]
        assert VALUES["found"] == 1, (canvas.shape, status)
        assert max(abs(a - b) for a, b in zip(where, (150, 40, 160, 200))) <= 2, (canvas.shape, where)
        flattened = outputs[3]
        assert np.abs(flattened[y + 20 : y + 180, x + 20 : x + 140] - piece[20:180, 20:140]).mean() < 0.02
        outside = flattened.copy()
        outside[y : y + 200, x : x + 160] = 0
        assert not outside.any()

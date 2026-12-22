"""Checks of CV Text Detect."""

import re

import cv2
import numpy as np

import box_body
from filters.text import reading_order
from harness import PACK, VALUES, answer, picture, srgb_decode, srgb_encode

COVERS = {"text-detect"}
NUMBERS = ("x", "y", "width", "height")
BOXED = r"#(\d+) (-?\d+),(-?\d+) (\d+)x(\d+)"
INK = 20


def linear(bgr):
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    return np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)


def page(height=600, width=900, ground=235):
    return np.full((height, width, 3), ground, np.uint8)


def write(bgr, words, x, y, cap=32, ink=INK):
    """Words with their baseline at (x, y) and capitals `cap` pixels high."""
    thickness = max(1, cap // 9)
    scale = cv2.getFontScaleFromHeight(cv2.FONT_HERSHEY_SIMPLEX, cap, thickness)
    cv2.putText(bgr, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (ink,) * 3, thickness, cv2.LINE_AA)


def three_lines():
    bgr = page()
    write(bgr, "THE FIRST LINE", 80, 120)
    write(bgr, "a second, longer line of words", 80, 300)
    write(bgr, "third", 500, 480)
    return bgr


def turned(angle):
    """One line turned about the middle of the page, and where its ink is."""
    bgr = page(720, 960)
    write(bgr, "Rotated words here", 290, 376)
    matrix = cv2.getRotationMatrix2D((480, 360), angle, 1.0)
    bgr = cv2.warpAffine(bgr, matrix, (960, 720), borderValue=(235, 235, 235))
    return bgr, bgr[..., 0] < 128


def shown(mask):
    """A mask output as m00d reads it."""
    return srgb_encode(mask[..., 0])


def boxes(status):
    return [tuple(map(int, found[1:])) for found in re.findall(BOXED, status)]


def test_text_lines_are_found_and_numbered_in_reading_order():
    bgr = three_lines()
    (mask, boxed), status = answer("text-detect", linear(bgr))
    assert status.startswith("3 lines: #1 "), status
    found = boxes(status)
    assert [y < 120 < y + h for _, y, _, h in found] == [True, False, False], status
    assert found[0][1] < found[1][1] < found[2][1] and found[2][0] > 450, status
    coverage = shown(mask)
    assert (coverage[bgr[..., 0] < 128] > 0.5).mean() > 0.99
    assert coverage[200, 450] == 0.0 and coverage[560, 100] == 0.0
    assert not np.array_equal(boxed, linear(bgr))


def test_text_line_param_picks_one():
    src = linear(three_lines())
    _, status = answer("text-detect", src)
    listed = boxes(status)
    for wanted, box in ((0, 0), (1, 0), (2, 1), (3, 2)):
        (mask, _), status = answer("text-detect", src, line=wanted)
        assert [VALUES[k] for k in NUMBERS] == list(listed[box]) and VALUES["count"] == 3, VALUES
        if wanted:
            x, y, w, h = listed[box]
            coverage = shown(mask)
            assert f"chose #{wanted}" in status and coverage[y + h // 2, x + w // 2] > 0.999
            coverage[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2] = 0.0
            assert not coverage.any(), wanted
    (mask, _), status = answer("text-detect", src, line=9)
    assert status.startswith("line 9 not found, 3 lines") and not mask[..., 0].any()
    assert VALUES == {**dict.fromkeys(NUMBERS), "count": 3}


def test_text_at_angles_is_followed_not_boxed():
    for angle in (10, 30, 60, 90, 135, 180):
        bgr, ink = turned(angle)
        (mask, _), status = answer("text-detect", linear(bgr))
        coverage = shown(mask) > 0.5
        assert coverage[ink].mean() > 0.98, (angle, status)
        if angle in (30, 135):
            _, _, w, h = boxes(status)[0]
            assert coverage.sum() < 0.6 * w * h, (angle, status)
    bgr, ink = turned(30)
    _, status = answer("text-detect", linear(bgr))
    rows, columns = np.nonzero(ink)
    x, y, w, h = boxes(status)[0]
    # Upright around the turned line, with the box spread on all sides.
    assert x <= columns.min() and y <= rows.min() and x + w >= columns.max() and y + h >= rows.max()


def test_text_box_spread():
    src = linear(three_lines())
    tight = shown(answer("text-detect", src, spread=1.0)[0][0]).sum()
    wide = shown(answer("text-detect", src, spread=2.5)[0][0]).sum()
    assert wide > 1.2 * tight, (tight, wide)


def test_text_small_needs_a_larger_detect_size():
    bgr = page(1080, 1920)
    for row in range(4):
        write(bgr, "a line of rather small print", 200, 200 + 160 * row, cap=8)
    assert answer("text-detect", linear(bgr), detect_size=1280)[1].startswith("4 lines")
    bgr = page(1080, 1920)
    for row in range(4):
        write(bgr, "a line of ordinary print", 200, 200 + 160 * row, cap=20)
    assert answer("text-detect", linear(bgr))[1].startswith("4 lines")


def test_text_light_on_dark_and_faint():
    for ground, ink in ((20, 235), (120, 150)):
        bgr = page(ground=ground)
        write(bgr, "still to be found", 200, 300, ink=ink)
        assert answer("text-detect", linear(bgr))[1].startswith("1 line:"), (ground, ink)


def test_text_coordinates_are_full_resolution_in_a_preview():
    bgr = three_lines()
    full = boxes(answer("text-detect", linear(bgr))[1])
    half = cv2.resize(bgr, (450, 300), interpolation=cv2.INTER_AREA)
    seen = boxes(answer("text-detect", linear(half), preview=0.5)[1])
    assert len(seen) == 3 and np.abs(np.subtract(full, seen)).max() <= 12, (full, seen)


def test_text_none_where_there_is_none():
    y, x = np.mgrid[0:600, 0:900]
    shapes = page()
    cv2.circle(shapes, (250, 300), 120, (30, 30, 200), -1)
    cv2.rectangle(shapes, (500, 200), (800, 420), (20, 20, 20), -1)
    for name, bgr in {"flat": page(), "shapes": shapes,
                      "gradient": np.dstack([x * 255 // 899] * 3).astype(np.uint8),
                      "checker": np.dstack([((x // 24 + y // 24) % 2 * 255)] * 3).astype(np.uint8),
                      "noise": np.random.default_rng(2).integers(0, 256, (600, 900, 3), np.uint8)}.items():
        src = linear(bgr)
        (mask, boxed), status = answer("text-detect", src)
        assert status == "0 lines" and not mask[..., 0].any(), (name, status)
        assert np.array_equal(boxed, src) and VALUES == {**dict.fromkeys(NUMBERS), "count": 0}
    photo = cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))
    assert answer("text-detect", linear(photo))[1] == "0 lines"


def test_text_feather_and_invert():
    src = linear(three_lines())
    plain = shown(answer("text-detect", src)[0][0])
    inverted = shown(answer("text-detect", src, invert=True)[0][0])
    assert np.allclose(plain + inverted, 1.0, atol=1e-5)
    soft = shown(answer("text-detect", src, feather=8.0)[0][0])
    assert ((soft > 0.1) & (soft < 0.9)).sum() > 1000


def test_text_reading_order():
    def quad(x, y, w=100, h=20):
        return np.float32([(x, y + h), (x, y), (x + w, y), (x + w, y + h)])

    # Two on one row, the right one a little higher, then the next row.
    right, left, below = quad(300, 10), quad(20, 16), quad(10, 60)
    assert [q.tolist() for q in reading_order([below, right, left])] == [
        left.tolist(), right.tolist(), below.tolist()]


def test_text_body_reads_the_status():
    _, status = answer("text-detect", linear(three_lines()), line=2)
    message = {"node": "text-detect", "input": {"width": 260, "info": {"status": status}}}
    drawn = box_body.draw(message)["list"]
    words = [op["text"] for op in drawn if op["op"] == "text"]
    assert words[0] == "3 lines, chose #2" and {"#1", "#2", "#3"} <= set(words), words
    assert drawn[0]["slot"] == 1


def test_text_of_a_picture_of_any_shape():
    for height, width in ((1, 1), (8, 900), (900, 8)):
        (mask, boxed), status = answer("text-detect", picture(height, width))
        assert mask.shape == boxed.shape == (height, width, 4) and status == "0 lines"


def test_flat_text_on_transparency_is_found():
    """As m00d's Text node gives it: one colour, and nothing behind."""
    import re

    import cv2
    import numpy as np

    from harness import answer, srgb_decode

    for shade in (1.0, 0.0, 0.5):
        cover = np.zeros((360, 640), np.uint8)
        for row, words in enumerate(("HELLO WORLD", "OPEN TODAY")):
            cv2.putText(cover, words, (60, 130 + 120 * row), cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                        255, 5, cv2.LINE_AA)
        alpha = cover.astype(np.float32) / 255
        image = np.zeros((360, 640, 4), np.float32)
        image[..., :3] = float(srgb_decode(np.float32([shade]))[0]) * alpha[..., None]
        image[..., 3] = alpha
        status = answer("text-detect", image)[1]
        # Both rows; a wide gap between words may split one.
        rows = {int(top) > 180 for top in re.findall(r"#\d+ -?\d+,(-?\d+) ", status)}
        assert rows == {False, True}, (shade, status)

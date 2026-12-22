"""Checks of CV Face Detect and CV Cat Face Detect.

The pack ships no cat photo, so what the cat node does with what its cascades find is
checked with stand-ins for them."""

import math
import re
from contextlib import contextmanager

import cv2
import numpy as np

import box_body
from filters import faces
from harness import PACK, VALUES, answer, picture, run, srgb_decode, srgb_encode

COVERS = {"face-detect", "cat-face-detect"}

MODELS = ("YuNet", "Frontal alt", "Frontal")


def photo():
    """Linear premultiplied RGBA of a public-domain NASA portrait, 512 square, one face."""
    bgr = cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    return np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)


# Where the face is in photo(), generously.
FACE_AT = (222, 114)  # its centre
BOXED = r"#(\d+) (-?\d+),(-?\d+) (\d+)x(\d+)"


def boxes(status):
    return [tuple(map(int, found)) for found in re.findall(BOXED, status)]


def test_face_is_found_where_it_is():
    for model in MODELS:
        (mask, boxed), status = answer("face-detect", photo(), model=model)
        assert status.startswith("1 face: #1 "), (model, status)
        _, x, y, w, h = boxes(status)[0]
        assert abs(x + w / 2 - FACE_AT[0]) < 20 and abs(y + h / 2 - FACE_AT[1]) < 25, status
        assert 60 < w < 140 and 60 < h < 140, status
        # The mask is white in the box and black outside it, exactly.
        expected = np.zeros(mask.shape[:2], np.float32)
        expected[y : y + h, x : x + w] = 1.0
        assert np.array_equal(mask[..., 0], expected) and np.all(mask[..., 3] == 1.0), model
        assert not np.array_equal(boxed, photo())


def test_face_yunet_is_the_default():
    assert answer("face-detect", photo())[1] == answer("face-detect", photo(), model="YuNet")[1]
    assert answer("face-detect", photo())[1] != answer("face-detect", photo(), model="Frontal")[1]


def test_face_that_fills_a_large_frame():
    crop = photo()[62:174, 168:280]  # little but the face
    huge = cv2.resize(crop, (3000, 3000), interpolation=cv2.INTER_CUBIC)
    for detect_size in (1280, 4096):
        _, status = answer("face-detect", huge, detect_size=detect_size)
        assert status.startswith("1 face: "), (detect_size, status)
        _, x, y, w, h = boxes(status)[0]
        assert w > 1800 and h > 2200, (detect_size, status)


def test_face_small_in_a_large_frame():
    # The picture at 0.4 has a face about 36 pixels wide; at 1920 across it is searched
    # at two thirds of that.
    small = cv2.resize(photo(), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    page = np.full((1080, 1920, 4), 0.1, np.float32)
    page[..., 3] = 1.0
    size = small.shape[0]
    spots = [(50, 50), (850, 450), (1650, 800)]
    for x, y in spots:
        page[y : y + size, x : x + size] = small
    _, status = answer("face-detect", page, min_size=0.02)
    assert status.startswith("3 faces: "), status
    centres = sorted((x + w // 2, y + h // 2) for _, x, y, w, h in boxes(status))
    for (cx, cy), (x, y) in zip(centres, spots):
        assert abs(cx - x - 0.4 * FACE_AT[0]) < 10 and abs(cy - y - 0.4 * FACE_AT[1]) < 10, status
    # min_size is a share of the short side: these faces are under a tenth of it.
    assert answer("face-detect", page, min_size=0.1)[1] == "0 faces"


def test_face_confidence():
    assert answer("face-detect", photo(), confidence=0.9)[1].startswith("1 face")
    assert answer("face-detect", photo(), confidence=0.99)[1] == "0 faces"


def test_face_mask_shape_feather_grow_and_invert():
    _, status = answer("face-detect", photo())
    _, x, y, w, h = boxes(status)[0]
    ellipse = run("face-detect", photo(), shape="Ellipse")[..., 0]
    assert ellipse[y + h // 2, x + w // 2] == 1.0 and ellipse[y, x] == 0.0
    assert abs(ellipse.sum() / (w * h) - math.pi / 4) < 0.03
    inverted = run("face-detect", photo(), invert=True)[..., 0]
    assert np.allclose(inverted + run("face-detect", photo())[..., 0], 1.0)
    _, grown = answer("face-detect", photo(), grow=0.5)
    assert abs(boxes(grown)[0][3] - 1.5 * w) <= 2, (grown, status)
    soft = srgb_encode(run("face-detect", photo(), feather=6.0)[..., 0])  # as m00d reads it
    assert abs(soft[y + h // 2, x] - 0.5) < 0.06, soft[y + h // 2, x]


def test_face_numbers_pick_one():
    two = np.concatenate((photo(), photo()[:, ::-1]), axis=1)
    (mask, _), status = answer("face-detect", two)
    assert status.startswith("2 faces: ") and len(boxes(status)) == 2, status
    for number, x, y, w, h in boxes(status):
        (only, _), _ = answer("face-detect", two, face=number)
        assert only[y + h // 2, x + w // 2, 0] == 1.0 and only[..., 0].sum() == w * h
    (none, _), status = answer("face-detect", two, face=7)
    assert status.startswith("face 7 not found, 2 faces") and not none[..., 0].any()


def test_face_number_outputs():
    two = np.concatenate((photo(), photo()[:, ::-1]), axis=1)
    _, status = answer("face-detect", two)
    listed = {number: box for number, *box in boxes(status)}
    for wanted, shown in ((0, 1), (1, 1), (2, 2)):
        answer("face-detect", two, face=wanted)
        assert [VALUES[k] for k in ("x", "y", "width", "height")] == listed[shown], (wanted, VALUES)
        assert VALUES["count"] == 2
    answer("face-detect", two, face=7)
    assert VALUES == {"x": None, "y": None, "width": None, "height": None, "count": 2}
    answer("face-detect", picture(200, 300))
    assert VALUES["count"] == 0 and VALUES["x"] is None


def test_face_coordinates_are_full_resolution_in_a_preview():
    full = boxes(answer("face-detect", photo())[1])[0]
    half = cv2.resize(photo(), (256, 256), interpolation=cv2.INTER_AREA)
    seen = boxes(answer("face-detect", half, preview=0.5)[1])[0]
    assert max(abs(a - b) for a, b in zip(full[1:], seen[1:])) <= 16, (full, seen)


def test_no_face():
    for model in (*MODELS, "Profile"):
        (mask, boxed), status = answer("face-detect", picture(200, 300), model=model)
        assert status == "0 faces" and not mask[..., 0].any(), model
        assert np.array_equal(boxed, picture(200, 300)), model


def test_face_thin_images():
    """YuNet's own padding is not enough for these: unpadded it gives NaN, sometimes."""
    for height, width in ((1, 4000), (4000, 1), (2, 700), (33, 3000), (32, 320), (5, 5), (17, 9)):
        answers = set()
        for seed in range(6):
            answer("face-detect", picture(200 + 40 * seed, 300))  # other work in between
            answers.add(answer("face-detect", picture(height, width), confidence=0.05)[1])
        assert len(answers) == 1, (height, width, answers)
        assert answer("face-detect", picture(height, width))[1] == "0 faces", (height, width)


def test_face_body():
    status = "12 faces: " + "; ".join(f"#{n} {10 * n},20 30x40" for n in range(1, 13))
    message = {"node": "face-detect", "input": {"width": 260, "info": {"status": status},
                                               "params": {"face": 2}}}
    drawn = box_body.draw(message)
    words = [op["text"] for op in drawn["list"] if op["op"] == "text"]
    assert words[0] == "12 faces" and "#6" in words and "#7" not in words
    assert "and 6 more" in words and "120" not in words
    assert drawn["list"][0]["slot"] == 1 and drawn["layout"]["top"] > 200
    empty = box_body.draw({"node": "face-detect"})
    assert any(op.get("text") == "no result yet" for op in empty["list"])
    assert empty["layout"] == drawn["layout"], "rows must not move while a request runs"

    # The chosen face comes from the status (a link may set it), and is always listed.
    message["input"]["info"]["status"] = status.replace("12 faces", "12 faces, chose #11")
    lit = [op["text"] for op in box_body.draw(message)["list"]
           if op["op"] == "text" and op["color"] == "body.handle.active"]
    assert lit == ["#11", "110", "20", "30", "40"], lit

    message["input"]["info"]["status"] = "1 face (updating): #1 1,2 3x4"
    stale = box_body.draw(message)["list"]
    assert all(op["color"] == "body.text.dim" for op in stale if op.get("text") in ("#1", "3"))


def test_face_every_one_is_masked_however_many():
    small = cv2.resize(photo(), (256, 256), interpolation=cv2.INTER_AREA)
    crowd = np.tile(small, (5, 8, 1))
    for model in ("YuNet", "Frontal alt"):
        options = {"detect_size": 2048, "min_size": 0.01, "model": model}
        (mask, _), status = answer("face-detect", crowd, face=40, **options)
        assert status.startswith("40 faces, chose #40: "), (model, status)
        assert "#32 " in status and "#33 " not in status and "#40 " in status
        assert mask[..., 0].any()
        (mask, _), _ = answer("face-detect", crowd, **options)
        for row in range(5):
            for column in range(8):
                tile = mask[row * 256 : (row + 1) * 256, column * 256 : (column + 1) * 256, 0]
                assert tile.any(), (model, row, column)


def test_face_ellipse_keeps_its_shape_at_the_frame():
    crop = photo()[50:400, 178:420]  # the face is at the left edge
    _, status = answer("face-detect", photo())
    wide = run("face-detect", photo(), shape="Ellipse", grow=0.8)[50:400, 178:420, 0]
    cut = run("face-detect", crop, shape="Ellipse", grow=0.8)[..., 0]
    agree = np.logical_and(wide > 0.5, cut > 0.5).sum() / np.logical_or(wide > 0.5, cut > 0.5).sum()
    assert agree > 0.9, (agree, status)


def test_face_on_a_white_backdrop():
    page = np.ones((1080, 1920, 4), np.float32)
    page[284:796, 704:1216] = photo()
    assert answer("face-detect", page)[1].startswith("1 face"), answer("face-detect", page)[1]


class StandIn:
    """A cascade that finds the same boxes, with the same agreement, in every picture."""

    def __init__(self, *found):
        self.found = found

    def detectMultiScale2(self, picture, **options):
        return [box for box, _ in self.found], np.int32([count for _, count in self.found])


@contextmanager
def cats(basic, extended):
    real = faces.cascade
    stand_ins = dict(zip(faces.CAT_CASCADES, (StandIn(*basic), StandIn(*extended))))
    faces.cascade = stand_ins.__getitem__
    try:
        yield
    finally:
        faces.cascade = real


def test_cat_cascades_are_there():
    for file in faces.CAT_CASCADES:
        assert not faces.cascade(file).empty()


def test_cat_needs_both_cascades_and_merges_them():
    big, small = (20, 30, 100, 100), (200, 40, 60, 60)
    lone_basic, lone_extended = (300, 200, 50, 50), (60, 200, 40, 40)
    with cats([(big, 20), (small, 5), (lone_basic, 30)],
              [((24, 32, 96, 96), 9), ((202, 42, 58, 58), 8), (lone_extended, 30)]):
        (mask, boxed), status = answer("cat-face-detect", picture(300, 400))
    # Largest first; each spot once, as the cascade that was surer of it has it.
    assert status == "2 cat faces: #1 20,30 100x100; #2 202,42 58x58", status
    assert VALUES["count"] == 2 and [VALUES[k] for k in ("x", "y")] == [20, 30]
    assert mask[80, 70, 0] == 1.0 and mask[30, 20, 0] == 0.0, "an ellipse by default"
    assert mask[225, 325, 0] == 0.0 and mask[220, 80, 0] == 0.0
    assert not np.array_equal(boxed, picture(300, 400))


def test_cat_nose_does_not_stand_for_the_face():
    face, nose = (40, 40, 200, 200), (120, 140, 50, 50)
    with cats([(face, 4), (nose, 9)], [(face, 4)]):
        assert answer("cat-face-detect", picture(300, 400))[1] == "1 cat face: #1 40,40 200x200"


def test_cat_numbers_are_full_resolution():
    one = [((10, 20, 40, 40), 5)]
    with cats(one, one):
        _, status = answer("cat-face-detect", picture(150, 200), preview=0.5, face=1)
        assert status == "1 cat face, chose #1: #1 20,40 80x80", status
        assert [VALUES[k] for k in ("x", "y", "width", "height")] == [20, 40, 80, 80]
        _, status = answer("cat-face-detect", picture(150, 200), face=3)
        assert status.startswith("cat face 3 not found, 1 cat face: "), status
        assert VALUES["x"] is None and VALUES["count"] == 1
        # A searched copy half the size: the boxes are still the image's.
        _, status = answer("cat-face-detect", picture(384, 384), detect_size=192)
        assert status == "1 cat face: #1 20,40 80x80", status


def test_cat_no_cat():
    for image in (picture(200, 300), photo()):
        (mask, boxed), status = answer("cat-face-detect", image)
        assert status == "0 cat faces" and not mask[..., 0].any(), status
        assert np.array_equal(boxed, image) and VALUES["count"] == 0 and VALUES["x"] is None


def test_cat_body():
    message = {"node": "cat-face-detect",
               "input": {"info": {"status": "9 cat faces: " + "; ".join(
                   f"#{n} {n},2 3x4" for n in range(1, 10))}}}
    words = [op["text"] for op in box_body.draw(message)["list"] if op["op"] == "text"]
    assert words[0] == "9 cat faces" and "and 3 more" in words, words

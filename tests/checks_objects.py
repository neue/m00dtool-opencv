"""Checks of CV Object Detect. The one photo here has a person in it; oranges are drawn."""

import re

import cv2
import numpy as np

import box_body
from harness import PACK, VALUES, answer, picture, srgb_decode

COVERS = {"object-detect"}

BOXED = r"#(\d+) (-?\d+),(-?\d+) (\d+)x(\d+) ([a-z ]+)"
BOX_KEYS = ("x", "y", "width", "height")


def linear(bgr):
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    return np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)


def astronaut():
    """8-bit BGR of a public-domain NASA portrait, 512 square: one person."""
    return cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))


def balls(colour):
    """Two shaded balls of a BGR colour on white, 640x480, each 160 across."""
    y, x = np.mgrid[0:480, 0:640].astype(np.float32)
    image = np.full((480, 640, 3), 245, np.float32)
    for cx in (160, 440):
        light = np.hypot(x - cx + 28, y - 212)
        ball = np.float32(colour) * np.clip(1.1 - 0.37 * light / 80, 0.4, 1.1)[..., None]
        ball += np.clip(1 - light / 24, 0, 1)[..., None] * 120
        cover = np.clip(80 - np.hypot(x - cx, y - 240), 0, 1)[..., None]
        image = image * (1 - cover) + np.clip(ball, 0, 255) * cover
    return np.clip(image, 0, 255).astype(np.uint8)


def crowd():
    """The astronaut twice, the second at 3/4 size, over two orange balls."""
    page = np.full((992, 1024, 3), 245, np.uint8)
    page[:512, :512] = astronaut()
    page[64:448, 576:960] = cv2.resize(astronaut()[:, ::-1], (384, 384), interpolation=cv2.INTER_AREA)
    page[512:, 192:832] = balls((20, 140, 250))
    return linear(page)


def found(status):
    return [(int(n), (int(x), int(y), int(w), int(h)), label.strip())
            for n, x, y, w, h, label in re.findall(BOXED, status)]


def detect(image, **changes):
    (mask, drawn), status = answer("object-detect", image, **changes)
    return mask[..., 0], drawn, status


def test_person_is_boxed_and_masked():
    image = linear(astronaut())
    mask, drawn, status = detect(image)
    assert status.startswith("1 object: #1 ") and status.endswith(" person"), status
    x, y, w, h = found(status)[0][1]
    # The head and the orange suit, not the flag's top left corner or the model rocket.
    assert x < 40 and y < 40 and 330 < x + w < 390 and y + h > 490, status
    expected = np.zeros_like(mask)
    expected[y : y + h, x : x + w] = 1.0
    assert np.array_equal(mask, expected)
    assert not np.array_equal(drawn, image)
    assert VALUES == {**dict(zip(BOX_KEYS, (x, y, w, h))), "count": 1, "label": "person"}


def test_boxes_follow_the_picture_in_wide_and_tall_frames():
    """The square the network takes is padded below or to the right: the offsets and the
    scale have to come back out."""
    base = found(detect(linear(astronaut()))[2])[0][1]
    for height, width, left, top in ((512, 1536, 900, 0), (1536, 512, 0, 800),
                                     (1080, 1920, 1300, 500)):
        page = np.full((height, width, 3), 128, np.uint8)
        page[top : top + 512, left : left + 512] = astronaut()
        status = detect(linear(page))[2]
        assert len(found(status)) == 1, status
        x, y, w, h = found(status)[0][1]
        moved = (x - left, y - top, w, h)
        assert max(abs(a - b) for a, b in zip(base, moved)) <= 30, (base, moved)


def test_colours_go_in_the_right_order():
    """With red and blue swapped, it is the blue balls that are oranges."""
    oranges = found(detect(linear(balls((20, 140, 250))), confidence=0.2)[2])
    assert [label for _, _, label in oranges] == ["orange", "orange"], oranges
    assert sorted(round((x + w / 2) / 20) for _, (x, y, w, h), _ in oranges) == [8, 22]
    blue = found(detect(linear(balls((250, 140, 20))), confidence=0.2)[2])
    assert "orange" not in [label for _, _, label in blue], blue


def test_numbered_largest_first_and_one_is_picked():
    image = crowd()
    everything, _, status = detect(image, classes="person, orange", confidence=0.3)
    listed = found(status)
    assert [label for _, _, label in listed] == ["person", "person", "orange", "orange"], status
    areas = [w * h for _, (x, y, w, h), _ in listed]
    assert areas == sorted(areas, reverse=True), status
    assert VALUES["count"] == 4 and VALUES["label"] == "person"
    assert [VALUES[k] for k in BOX_KEYS] == list(listed[0][1])
    union = np.zeros_like(everything)
    for number, box, label in listed:
        only, _, chose = detect(image, classes="person, orange", confidence=0.3, object=number)
        assert chose.startswith(f"4 objects, chose #{number}: "), chose
        x, y, w, h = box
        assert only[y + h // 2, x + w // 2] == 1.0 and only.sum() == w * h
        assert [VALUES[k] for k in BOX_KEYS] == list(box) and VALUES["label"] == label
        union = np.maximum(union, only)
    assert np.array_equal(union, everything)

    none, _, status = detect(image, classes="person, orange", confidence=0.3, object=9)
    assert status.startswith("object 9 not found, 4 objects") and not none.any()
    assert VALUES == {**dict.fromkeys(BOX_KEYS), "count": 4, "label": None}


def test_classes_filter():
    image = crowd()
    for typed, wanted in (("person", {"person"}), (" People ", {"person"}),
                          ("ORANGES", {"orange"}), ("persons,oranges,", {"person", "orange"}),
                          ("dog, Cell  Phones, knives", set())):
        status = detect(image, classes=typed, confidence=0.3)[2]
        assert {label for _, _, label in found(status)} == wanted, (typed, status)
    status = detect(image, classes="dog")[2]
    assert status == "0 objects" and VALUES["label"] is None and VALUES["count"] == 0
    for typed, hint in (("persn", "did you mean person"), ("person, unicorn", "'unicorn'")):
        try:
            detect(image, classes=typed)
        except ValueError as error:
            assert hint in str(error) and len(str(error)) < 300, error
        else:
            raise AssertionError(f"{typed!r} was accepted")


def test_every_class_name_is_understood():
    from filters.objects import CLASSES, wanted_classes

    assert len(CLASSES) == 80 == len(set(CLASSES))
    assert wanted_classes("") is None and wanted_classes(" , ") is None
    for number, name in enumerate(CLASSES):
        assert wanted_classes(name.upper()) == {number}, name
    for plural, name in (("buses", "bus"), ("benches", "bench"), ("sandwiches", "sandwich"),
                         ("wine glasses", "wine glass"), ("mice", "mouse"), ("skis", "skis"),
                         ("toothbrushes", "toothbrush"), ("people", "person")):
        assert wanted_classes(plural) == {CLASSES.index(name)}, plural


def test_overlap_allowed_keeps_more_of_the_boxes_on_one_thing():
    image = linear(astronaut())
    counts = []
    for allowed in (0.1, 0.9):
        detect(image, confidence=0.05, overlap=allowed)
        counts.append(VALUES["count"])
    assert counts[0] < counts[1], counts


def test_shape_grow_and_invert():
    image = linear(astronaut())
    plain, _, status = detect(image)
    x, y, w, h = found(status)[0][1]
    ellipse = detect(image, shape="Ellipse")[0]
    assert ellipse[y + h // 2, x + w // 2] == 1.0 and ellipse[y, x] == 0.0
    smaller = found(detect(image, grow=-0.5)[2])[0][1]
    assert abs(smaller[2] - w / 2) <= 1 and abs(smaller[3] - h / 2) <= 1, (smaller, status)
    assert np.allclose(detect(image, invert=True)[0] + plain, 1.0)


def test_coordinates_are_full_resolution_in_a_preview():
    full = found(detect(crowd(), classes="person")[2])
    half = cv2.resize(crowd(), (512, 496), interpolation=cv2.INTER_AREA)
    seen = found(detect(half, classes="person", preview=0.5)[2])
    assert len(full) == len(seen) == 2
    for (_, a, _), (_, b, _) in zip(full, seen):
        assert max(abs(p - q) for p, q in zip(a, b)) <= 24, (full, seen)


def test_nothing_to_find():
    image = picture(200, 300)
    mask, drawn, status = detect(image)
    assert status == "0 objects" and not mask.any() and np.array_equal(drawn, image)
    assert VALUES == {**dict.fromkeys(BOX_KEYS), "count": 0, "label": None}


def test_body_lists_the_labels():
    status = detect(crowd(), classes="person, orange", confidence=0.3, object=3)[2]
    message = {"node": "object-detect", "input": {"width": 260, "info": {"status": status}}}
    words = [op["text"] for op in box_body.draw(message)["list"] if op["op"] == "text"]
    assert words[0] == "4 objects, chose #3" and "#1 person" in words and "#3 orange" in words, words

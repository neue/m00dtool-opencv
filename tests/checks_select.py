"""Checks of CV Select Object and of its body."""

import cv2
import numpy as np

import select_body
from filters import select
from harness import PACK, SPECS, VALUES, answer, picture, run, srgb_decode

COVERS = {"select-object"}
BOX_KEYS = ("x", "y", "width", "height")


def photo():
    bgr = cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    return np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)


def disc(width, height, centre, radius):
    """A red disc on a grey ramp, and the box it covers."""
    image = np.ones((height, width, 4), np.float32)
    image[..., :3] = np.linspace(0.15, 0.35, width, dtype=np.float32)[None, :, None]
    cv2.circle(image, centre, radius, (0.8, 0.05, 0.02, 1.0), -1, cv2.LINE_AA)
    x, y = centre
    return image, (x - radius, y - radius, 2 * radius + 1, 2 * radius + 1)


def near(found, expected, slack=4):
    return all(abs(a - b) <= slack for a, b in zip(found, expected))


def test_point_selects_what_is_there_on_a_wide_and_a_tall_image():
    for width, height, centre in ((640, 360, (470, 110)), (360, 800, (100, 610))):
        image, box = disc(width, height, centre, 60)
        (mask, cut, over), status = answer("select-object", image, x=centre[0], y=centre[1])
        assert near([VALUES[k] for k in BOX_KEYS], box), (VALUES, box)
        assert status == f"{width}x{height} image, {{}}x{{}} at {{}},{{}}".format(
            VALUES["width"], VALUES["height"], VALUES["x"], VALUES["y"])
        assert mask[centre[1], centre[0], 0] == 1.0 and mask[5, 5, 0] == 0.0
        assert np.all(mask[..., 3] == 1.0)
        assert np.allclose(cut[centre[1], centre[0]], image[centre[1], centre[0]])
        assert not cut[5, 5].any()
        assert over[centre[1] - 30, centre[0], 1] > image[centre[1] - 30, centre[0], 1] + 0.2
        assert np.array_equal(over[5, 5], image[5, 5])


def test_point_and_box_on_a_photo():
    (mask, _, _), _ = answer("select-object", photo(), x=222, y=110)
    face = [VALUES[k] for k in BOX_KEYS]
    assert near(face, (172, 74, 105, 117), 12), face
    answer("select-object", photo(), prompt="Box", x=170, y=60, width=110, height=140)
    assert near([VALUES[k] for k in BOX_KEYS], face, 12), VALUES
    # Pasted into a wider picture, the same click finds it at the same place.
    wide = np.zeros((512, 900, 4), np.float32) + np.float32((0.2, 0.2, 0.2, 1.0))
    wide[:, 300:812] = photo()
    answer("select-object", wide, x=522, y=110)
    assert near([VALUES[k] for k in BOX_KEYS], (face[0] + 300, *face[1:]), 15), VALUES


def test_minus_one_is_the_centre():
    image, box = disc(640, 360, (320, 180), 50)
    for changes in ({}, {"x": -1, "y": -1}, {"x": -0.25, "y": -0.25}):
        answer("select-object", image, **changes)
        assert near([VALUES[k] for k in BOX_KEYS], box), (changes, VALUES)
    answer("select-object", image, prompt="Box", width=130, height=130)
    assert near([VALUES[k] for k in BOX_KEYS], box), VALUES


def test_preview_answers_in_full_resolution_pixels():
    image, box = disc(640, 360, (470, 110), 60)
    half = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    _, status = answer("select-object", half, preview=0.5, x=235, y=55)
    assert status.startswith("640x360 image, ") and near([VALUES[k] for k in BOX_KEYS], box, 5), status
    # The last pixel of the full image, as a preview gets it, is still on the image.
    odd = picture(250, 250)
    assert "outside" not in answer("select-object", odd, preview=0.25, x=250.0, y=250.0)[1]


def test_off_the_image_selects_nothing():
    image, _ = disc(640, 360, (470, 110), 60)
    for changes in ({"x": 900, "y": 10}, {"x": 10, "y": 500},
                    {"prompt": "Box", "x": 700, "y": 0, "width": 50, "height": 50}):
        (mask, cut, over), status = answer("select-object", image, **changes)
        assert status == "640x360 image, prompt outside it", status
        assert not mask[..., 0].any() and not cut.any() and np.array_equal(over, image)
        assert VALUES == dict.fromkeys(BOX_KEYS)


def test_grow_feather_and_invert():
    image, box = disc(640, 360, (300, 180), 60)
    at = {"x": 300, "y": 180}
    plain = run("select-object", image, **at)[..., 0]
    answer("select-object", image, expand=10, **at)
    assert near([VALUES[k] for k in BOX_KEYS], (box[0] - 10, box[1] - 10, 141, 141)), VALUES
    soft = run("select-object", image, feather=6, **at)[..., 0]
    assert 0.05 < soft[180, 240] < 0.95 and soft[180, 300] > 0.99
    inverted = run("select-object", image, invert=True, **at)[..., 0]
    assert inverted[180, 300] == 0.0 and inverted[5, 5] == 1.0
    assert np.array_equal(inverted > 0.999, plain < 0.001)


def test_changing_the_mask_does_not_run_the_model_again():
    image, _ = disc(640, 360, (300, 180), 60)
    run("select-object", image, x=300, y=180)
    real, select.net = select.net, lambda: (_ for _ in ()).throw(AssertionError("ran again"))
    try:
        run("select-object", image, x=300, y=180, expand=5, feather=2, invert=True)
    finally:
        select.net = real


def test_specks_are_dropped():
    logits = np.full((200, 200), -5.0, np.float32)
    logits[50:150, 50:150] = 5.0
    logits[5:8, 5:8] = 5.0  # a speck
    logits[180:195, 180:195] = 5.0  # 2 % of the largest: a piece of its own
    kept = select.despeckle(logits) > 0
    assert not kept[5:8, 5:8].any() and kept[180:195, 180:195].all() and kept[50:150, 50:150].all()


def body(call="draw", event=None, status="1600x900 image, 10x10 at 0,0", driven=(), state=None,
         active=None, width=260):
    message = {"node": "select-object", "call": call,
               "input": {"width": width, "info": {"status": status} if status else {},
                         "params": {}, "driven": list(driven), "state": state or {},
                         "active": active}}
    if event is not None:
        message["event"] = event
    return select_body.draw(message)


def area_of(drawn):
    return next(op for op in drawn["list"] if op["op"] == "region")


def press(x, y, dx=0.0, dy=0.0):
    return {"region": "image", "x": x, "y": y, "dx": dx, "dy": dy}


def test_body_places_the_region_where_the_preview_is_drawn():
    # m00d fits the image into the rectangle and centres it: a wide one gets bars above
    # and below, a tall one at the sides.
    for size, expected in (("1600x900", (12, 182.125, 236, 132.75)),
                           ("900x1600", (73.46875, 148, 113.0625, 201))):
        drawn = body(status=f"{size} image, nothing selected")
        image = drawn["list"][0]
        assert (image["op"], image["x"], image["y"], image["w"], image["h"], image["slot"]) == (
            "image", 12, 148, 236, 201, 2)
        area = area_of(drawn)
        assert np.allclose([area[k] for k in "xywh"], expected) and area["cursor"] == "crosshair"
        assert "effects" not in drawn
    assert SPECS["select-object"]["outputs"][2]["name"] == "overlay"


def test_body_click_stores_a_point_in_full_resolution_pixels():
    for width, height in ((1600, 900), (900, 1600)):
        status = f"{width}x{height} image, selecting"
        area = area_of(body(status=status))
        for fx, fy in ((0.0, 0.0), (0.25, 0.75), (0.999999, 0.999999)):
            event = press(area["x"] + fx * area["w"], area["y"] + fy * area["h"])
            assert "effects" not in body("press", event, status)
            done = body("release", event, status)["effects"]["set"]
            assert done == {"prompt": "Point", "x": int(fx * width), "y": int(fy * height)}, done
        # A hand that shakes is still a click, at where it pressed.
        event = press(area["x"] + 0.5 * area["w"] + 3, area["y"] + 0.5 * area["h"], dx=3)
        assert body("release", event, status)["effects"]["set"]["x"] == width // 2


def test_body_drag_stores_a_box_on_release_and_shows_it_meanwhile():
    status = "1600x900 image, nothing selected"
    area = area_of(body(status=status))
    at = lambda fx, fy: (area["x"] + fx * area["w"], area["y"] + fy * area["h"])
    (x0, y0), (x1, y1) = at(0.25, 0.2), at(0.75, 0.6)
    for event in (press(x1, y1, x1 - x0, y1 - y0), press(x0, y0, x0 - x1, y0 - y1)):
        moving = body("drag", event, status, active="image")
        assert "set" not in moving["effects"]
        band = next(op for op in moving["list"] if op["op"] == "stroke_rect")
        assert np.allclose([band[k] for k in "xywh"], (x0, y0, x1 - x0, y1 - y0))
        again = body(status=status, state=moving["effects"]["state"], active="image")
        assert band in again["list"] and "effects" not in again
        done = body("release", event, status, state=moving["effects"]["state"])
        assert done["effects"] == {"set": {"prompt": "Box", "x": 400, "y": 180, "width": 800,
                                           "height": 360}, "state": {}}
        assert not any(op["op"] == "stroke_rect" for op in done["list"])
    # Past the edge of the picture, the box ends at the edge.
    far = body("release", press(900, -50, 900 - x0, -50 - y0), status)["effects"]["set"]
    assert far == {"prompt": "Box", "x": 400, "y": 0, "width": 1200, "height": 180}, far
    assert not any(op["op"] == "stroke_rect" for op in body(status=status, state={})["list"])


def test_body_never_sets_what_a_link_drives():
    click = press(100, 250)
    drag = press(150, 270, 50, 20)
    for key in ("x", "y"):
        drawn = body("release", click, driven=[key])
        assert "effects" not in drawn and not any(o["op"] == "region" for o in drawn["list"])
        assert any("from links" in o.get("text", "") for o in drawn["list"])
    for key in ("width", "height"):
        assert body("release", click, driven=[key])["effects"]["set"]["prompt"] == "Point"
        dragged = body("release", drag, driven=[key])
        assert "set" not in dragged.get("effects", {})
        assert any("linked" in o.get("text", "") for o in dragged["list"])


def test_body_without_a_size_and_its_layout():
    empty = body(status="")
    assert not any(op["op"] == "region" for op in empty["list"])
    assert any(op.get("text") == "no result yet" for op in empty["list"])
    layouts = [body(status=s)["layout"] for s in ("", "loading OpenCV", "1600x900 image, selecting",
                                                  "900x1600 image, 5x5 at 1,1")]
    assert all(layout == layouts[0] for layout in layouts), layouts
    assert layouts[0]["top"] > 148 + 201
    assert body("release", press(100, 200), status="").get("effects") is None


def test_body_takes_the_status_the_filter_writes():
    image, _ = disc(640, 360, (470, 110), 60)
    _, status = answer("select-object", image, x=470, y=110)
    drawn = body(status=status)
    area = area_of(drawn)
    assert abs(area["w"] / area["h"] - 640 / 360) < 1e-6
    event = press(area["x"] + area["w"] * 470.5 / 640, area["y"] + area["h"] * 110.5 / 360)
    assert body("release", event, status)["effects"]["set"] == {"prompt": "Point", "x": 470, "y": 110}


def test_numbers_ignore_feather_and_invert():
    """They say where the thing is, whatever is then done to the mask."""
    from harness import PACK, VALUES, answer, srgb_decode

    import cv2
    import numpy as np

    bgr = cv2.imread(str(PACK / "tests" / "data" / "astronaut.jpg"))
    rgb = srgb_decode(bgr[..., ::-1].astype(np.float32) / 255)
    photo = np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))).astype(np.float32)
    box = {"prompt": "Box", "x": 170, "y": 50, "width": 110, "height": 140}
    answer("select-object", photo, **box)
    plain = dict(VALUES)
    assert plain["width"] and plain["width"] < 200, plain
    for changes in ({"invert": True}, {"feather": 60.0}):
        answer("select-object", photo, **box, **changes)
        assert VALUES == plain, (changes, VALUES, plain)
    answer("select-object", photo, x=5000, y=5000, invert=True)
    assert VALUES["x"] is None and VALUES["width"] is None, VALUES

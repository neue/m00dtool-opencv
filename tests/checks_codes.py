"""Checks of CV Read QR."""

import cv2
import numpy as np

from filters.codes import text_of
from harness import VALUES, answer, picture, srgb_decode

COVERS = {"read-qr"}


def modules(text, border=4):
    """A code as 8-bit modules, black on white, with a quiet zone of `border` modules."""
    encoder = cv2.QRCodeEncoder_create()
    code = encoder.encode(text)  # comes with a quiet zone of its own
    dark = np.flatnonzero((code < 128).any(axis=0))
    code = code[dark[0] : dark[-1] + 1, dark[0] : dark[-1] + 1]
    return cv2.copyMakeBorder(code, *[border] * 4, cv2.BORDER_CONSTANT, value=255)


def code(text, module=6, border=4):
    return cv2.resize(modules(text, border), None, fx=module, fy=module,
                      interpolation=cv2.INTER_NEAREST)


def page(height=480, width=640, level=255):
    return np.full((height, width), level, np.uint8)


def put(sheet, patch, x, y):
    sheet[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
    return sheet


def linear(grey, alpha=None):
    rgb = np.repeat(srgb_decode(grey.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    image = np.dstack((rgb, np.ones(grey.shape, np.float32))).astype(np.float32)
    if alpha is not None:
        image *= alpha[..., None]
    return image


def read(image, **changes):
    (mask, boxes), status = answer("read-qr", image, **changes)
    return mask, boxes, status, dict(VALUES)


def rect(values):
    return tuple(values[k] for k in ("x", "y", "width", "height"))


def test_reads_and_places_one_code():
    patch = code("https://example.com/m00d?n=1", border=4)
    side = patch.shape[0] - 2 * 4 * 6  # without the quiet zone
    mask, boxes, status, values = read(linear(put(page(), patch, 100, 60)))
    assert values["text"] == "https://example.com/m00d?n=1" and values["count"] == 1, status
    wanted = (124, 84, side, side)
    assert max(abs(a - b) for a, b in zip(rect(values), wanted)) <= 2, (values, wanted)
    expected = np.zeros(mask.shape[:2], np.float32)
    expected[84 : 84 + side, 124 : 124 + side] = 1.0
    assert np.abs(mask[..., 0] - expected).sum() / expected.sum() < 0.05
    assert status.startswith("1 code: #1 ") and status.endswith("read"), status


def test_unicode_text():
    _, _, _, values = read(linear(put(page(), code("héllo · 日本語 ✓"), 80, 40)))
    assert values["text"] == "héllo · 日本語 ✓", values


def test_bytes_that_are_not_utf8():
    assert text_of("こんにちは".encode("cp932")) == "こんにちは"
    assert text_of(b"caf\xe9 cr\xe8me") == "café crème"
    assert text_of(b"it\x92s") == "it\x92s"
    assert text_of(bytes(range(256))) == bytes(range(256)).decode("latin-1")


def test_turned_and_seen_at_an_angle():
    patch = code("turned and tilted", module=8)
    h, w = patch.shape
    own = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    for corners in (
        [[320, 30], [520, 240], [310, 450], [100, 240]],  # 45 degrees
        [[180, 80], [470, 130], [450, 390], [190, 430]],  # tilted
    ):
        homography = cv2.getPerspectiveTransform(own, np.float32(corners))
        seen = cv2.warpPerspective(patch, homography, (640, 480), borderValue=255,
                                   flags=cv2.INTER_LINEAR)
        _, _, status, values = read(linear(seen))
        assert values["text"] == "turned and tilted", (corners, status)


def test_several_largest_first_and_choosing_one():
    sheet = page(600, 900)
    put(sheet, code("small", 4), 20, 20)
    put(sheet, code("large", 9), 250, 100)
    put(sheet, code("middle", 6), 640, 350)
    image = linear(sheet)
    mask, _, status, values = read(image)
    assert values["count"] == 3 and values["text"] == "large", (values, status)
    widths = []
    for number, text in enumerate(("large", "middle", "small"), 1):
        only, _, _, chosen = read(image, code=number)
        assert chosen["text"] == text and chosen["count"] == 3, (number, chosen)
        x, y, w, h = rect(chosen)
        widths.append(w)
        assert only[y + h // 2, x + w // 2, 0] == 1.0
        assert only[..., 0].sum() < 1.15 * w * h
    assert widths == sorted(widths, reverse=True)
    assert mask[..., 0].sum() > read(image, code=1)[0][..., 0].sum()
    none, _, status, values = read(image, code=9)
    assert status.startswith("code 9 not found, 3 codes") and not none[..., 0].any()
    assert rect(values) == (None,) * 4 and values["text"] is None and values["count"] == 3


def test_light_on_dark():
    image = linear(255 - put(page(), code("inverted"), 100, 80))
    assert read(image)[3]["text"] == "inverted"
    both = put(page(400, 800), code("dark on light"), 20, 20)
    put(both, 255 - code("light on dark", 5), 420, 120)
    _, _, status, values = read(linear(both))
    assert values["count"] == 2, status
    assert read(linear(both), code=1)[3]["text"] == "dark on light"
    assert read(linear(both), code=2)[3]["text"] == "light on dark"


def test_transparent_background():
    """Black modules on nothing, and white modules on nothing."""
    patch = put(page(), code("on glass"), 120, 70)
    alpha = (patch < 128).astype(np.float32)
    assert read(linear(patch, alpha))[3]["text"] == "on glass"
    assert read(linear(255 - patch, alpha))[3]["text"] == "on glass"


def test_located_but_unreadable():
    patch = code("this one is damaged beyond repair", module=8)
    h, w = patch.shape
    noise = np.random.default_rng(3).integers(0, 2, (16, 16)).astype(np.uint8) * 255
    # Noise over the data, clear of the three finder patterns.
    cover = cv2.resize(noise, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    patch[h // 3 : h // 3 + cover.shape[0], w // 3 : w // 3 + cover.shape[1]] = cover
    mask, boxes, status, values = read(linear(put(page(), patch, 100, 50)))
    assert values["count"] == 1 and values["text"] is None, (values, status)
    assert None not in rect(values) and mask[..., 0].any() and "unreadable" in status


def test_no_code():
    for image in (picture(200, 300), linear(page())):
        mask, boxes, status, values = read(image)
        assert status == "0 codes" and values["count"] == 0 and values["text"] is None
        assert rect(values) == (None,) * 4 and not mask[..., 0].any()
        assert np.array_equal(boxes, image)


def test_grow_and_preview():
    sheet = put(page(), code("scaled", 8), 100, 60)
    full = read(linear(sheet))
    grown = read(linear(sheet), grow=0.5)[0][..., 0].sum()
    assert abs(grown / full[0][..., 0].sum() - 2.25) < 0.15
    half = cv2.resize(linear(sheet), (320, 240), interpolation=cv2.INTER_AREA)
    _, _, _, values = read(half, preview=0.5)
    assert values["text"] == "scaled"
    assert max(abs(a - b) for a, b in zip(rect(values), rect(full[3]))) <= 4, (values, full[3])

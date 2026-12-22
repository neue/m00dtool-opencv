"""Checks of particular filters."""

import math

import numpy as np

from harness import picture, run, srgb_decode

COVERS = {
    "gaussian-blur", "box-blur", "median-blur", "motion-blur", "bilateral", "nl-means-denoise",
    "unsharp-mask", "detail-enhance", "edge-preserving", "stylization", "clahe", "kuwahara",
    "morphology", "color-quantize", "inpaint", "threshold", "canny", "emboss",
}


def test_no_dark_fringe_at_soft_edges():
    """A flat colour that fades out stays that colour: nothing pulls black into it."""
    colour = np.float32([0.6, 0.4, 0.2])
    image = np.zeros((32, 48, 4), np.float32)
    alpha = np.clip(np.linspace(1.5, -0.5, 48), 0, 1).astype(np.float32)
    image[..., :3] = colour * alpha[None, :, None]
    image[..., 3] = alpha
    for node_id in ("bilateral", "nl-means-denoise", "unsharp-mask", "kuwahara"):
        out = run(node_id, image)
        seen = out[..., 3] > 0.05
        straight = out[seen][:, :3] / out[seen][:, 3:]
        assert np.abs(straight - colour).max() < 0.02, f"{node_id}: {np.abs(straight - colour).max()}"


def test_hdr_and_negative_values_survive():
    image = picture()
    image[5:20, 5:20, :3] = 8.0
    image[28:44, 5:20, :3] = -0.2
    keeps = [
        "gaussian-blur", "box-blur", "median-blur", "motion-blur", "bilateral",
        "nl-means-denoise", "unsharp-mask", "detail-enhance", "edge-preserving",
        "stylization", "clahe", "kuwahara", "morphology", "color-quantize", "inpaint",
    ]
    gentle = {
        "gaussian-blur": {"sigma": 1.0}, "box-blur": {"radius": 1.0},
        "motion-blur": {"length": 4.0}, "morphology": {"operation": "Open", "radius": 2.0},
    }
    for node_id in keeps:
        out = run(node_id, image, **gentle.get(node_id, {}))
        assert out[..., :3].max() > 5.0, f"{node_id} lost highlights: {out[..., :3].max()}"
        assert out[..., :3].min() < -0.1, f"{node_id} lost negatives: {out[..., :3].min()}"


def test_median_beyond_five_keeps_range_and_colour():
    image = np.full((40, 40, 4), 1.0, np.float32)
    image[..., :3] = (6.0, 0.18, -0.1)
    out = run("median-blur", image, radius=6.0)
    assert np.abs(out - image).max() < 0.02, np.abs(out - image).max()


def test_inpaint_fills_from_around():
    """Guards OpenCV's float Telea, which answers with values far outside the image."""
    y, x = np.mgrid[0:80, 0:100].astype(np.float32)
    clean = np.dstack((x / 200 + 0.2, y / 200 + 0.2, x * 0 + 0.5, x * 0 + 1.0)).astype(np.float32)
    mask = np.zeros_like(clean)
    mask[30:45, 40:60] = 1.0
    damaged = clean.copy()
    damaged[30:45, 40:60, :3] = 5.0
    for method in ("Telea", "Navier-Stokes"):
        out = run("inpaint", damaged, mask=mask, method=method)
        error = np.abs(out - clean).max()
        assert error < 0.08, f"{method}: off by {error}"
        outside = np.ones(clean.shape[:2], bool)
        outside[25:50, 35:65] = False
        assert np.array_equal(out[outside], damaged[outside]), method


def test_inpaint_with_a_mask_of_another_size():
    image = picture(40, 60)
    mask = np.zeros((10, 15, 4), np.float32)
    mask[3:6, 4:8] = 1.0
    out = run("inpaint", image, mask=mask)
    assert out.shape == image.shape and not np.array_equal(out, image)


def test_threshold_is_exact_above_white():
    image = picture()
    image[..., :3] = 0.2
    image[:, 32:, :3] = 4.0
    out = run("threshold", image, level=1.5)
    assert np.all(out[:, :32, :3] == 0) and np.all(out[:, 32:, :3] == 1)


def test_canny_threshold_means_the_same_at_every_aperture():
    image = np.zeros((32, 32, 4), np.float32)
    image[..., 3] = 1.0
    image[:, 16:, :3] = 1.0
    for aperture in ("3", "5", "7"):
        found = run("canny", image, aperture=aperture, blur=0.0, low=0.4, high=0.8)
        assert found[..., 0].max() == 1.0, aperture
        missed = run("canny", image * [0.02, 0.02, 0.02, 1], aperture=aperture, blur=0.0,
                     low=0.4, high=0.8, domain="Linear")
        assert missed[..., 0].max() == 0.0, aperture


def test_motion_blur_turns_clockwise_like_the_dial():
    image = np.zeros((41, 41, 4), np.float32)
    image[20, 20] = 1.0
    out = run("motion-blur", image, length=20.0, angle=math.radians(45))[..., 0]
    assert out[25, 25] > 0.01 and out[15, 15] > 0.01  # upper left to lower right
    assert out[15, 25] < 1e-4 and out[25, 15] < 1e-4


def test_emboss_is_lit_from_the_angle():
    image = np.zeros((40, 40, 4), np.float32)
    image[..., 3] = 1.0
    image[10:30, 10:30, :3] = 0.5  # a raised square
    out = run("emboss", image, angle=math.radians(225), distance=2.0)[..., 0]  # upper left
    flat = out[2, 2]
    assert out[10, 20] > flat and out[20, 10] > flat, "top and left face the light"
    assert out[29, 20] < flat and out[20, 29] < flat, "bottom and right are in shade"


def test_quantize_sees_a_narrow_colour_on_a_square_image():
    image = np.full((1024, 1024, 4), 1.0, np.float32)
    image[..., :3] = 0.2
    image[:, 512:, :3] = (0.1, 0.1, 0.6)
    image[:, 101:141, :3] = (0.8, 0.02, 0.02)  # between any regular sample columns
    out = run("color-quantize", image, colors=8)
    assert np.abs(out[500, 120, :3] - (0.8, 0.02, 0.02)).max() < 0.01, out[500, 120]


def test_inpaint_is_not_upset_by_a_distant_highlight():
    y, x = np.mgrid[0:200, 0:200].astype(np.float32)
    ramp = (x + y) / 400 * 0.05
    image = np.dstack((ramp, ramp, ramp, np.ones_like(ramp))).astype(np.float32)
    image[0:3, 0:3, :3] = 1000.0
    mask = np.zeros_like(image)
    mask[100:140, 100:140] = 1.0
    for method in ("Telea", "Navier-Stokes"):
        out = run("inpaint", image, mask=mask, method=method, grow=0.0)
        error = np.abs(out[100:140, 100:140, 0] - ramp[100:140, 100:140]).max()
        assert error < 0.008, f"{method}: off by {error}"
        assert len(np.unique(out[100:140, 100:140, 0])) > 100, f"{method} fill is banded"


def test_inpaint_fills_separate_holes():
    image = picture(80, 100)
    mask = np.zeros_like(image)
    mask[5:12, 5:12] = 1.0
    mask[60:70, 80:92] = 1.0
    image[5:12, 5:12, :3] = 9.0
    image[60:70, 80:92, :3] = 9.0
    out = run("inpaint", image, mask=mask, grow=0.0)
    assert out[..., :3].max() < 1.5


def test_inpaint_reads_mask_grey_as_shown():
    image = picture()
    for shown, filled in ((100, False), (160, True)):
        mask = np.zeros_like(image)
        mask[..., 3] = 1.0
        mask[10:30, 10:30, :3] = srgb_decode(np.float32([shown / 255]))
        out = run("inpaint", image, mask=mask, grow=0.0)
        assert (not np.array_equal(out, image)) == filled, shown


def test_morphology_preview_matches_the_full_render():
    def reach(preview, radius, iterations):
        image = np.zeros((201, 201, 4), np.float32)
        image[100, 100] = 1.0
        out = run("morphology", image, preview=preview, operation="Dilate", shape="Rectangle",
                  radius=radius * preview, iterations=iterations)
        return np.count_nonzero(out[100, :, 0]) / preview

    for radius, iterations in ((1, 10), (3, 10), (5, 10)):
        full = reach(1.0, radius, iterations)
        for preview in (0.5, 0.25):
            seen = reach(preview, radius, iterations)
            assert abs(seen - full) <= 0.15 * full, (radius, iterations, preview, seen, full)


def test_wide_gaussian_keeps_the_frame_edge():
    image = np.full((200, 320, 4), 0.5, np.float32)
    image[:, :8] = 1.0
    for sigma in (16.0, 50.0, 100.0):
        out = run("gaussian-blur", image, sigma=sigma, direction="Horizontal")
        reach = int(4 * sigma)
        offsets = np.arange(-reach, reach + 1)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()
        row = np.pad(image[0, :, 0], reach, mode="edge")
        exact = np.convolve(row, kernel, mode="valid")
        assert np.abs(out[0, :, 0] - exact).max() < 0.01, sigma

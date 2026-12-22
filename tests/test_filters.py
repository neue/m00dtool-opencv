# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10,<5",
# ]
# ///
"""Checks every node against m00d's pixel contract, without m00d.

    uv run --script tests/test_filters.py [--only node-id,node-id]

Params and their limits come from the manifest, so a new node is covered by adding it.
The checks of particular nodes are in the checks_*.py files beside this one, each with a
`COVERS` set of node ids. The model files must be there (`worker/fetch_models.py`).
"""

import importlib
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import NODES, SPECS, picture, run, srgb_decode, srgb_encode  # noqa: E402

ONLY = set()
if "--only" in sys.argv:
    ONLY = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    missing = ONLY - set(SPECS)
    assert not missing, f"not in the manifest: {missing}"
    for node_id in set(SPECS) - ONLY:
        del SPECS[node_id]


def test_manifest_and_worker_agree():
    if ONLY:
        assert ONLY <= set(NODES), ONLY - set(NODES)
    else:
        assert set(SPECS) == set(NODES), set(SPECS) ^ set(NODES)


def test_defaults_are_finite():
    for node_id in SPECS:
        out = run(node_id, picture())
        assert np.isfinite(out).all(), node_id


def test_same_request_same_pixels():
    """m00d caches results, so a worker has to be deterministic."""
    for node_id in SPECS:
        first, second = run(node_id, picture()), run(node_id, picture())
        assert np.abs(first - second).max() < 1e-6, node_id


def test_tiny_images_and_param_limits():
    sizes = [(1, 1), (1, 7), (7, 1), (2, 3), (5, 5), (17, 9)]
    for node_id, spec in SPECS.items():
        variants = [{}]
        for param in spec["params"]:
            key = param["key"]
            if param["kind"] in ("slider", "number", "fader"):
                variants += [{key: param["min"]}, {key: param["max"]}]
            elif param["kind"] == "combo":
                variants += [{key: value} for value in param["values"]]
            elif param["kind"] == "toggle":
                variants += [{key: True}, {key: False}]
        for height, width in sizes:
            for changes in variants:
                try:
                    out = run(node_id, picture(height, width), **changes)
                except Exception as error:
                    raise AssertionError(f"{node_id} {width}x{height} {changes}: {error}") from error
                assert np.isfinite(out).all(), f"{node_id} {width}x{height} {changes}"


def test_all_params_at_their_limits_together():
    for node_id, spec in SPECS.items():
        for end in ("min", "max"):
            changes = {p["key"]: p[end] for p in spec["params"] if end in p}
            out = run(node_id, picture(), **changes)
            assert np.isfinite(out).all(), f"{node_id} at {end}"


def test_entirely_transparent():
    for node_id in SPECS:
        out = run(node_id, np.zeros((12, 16, 4), np.float32))
        assert np.isfinite(out).all(), node_id


def test_neutral_params_hand_the_input_on():
    for node_id, spec in SPECS.items():
        neutral = spec.get("neutral")
        if neutral:
            image = picture()
            out = run(node_id, image, **neutral)
            assert np.array_equal(out, image), node_id


def test_nan_input_does_not_crash():
    image = picture()
    image[3, 4] = (np.nan, np.inf, -np.inf, 1.0)
    for node_id in SPECS:
        out = run(node_id, image)
        assert np.isfinite(out).all(), node_id


def test_srgb_round_trip():
    values = np.float32([-4.0, -0.01, 0.0, 0.002, 0.5, 1.0, 16.0])
    assert np.allclose(srgb_decode(srgb_encode(values)), values, rtol=1e-5, atol=1e-7)


def test_alpha_and_transparent_pixels():
    """Colour filters leave alpha and uncovered pixels exactly as they were."""
    spatial = {"gaussian-blur", "box-blur", "median-blur", "motion-blur", "morphology", "inpaint"}
    image = picture()
    alpha = np.linspace(0.0, 1.0, image.shape[1], dtype=np.float32)
    image *= alpha[None, :, None]
    image[10:14, 10:14] = (0.2, 0.1, 0.05, 0.0)  # additive light: colour, no coverage
    for node_id in set(SPECS) - spatial:
        if SPECS[node_id]["outputs"][0]["name"] in ("mask", "swatches"):
            continue  # its first output is new, not a filtered copy
        out = run(node_id, image)
        assert np.isfinite(out).all(), node_id
        assert np.array_equal(out[..., 3], image[..., 3]), f"{node_id} changed alpha"
        hidden = image[..., 3] == 0
        assert np.array_equal(out[hidden], image[hidden]), f"{node_id} changed uncovered pixels"


def main():
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for path in sorted(Path(__file__).resolve().parent.glob("checks_*.py")):
        module = importlib.import_module(path.stem)
        if ONLY and not ONLY & module.COVERS:
            continue
        tests += [(f"{path.stem[7:]}: {name}", test)
                  for name, test in vars(module).items() if name.startswith("test_")]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f"ok   {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

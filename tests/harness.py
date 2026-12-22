# Shared by test_filters.py and the checks_*.py files.
import math
import sys
import threading
import tomllib
from pathlib import Path

import cv2
import numpy as np

PACK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACK / "worker"))

from filters import NODES  # noqa: E402
from m00d_worker import Request  # noqa: E402
from pixels import sanitize, srgb_decode, srgb_encode  # noqa: E402

MANIFEST = tomllib.loads((PACK / "m00d-pack.toml").read_text())
SPECS = {node["id"]: node for node in MANIFEST["node"]}
VALUED = {"slider", "fader", "number", "angle", "combo", "toggle", "text"}


VALUES = {}  # the value outputs of the last request


class Silent:
    reports = False


def defaults(node_id):
    values = {}
    for param in SPECS[node_id]["params"]:
        if param["kind"] in VALUED:
            value = param["default"]
            values[param["key"]] = math.radians(value) if param["kind"] == "angle" else value
    return values


def run(node_id, image, mask=None, domain=None, preview=1.0, other=None, **changes):
    """The first output of one request."""
    return answer(node_id, image, mask, domain, preview, other, **changes)[0][0]


def square_mask(image):
    mask = np.zeros_like(image)
    h, w = image.shape[:2]
    mask[h // 3 : h // 3 * 2 + 1, w // 3 : w // 3 * 2 + 1] = 1.0
    return mask


def check_value(node_id, name, kind, value):
    """What m00d accepts for a value output."""
    if value is None:
        return
    where = f"{node_id}.{name} = {value!r}"
    if kind == "number":
        assert type(value) in (int, float) and math.isfinite(value), where
    elif kind == "text":
        assert isinstance(value, str) and len(value.encode()) <= 65536, where
    else:
        assert len(value) in (3, 4) and all(type(v) in (int, float) and math.isfinite(v) for v in value), where


def answer(node_id, image, mask=None, domain=None, preview=1.0, other=None, **changes):
    """One request, as the worker would make it (the inputs read-only): every image output,
    and the status it published. `mask` is the second input of a filter that takes one;
    `other` is the second input of any node that has one (default: a centred square)."""
    declared_inputs = [entry["name"] for entry in SPECS[node_id]["inputs"]]
    inputs = {}
    given = [image, mask if other is None else other]
    for name, value in zip(declared_inputs, given):
        value = square_mask(image) if value is None else value.copy()
        value.flags.writeable = False
        inputs[name] = sanitize(value) if name == "image" else value
    message = {
        "node": node_id,
        "scale": preview,
        "domain": domain or SPECS[node_id].get("domain", "Linear"),
        "params": {**defaults(node_id), **changes},
    }
    size = (image.shape[1], image.shape[0])
    request = Request(message, inputs, size, Silent(), threading.Event())
    out = NODES[node_id](request)
    outputs = out if isinstance(out, tuple) else (out,)
    declared = SPECS[node_id]["outputs"]
    images = [o for o in declared if o["type"] == "image"]
    values = {o["name"]: o["type"] for o in declared if o["type"] != "image"}
    assert len(outputs) == len(images), f"{node_id}: {len(outputs)} images"
    assert set(request.values) == set(values), f"{node_id}: values {set(request.values)}"
    for name, kind in values.items():
        check_value(node_id, name, kind, request.values[name])
    VALUES.clear()
    VALUES.update(request.values)
    for entry, out in zip(images, outputs):
        like = inputs[entry.get("like", declared_inputs[0])]
        assert out.shape == like.shape, f"{node_id}.{entry['name']}: shape {out.shape}, not {like.shape}"
        assert out.dtype == np.float32, f"{node_id}: {out.dtype}"
    return outputs, request.status


def picture(height=48, width=64, seed=0):
    """An opaque SDR picture with an edge, a ramp and a little noise."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rgb = np.dstack((x / width, y / height, np.full_like(x, 0.3))) * 0.6 + 0.1
    rgb[: height // 2, width // 2 :] = 0.85
    rgb += np.random.default_rng(seed).normal(0, 0.01, rgb.shape).astype(np.float32)
    rgb = np.clip(rgb, 0, 1)
    return np.dstack((rgb, np.ones((height, width), np.float32))).astype(np.float32)

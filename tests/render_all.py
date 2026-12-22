# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10,<5",
# ]
# ///
"""Renders every image output of every node through the real m00d, at default params.

    uv run --script tests/render_all.py --m00d /path/to/m00d [--out DIR] [--image FILE]

It writes a test image and one graph per node into DIR, runs `m00d render` on each with
`--trust-packs`, and makes `sheet.png` of the results to look at.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"  # before cv2 is imported

import cv2
import numpy as np

PACK = Path(__file__).resolve().parent.parent


def test_image(path):
    """Gradients, hard edges, fine lines, noise and uneven light."""
    h, w = 360, 480
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    image = np.dstack((x / w, y / h, 1.0 - x / w)) * 0.7 + 0.1
    cv2.circle(image, (130, 120), 70, (0.95, 0.9, 0.85), -1, cv2.LINE_AA)
    cv2.rectangle(image, (260, 60), (420, 180), (0.1, 0.12, 0.15), -1)
    for i in range(8):
        cv2.line(image, (40 + i * 22, 230), (60 + i * 22, 330), (0.05, 0.05, 0.05), 1 + i // 3)
    cv2.putText(image, "m00d", (250, 290), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (1, 1, 1), 5)
    image[200:, 240:] *= np.linspace(1.0, 0.35, w - 240)[None, :, None]
    noise = np.random.default_rng(1).normal(0.0, 0.035, image.shape)
    image = np.clip(image + noise, 0, 1)
    cv2.imwrite(str(path), (image[..., ::-1] * 255).astype(np.uint8))


def test_mask(path):
    mask = np.zeros((360, 480), np.uint8)
    cv2.circle(mask, (330, 280), 14, 255, -1)
    cv2.line(mask, (30, 40), (220, 200), 255, 7)
    cv2.imwrite(str(path), mask)


def inputs_for(out):
    """Pictures the detectors can find something in: a face, a QR code, a shape to measure
    and a piece of the portrait to look for in it."""
    portrait = PACK / "tests" / "data" / "astronaut.jpg"
    photo = cv2.imread(str(portrait))
    piece = out / "piece.png"
    cv2.imwrite(str(piece), photo[60:260, 150:300])
    code = out / "qr.png"
    symbol = cv2.QRCodeEncoder.create().encode("m00d")
    symbol = cv2.resize(symbol, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    page = np.full((360, 480), 255, np.uint8)
    page[60 : 60 + symbol.shape[0], 120 : 120 + symbol.shape[1]] = symbol
    cv2.imwrite(str(code), page)
    return portrait, piece, code


def graph(node, node_type, inputs, properties, slot=0):
    nodes, links = [], []
    for index, name in enumerate(inputs):
        link = index + 1
        nodes.append(
            {
                "id": 10 + index, "type": "core/input", "title": name, "pos": [0, 240 * index],
                "size": [210, 210], "flags": {}, "order": index, "mode": 0, "inputs": [],
                "outputs": [{"name": "image", "type": "image", "links": [link]}],
                "properties": {"width": 0, "height": 0, "imageUrl": ""},
            }
        )
        links.append([link, 10 + index, 0, 2, index, "image"])
    out_link = len(inputs) + 1
    nodes.append(
        {
            "id": 2, "type": node_type, "title": node["title"], "pos": [300, 0],
            "size": [210, 200], "flags": {}, "order": len(inputs), "mode": 0,
            "inputs": [
                {"name": name, "type": "image", "link": index + 1}
                for index, name in enumerate(inputs)
            ],
            "outputs": [
                {"name": entry["name"], "type": entry["type"],
                 "links": [out_link] if index == slot else []}
                for index, entry in enumerate(node["outputs"])
            ],
            "properties": properties,
        }
    )
    nodes.append(
        {
            "id": 3, "type": "core/output", "title": "", "pos": [600, 0], "size": [210, 300],
            "flags": {}, "order": len(inputs) + 1, "mode": 0,
            "inputs": [{"name": "image", "type": "image", "link": out_link}], "outputs": [],
            "properties": {"showAsBackground": True},
        }
    )
    links.append([out_link, 2, slot, 3, 0, "image"])
    return {
        "last_node_id": 20, "last_link_id": out_link, "version": 0.4, "config": {},
        "extra": {}, "groups": [], "nodes": nodes, "links": links,
    }


def srgb8(linear):
    a = np.clip(linear, 0.0, 1.0)
    encoded = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return np.rint(encoded * 255).astype(np.uint8)


def load(file):
    """An 8-bit sRGB preview of a render, or of the test image."""
    image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    if image.dtype == np.float32:
        return srgb8(image[..., :3])
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image[..., :3]


def check(file, opaque=True):
    """What is wrong with a render's values, or None."""
    image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if image is None:
        return "cannot be read"
    if not np.isfinite(image).all():
        return "has NaN or infinity"
    colour = image[..., :3]
    # The test image is SDR and opaque. Sharpening and relief overshoot it, within reason.
    if colour.min() < -1.0 or colour.max() > 4.0:
        return f"values from {colour.min():.2f} to {colour.max():.2f}"
    if opaque and image.shape[2] == 4 and np.abs(image[..., 3] - 1.0).max() > 1e-3:
        return "alpha changed"
    return None


def contact_sheet(files, path, columns=4):
    tiles = []
    for name, file in files:
        image = load(file) if file else None
        if image is None:
            image = np.zeros((360, 480, 3), np.uint8)
        image = cv2.resize(image, (480, 360))
        cv2.rectangle(image, (0, 0), (480, 30), (0, 0, 0), -1)
        cv2.putText(image, name, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(image)
    while len(tiles) % columns:
        tiles.append(np.zeros((360, 480, 3), np.uint8))
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m00d", required=True, help="the m00d executable")
    parser.add_argument("--out", help="where to write (default: a temporary folder)")
    parser.add_argument("--image", help="an image to use instead of the generated one")
    args = parser.parse_args()

    out = Path(args.out or tempfile.mkdtemp(prefix="m00dtool-opencv-"))
    out.mkdir(parents=True, exist_ok=True)
    image = Path(args.image) if args.image else out / "input.png"
    if not args.image:
        test_image(image)
    mask = out / "mask.png"
    test_mask(mask)

    portrait, piece, code = inputs_for(out)
    manifest = tomllib.loads((PACK / "m00d-pack.toml").read_text())
    pack_id = manifest["pack"]["id"]
    files, failed = [("input", image)], []
    renders = [
        (node, slot, node["id"] if slot == 0 else f"{node['id']}-{entry['name']}")
        for node in manifest["node"]
        for slot, entry in enumerate(node["outputs"])
        if entry["type"] == "image"
    ]
    for node, slot, name_of_render in renders:
        inputs = [entry["name"] for entry in node["inputs"]]
        # Something for each detector to find, unless another image was asked for.
        source = image
        if not args.image:
            finds = {"face-detect", "object-detect", "select-object", "subject-mask", "find-object"}
            if node["id"] in finds:
                source = portrait
            elif node["id"] == "read-qr":
                source = code
            elif node["id"] == "mask-bounds":
                source = mask
        document = out / f"{name_of_render}.json"
        result = out / f"{name_of_render}.exr"
        properties = {p["key"]: p["default"] for p in node.get("params", []) if "default" in p}
        if "domain" in node:
            properties["domain"] = node["domain"]
        data = graph(node, f"ext/{pack_id}/{node['id']}", inputs, properties, slot)
        document.write_text(json.dumps(data, indent=1))
        result.unlink(missing_ok=True)

        command = [args.m00d, "render", str(document), "--packs-dir", str(PACK.parent)]
        command += ["--trust-packs", "--node", "3", "-o", str(result)]
        for index, name in enumerate(inputs):
            given = {"mask": mask, "object": piece}.get(name, source)
            command += ["-i", f"{10 + index}={given}"]
        start = time.monotonic()
        done = subprocess.run(command, capture_output=True, text=True, timeout=600)
        seconds = time.monotonic() - start
        rendered = done.returncode == 0 and result.exists()
        opaque = node["outputs"][slot]["name"] not in ("cutout", "aligned", "flattened")
        wrong = check(result, opaque) if rendered else done.stderr[-2000:]
        print(f"{'FAIL' if wrong else 'ok  '} {name_of_render:<20} {seconds:5.1f}s")
        if wrong:
            failed.append(name_of_render)
            print(wrong)
        files.append((name_of_render, result if rendered else None))

    contact_sheet(files, out / "sheet.png")
    print(f"\n{len(renders) - len(failed)}/{len(renders)} passed")
    print(f"results in {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

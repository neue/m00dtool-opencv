"""The model files of the pack, in models/: where each comes from and what it must be.

m00d's trust check does not cover these files (they are not in [worker].sources), so each
is checked against its SHA-256 before it is loaded. Standard library only: the build
script, fetch_models.py, reads the list too."""

import hashlib
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "models"
ZOO = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
)

# name: (file, bytes, SHA-256, URL). The first three ship with the pack.
MODELS = {
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
    "text": (
        "text_detection_en_ppocrv3_2023may.onnx",
        2423490,
        "03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587",
        ZOO + "text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx",
    ),
    "u2netp": (
        "u2netp.onnx",
        4574861,
        "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
    ),
    "yolox": (
        "object_detection_yolox_2022nov.onnx",
        35858002,
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        ZOO + "object_detection_yolox/object_detection_yolox_2022nov.onnx",
    ),
    "efficientsam": (
        "image_segmentation_efficientsam_ti_2025april.onnx",
        48312857,
        "4eb496e0a7259d435b49b66faf1754aa45a5c382a34558ddda9a8c6fe5915d77",
        ZOO + "image_segmentation_efficientsam/image_segmentation_efficientsam_ti_2025april.onnx",
    ),
}

BUILD = "packs build m00dtool-opencv"
_checked = {}  # name -> (size, modified) it had when its hash was right


def digest(path):
    total = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            total.update(block)
    return total.hexdigest()


def path(name):
    """The checked file of a model, as a string for OpenCV. Raises with what to do when it
    is missing or is not the file the pack was made with."""
    file, size, sha256, _ = MODELS[name]
    found = FOLDER / file
    try:
        stat = found.stat()
    except OSError:
        raise ValueError(f"model {file} is missing: run `{BUILD}` in the console") from None
    seen = (stat.st_size, stat.st_mtime_ns)
    if _checked.get(name) != seen:
        if stat.st_size != size or digest(found) != sha256:
            raise ValueError(f"model {file} is damaged: run `{BUILD}` in the console")
        _checked[name] = seen
    return str(found)

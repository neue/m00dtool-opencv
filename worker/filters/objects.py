"""Object detection with YOLOX-S (node object-detect): the 80 COCO classes.

Image outputs: a mask of the chosen boxes, and the image with every box numbered and
named. Value outputs: one object's box and class name, and how many there are."""

import difflib

import cv2
import numpy as np

import models

from . import node
from .common import (bgr8, choose, describe, draw_shape, full_size, grown, inside, mask_image,
                     numbers_of, outlined, publish, resized, show_last, soften)

CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)
# What may be typed for a class: its name, the usual plurals, and a few irregular ones.
NAMES = {name + ending: index for index, name in enumerate(CLASSES) for ending in ("", "s", "es")}
NAMES.update({other: CLASSES.index(name) for other, name in (
    ("people", "person"), ("knives", "knife"), ("mice", "mouse"), ("ski", "skis"),
    ("scissor", "scissors"))})

SIZE = 640  # the side of the square the network takes
# Where each of the network's 8400 predictions is anchored, and the step of its grid.
GRID = np.concatenate([
    np.stack(np.meshgrid(np.arange(SIZE // step), np.arange(SIZE // step)), 2).reshape(-1, 2)
    for step in (8, 16, 32)
]).astype(np.float32)
STEP = np.concatenate([np.full((SIZE // step) ** 2, step, np.float32) for step in (8, 16, 32)])[:, None]

_network = None


def network():
    global _network
    if _network is None:
        _network = cv2.dnn.readNet(models.path("yolox"))
    return _network


def wanted_classes(text):
    """The class numbers a comma separated list names; None for an empty list (all)."""
    found = set()
    for entry in text.split(","):
        name = " ".join(entry.lower().split())
        if not name:
            continue
        if name not in NAMES:
            close = difflib.get_close_matches(name, CLASSES, 3)
            hint = f"did you mean {' or '.join(close)}?" if close else (
                "it knows the 80 COCO classes, such as person, car, dog, chair and cup")
            raise ValueError(f"object detect has no class {name[:40]!r}: {hint}")
        found.add(NAMES[name])
    return found or None


def detect(request, src, classes, confidence, overlap_allowed):
    """(box, class number) of each object, largest first; boxes are (x, y, w, h) in the
    image's pixels."""
    height, width = src.shape[:2]
    # The picture goes in the top left of a grey square, as the model was trained: BGR,
    # 0..255, not normalised. The zoo's demo passes RGB, with which blue things come out
    # as "orange".
    ratio = min(SIZE / width, SIZE / height)
    small = bgr8(resized(src, ratio))
    canvas = np.full((SIZE, SIZE, 3), 114, np.float32)
    canvas[: small.shape[0], : small.shape[1]] = small

    net = network()
    request.check_cancelled()
    net.setInput(canvas.transpose(2, 0, 1)[None])
    predicted = net.forward()[0]  # per anchor: cx, cy, w, h, objectness, 80 classes
    request.check_cancelled()

    scores = predicted[:, 4:5] * predicted[:, 5:]
    best = scores.argmax(axis=1)
    score = scores.max(axis=1)
    keep = score > confidence
    if classes is not None:
        keep &= np.isin(best, list(classes))
    if not keep.any():
        return []
    centre = (predicted[keep, :2] + GRID[keep]) * STEP[keep]
    size = np.exp(predicted[keep, 2:4]) * STEP[keep]
    # Back to the image's pixels; the two sides are scaled by what they were resized by.
    back = np.float32((width / small.shape[1], height / small.shape[0]))
    boxes = np.concatenate(((centre - size / 2) * back, size * back), axis=1).tolist()
    best, score = best[keep], score[keep]
    # Per class, so that a person on a horse does not remove the horse.
    chosen = cv2.dnn.NMSBoxesBatched(boxes, score.tolist(), best.tolist(), confidence,
                                     overlap_allowed)

    found = []
    for index in np.ravel(chosen):
        box = grown(boxes[index], 0.0)
        visible = inside(box, width, height)
        if visible[2] and visible[3]:
            found.append((box, int(best[index]), visible))
    found.sort(key=lambda f: (-f[2][2] * f[2][3], f[2], f[1]))
    return [(box, number) for box, number, _ in found]


def annotated(src, boxes, names, chosen, shape):
    """The image with every box outlined as `shape`, numbered, and named inside its
    lower edge."""
    height, width = src.shape[:2]
    text_size = 0.75 * max(0.6, max(width, height) / 1200)

    def draw(canvas, found, thickness):
        box, name = found
        draw_shape(canvas, box, shape, 255, thickness)
        x, y, w, h = inside(box, width, height)
        cv2.putText(canvas, name, (x + 3 * thickness, y + h - 3 * thickness),
                    cv2.FONT_HERSHEY_SIMPLEX, text_size, 255, thickness, cv2.LINE_AA)
        return x, y

    return outlined(src, list(zip(boxes, names)), chosen, draw)


@node("object-detect")
def object_detect(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    classes = wanted_classes(request.text("classes"))
    show_last(request, src)

    found = detect(request, src, classes,
                   min(max(request.number("confidence", 0.5), 0.01), 0.99),
                   min(max(request.number("overlap", 0.5), 0.05), 0.95))
    amount = request.number("grow")
    boxes = [grown(box, amount) for box, _ in found]
    names = [CLASSES[number] for _, number in found]
    wanted, chosen = choose(request, "object", len(boxes))
    shape = request.text("shape", "Rectangle")
    scale = request.scale if request.scale > 0 else 1.0
    seen = [full_size(inside(box, width, height), scale) for box in boxes]
    first = max(wanted, 1)
    request.values = {**numbers_of(seen, wanted),
                      "label": names[first - 1] if first <= len(names) else None}
    publish(request, src, describe("object", seen, wanted, names))

    coverage = np.zeros((height, width), np.uint8)
    for number in chosen:
        draw_shape(coverage, boxes[number - 1], shape, 255, -1)
    coverage = soften(request, coverage.astype(np.float32) / 255.0)
    return mask_image(coverage), annotated(src, boxes, names, chosen, shape)

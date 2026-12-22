"""Face detection: YuNet, a small network whose model ships with the pack, or OpenCV's
Haar cascades, which ship inside OpenCV. Cat faces have Haar cascades only.

Image outputs: a mask of the faces, and the image with the faces boxed. Number outputs:
one face's box and how many there are. Every box goes to the node's body as text
(`status`)."""

import cv2
import numpy as np

from models import path
from pixels import Colour, to8

from . import node
from .common import (bgr8, choose, describe, draw_shape, full_size, grown, inside, mask_image,
                     numbers_of, overlap, overlay, publish, resized, show_last, soften)

CASCADES = {
    "Frontal": "haarcascade_frontalface_default.xml",
    "Frontal alt": "haarcascade_frontalface_alt2.xml",
    "Profile": "haarcascade_profileface.xml",
}
CAT_CASCADES = ("haarcascade_frontalcatface.xml", "haarcascade_frontalcatface_extended.xml")
# Long sides YuNet searches besides `detect_size`: it misses a face that fills a much
# larger picture than these.
YUNET_SIDES = (640, 320)
# The least side of YuNet's input. Below it (OpenCV pads to 32 only) it returns noise,
# NaN and answers that differ from run to run.
YUNET_LEAST = 64
_loaded = {}


def cascade(file):
    if file not in _loaded:
        classifier = cv2.CascadeClassifier(cv2.data.haarcascades + file)
        if classifier.empty():
            raise ValueError(f"OpenCV could not load {file}")
        _loaded[file] = classifier
    return _loaded[file]


def yunet():
    model = path("yunet")
    if model not in _loaded:
        _loaded[model] = cv2.FaceDetectorYN.create(model, "", (320, 320), 0.7, 0.3, 5000)
    return _loaded[model]


def padded(picture):
    """Black added right and below, to whole 32s and at least `YUNET_LEAST` a side."""
    bottom, right = (max(YUNET_LEAST, (side + 31) // 32 * 32) - side for side in picture.shape[:2])
    return cv2.copyMakeBorder(picture, 0, bottom, 0, right, cv2.BORDER_CONSTANT)


def alike(a, b):
    """Intersection over union: high only for boxes of about one size in one place."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / (a[2] * a[3] + b[2] * b[3] - width * height)


def merged(found, measure=overlap):
    """Detections (score, box, source) grouped by the spot they are on, the surest first
    in each group. Of two boxes on one spot the surer one stands for it, whichever is
    larger."""
    groups = []
    for hit in sorted(found, key=lambda f: (-f[0], -f[1][2] * f[1][3], f[1])):
        for group in groups:
            if measure(hit[1], group[0][1]) >= 0.5:
                group.append(hit)
                break
        else:
            groups.append([hit])
    return groups


def shrunk(request, src, fallback):
    """The copy of the image that is searched, no longer than `detect_size`: faster, and
    about the same in a preview as in the full render."""
    longest = max(src.shape[:2])
    return resized(src, min(1.0, max(64, request.integer("detect_size", fallback)) / longest))


def largest_first(boxes, src, searched):
    """Boxes of the searched copy, in the image's pixels and in the order of numbering."""
    sx, sy = src.shape[1] / searched.shape[1], src.shape[0] / searched.shape[0]
    boxes = sorted(boxes, key=lambda b: (-b[2] * b[3], b[0], b[1]))
    return [(x * sx, y * sy, w * sx, h * sy) for x, y, w, h in boxes]


def yunet_faces(request, src):
    """Faces as (x, y, w, h) in the image's pixels, largest first."""
    picture = bgr8(shrunk(request, src, 1280))
    longest = max(picture.shape[:2])
    detector = yunet()
    detector.setScoreThreshold(min(max(request.number("confidence", 0.7), 0.05), 0.99))
    least = request.number("min_size", 0.05) * min(picture.shape[:2])
    found = []
    for side in sorted({longest, *(min(side, longest) for side in YUNET_SIDES)}, reverse=True):
        request.check_cancelled()
        searched = resized(picture, side / longest)
        height, width = searched.shape[:2]
        given = padded(searched)
        detector.setInputSize((given.shape[1], given.shape[0]))
        sx, sy = picture.shape[1] / width, picture.shape[0] / height
        rows = detector.detect(given)[1]
        for row in () if rows is None else rows:
            x, y, w, h = (float(v) for v in row[:4])
            box = (x * sx, y * sy, w * sx, h * sy)
            visible = inside(box, picture.shape[1], picture.shape[0])
            if visible[2] >= 1 and visible[3] >= 1 and max(box[2:]) >= least:
                found.append((float(row[14]), box, side))
    return largest_first([group[0][1] for group in merged(found)], src, picture)


def haar(request, src, files, mirrored, detect_size, min_size, strictness, step):
    """What the cascades find, as (windows that agreed, box, file) in the pixels of the
    searched copy, and that copy. The last four are the params' defaults."""
    small = shrunk(request, src, detect_size)
    grey = to8(Colour(small, "Gamma").luma()).reshape(small.shape[:2])
    greys = [grey]
    if request.flag("equalize", True):
        # Both are searched: equalizing finds faces in flat light, and loses them on a
        # large white backdrop.
        greys.append(cv2.equalizeHist(grey))

    least = max(1, round(request.number("min_size", min_size) * min(grey.shape)))
    step = min(max(request.number("scale_step", step), 1.01), 2.0)
    if max(grey.shape) > 1920:
        step = max(step, 1.03)  # finer steps on a large copy take many gigabytes
    options = {
        "scaleFactor": step,
        "minNeighbors": max(1, request.integer("min_neighbors", strictness)),
        "minSize": (least, least),
    }
    found = []
    for picture in greys:
        for file in files:
            for flipped in (False, True) if mirrored else (False,):
                request.check_cancelled()
                searched = cv2.flip(picture, 1) if flipped else picture
                rects, counts = cascade(file).detectMultiScale2(searched, **options)
                for (x, y, w, h), count in zip(rects, np.ravel(counts)):
                    if flipped:
                        x = picture.shape[1] - x - w
                    found.append((int(count), (float(x), float(y), float(w), float(h)), file))
    return found, grey


def faces(request, src):
    model = request.text("model", "YuNet")
    if model not in CASCADES:
        return yunet_faces(request, src)
    # The profile cascade knows one side only; mirrored, it finds the other.
    found, grey = haar(request, src, (CASCADES[model],), model == "Profile", 1280, 0.05, 5, 1.1)
    return largest_first([group[0][1] for group in merged(found)], src, grey)


def cat_faces(request, src):
    found, grey = haar(request, src, CAT_CASCADES, False, 480, 0.08, 3, 1.03)
    # Only boxes both cascades agree on: either one alone takes paws, noses, patches of
    # fur and human features for cats several times as often. They have to agree on the
    # size too, or a nose found inside a face would stand for the face.
    agreed = [(sum(hit[0] for hit in group), group[0][1], None)
              for group in merged(found, alike) if len({hit[2] for hit in group}) == 2]
    return largest_first([group[0][1] for group in merged(agreed)], src, grey)


def report(request, noun, shape, detect):
    """A detector node: the mask and boxes of what `detect` finds, and their numbers."""
    src = request.inputs["image"]
    height, width = src.shape[:2]
    show_last(request, src)

    amount = request.number("grow")
    boxes = [grown(box, amount) for box in detect(request, src)]
    wanted, chosen = choose(request, "face", len(boxes))
    shape = request.text("shape", shape)
    scale = request.scale if request.scale > 0 else 1.0
    seen = [full_size(inside(box, width, height), scale) for box in boxes]
    request.values = numbers_of(seen, wanted)
    publish(request, src, describe(noun, seen, wanted))

    coverage = np.zeros((height, width), np.uint8)
    for number in chosen:
        draw_shape(coverage, boxes[number - 1], shape, 255, -1)
    coverage = soften(request, coverage.astype(np.float32) / 255.0)
    return mask_image(coverage), overlay(src, boxes, chosen, shape)


@node("face-detect")
def face_detect(request):
    return report(request, "face", "Rectangle", faces)


@node("cat-face-detect")
def cat_face_detect(request):
    return report(request, "cat face", "Ellipse", cat_faces)

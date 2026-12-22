"""Finding one picture in another by features (node find-object).

Features of the "object" input are matched to features of "image", and a homography is
fitted to the matches with RANSAC. It counts as found only when enough matches agree and
the outline it gives could be a flat thing seen by a camera."""

import math

import cv2
import numpy as np

from pixels import sanitize

from . import node
from .common import (bgr8, full_size, mask_image, outlined, publish, resized, show_last,
                     soften)

REPROJECTION = 4.0  # pixels of the searched image within which a match agrees
AROUND = 16  # pixels kept around a cut-out object, for the features on its edge


def finder(method):
    """The feature detector and the distance its descriptors are compared by."""
    if method == "ORB":
        return cv2.ORB_create(nfeatures=8000, nlevels=12), cv2.NORM_HAMMING
    if method == "AKAZE":
        return cv2.AKAZE_create(), cv2.NORM_HAMMING
    # Without the precise upscale SIFT's positions are shifted by part of a pixel, which
    # shows in "aligned" once the object is turned.
    return cv2.SIFT_create(nfeatures=10000, enable_precise_upscale=True), cv2.NORM_L2


def features(detector, src, detect_size, cut_out):
    """Keypoint positions, descriptors and the 3x3 map from the input's pixels to those of
    the copy that was searched. A `cut_out` is searched only where it covers anything."""
    height, width = src.shape[:2]
    shrink = min(1.0, detect_size / max(width, height))
    small = resized(src, shrink)
    sx, sy = small.shape[1] / width, small.shape[0] / height
    to_small = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
    nothing = np.empty((0, 2)), None, to_small
    if min(small.shape[:2]) < 32:  # no room for a feature, and ORB fails below this
        return nothing
    grey = cv2.cvtColor(bgr8(small), cv2.COLOR_BGR2GRAY)
    mask = None
    if cut_out and not (small[..., 3] > 0.01).all():
        mask = cv2.dilate((small[..., 3] > 0.01).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    points, descriptors = detector.detectAndCompute(grey, mask)
    if descriptors is None or not points:
        return nothing
    return np.float64([p.pt for p in points]), descriptors, to_small


def matched(norm, wanted, searched, ratio):
    """Pairs of positions (object, image) that pass the ratio test, each place used once."""
    (points_a, a, _), (points_b, b, _) = wanted, searched
    if a is None or b is None or len(b) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    good = [first for first, second in cv2.BFMatcher(norm).knnMatch(a, b, k=2)
            if first.distance < ratio * second.distance]
    # One spot with two orientations, or many features matching one, would pass for
    # several matches that agree.
    used_a, used_b, pairs = set(), set(), []
    for match in sorted(good, key=lambda m: (m.distance, m.queryIdx, m.trainIdx)):
        here = tuple(np.rint(points_a[match.queryIdx] / 2).astype(int))
        there = tuple(np.rint(points_b[match.trainIdx] / 2).astype(int))
        if here not in used_a and there not in used_b:
            used_a.add(here)
            used_b.add(there)
            pairs.append((match.queryIdx, match.trainIdx))
    return (points_a[[i for i, _ in pairs]].reshape(-1, 2),
            points_b[[j for _, j in pairs]].reshape(-1, 2))


def corners(width, height):
    """The outer corners of a picture in pixel-centre coordinates, clockwise from the top
    left."""
    right, bottom = width - 0.5, height - 0.5
    return np.float64([[-0.5, -0.5], [right, -0.5], [right, bottom], [-0.5, bottom]])


def projected(homography, points):
    """The points mapped, or None when one of them falls behind the camera."""
    mapped = np.c_[points, np.ones(len(points))] @ homography.T
    if not np.isfinite(mapped).all() or (mapped[:, 2] <= 1e-9).any():
        return None
    return mapped[:, :2] / mapped[:, 2:]


def plausible(quad, object_size, image_size):
    """Whether the outline could be the whole object, flat, seen by a camera: not
    mirrored, convex, no corner near flat or folded, sides in proportion, and on the
    image."""
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    if lengths.min() < 8.0:
        return False
    before = np.roll(edges, 1, axis=0)
    turn = before[:, 0] * edges[:, 1] - before[:, 1] * edges[:, 0]
    if (turn <= 0).any():  # clockwise on screen at every corner, as the object's are
        return False
    angles = np.degrees(np.arcsin(np.clip(turn / (lengths * np.roll(lengths, 1)), 0, 1)))
    if angles.min() < 20.0:
        return False
    top, right, bottom, left = lengths
    if max(top / bottom, bottom / top, left / right, right / left) > 3.0:
        return False
    stretch = ((top + bottom) / (left + right)) / (object_size[0] / object_size[1])
    if not 0.25 <= stretch <= 4.0:
        return False
    width, height = image_size
    frame = np.float32(corners(width, height))
    area = cv2.contourArea(np.float32(quad))
    shared = cv2.intersectConvexConvex(np.float32(quad), frame)[0]
    return area >= 256.0 and shared >= 0.3 * area


def content(thing):
    """(left, top, right, bottom) of what covers anything: a cut-out on a large canvas is
    that object, not the canvas."""
    over = thing[..., 3] > 0.01
    columns, rows = np.flatnonzero(over.any(axis=0)), np.flatnonzero(over.any(axis=1))
    if not columns.size:
        return 0, 0, thing.shape[1], thing.shape[0]
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def locate(request, image, thing, outline):
    """(homography from `thing`'s pixels to the image's, or None; matches that agree; why
    not). `outline` is (x, y, w, h) of the object within `thing`."""
    detect_size = max(64, request.integer("detect_size", 1600))
    needed = max(4, request.integer("min_matches", 10))
    ratio = min(max(request.number("ratio", 0.75), 0.1), 0.99)
    detector, norm = finder(request.text("method", "SIFT"))

    wanted = features(detector, thing, detect_size, True)
    request.check_cancelled()
    searched = features(detector, image, detect_size, False)
    request.check_cancelled()
    here, there = matched(norm, wanted, searched, ratio)
    request.check_cancelled()
    if len(here) < needed:
        return None, 0, f"{len(here)} of {needed} matches"

    cv2.setRNGSeed(0)
    fitted, agree = cv2.findHomography(here, there, cv2.RANSAC, REPROJECTION,
                                       maxIters=10000, confidence=0.999)
    if fitted is None:
        return None, 0, "the matches do not agree"
    agree = agree.ravel().astype(bool)
    count = int(agree.sum())
    if count < needed:
        return None, count, f"{count} of {needed} matches agree"

    # From the searched copies back to the inputs' own pixels.
    homography = np.linalg.inv(searched[2]) @ fitted @ wanted[2]
    x, y, *object_size = outline
    image_size = image.shape[1], image.shape[0]
    quad = projected(homography, corners(*object_size) + (x, y))
    # Matches bunched in one spot say nothing about where the rest of the object is.
    spread = cv2.contourArea(cv2.convexHull(np.float32(here[agree] / np.diag(wanted[2])[:2])))
    if (quad is None or spread < 0.02 * object_size[0] * object_size[1]
            or not plausible(quad, object_size, image_size)):
        return None, count, "the shape does not fit"
    return homography, count, ""


def warped(source, homography, size, border):
    """`source` seen through the homography (its pixels to the result's), smoothed first
    when it comes out much smaller."""
    quad = projected(homography, corners(source.shape[1], source.shape[0]))
    if quad is not None:
        area = cv2.contourArea(np.float32(quad))
        shrink = math.sqrt(area / (source.shape[1] * source.shape[0]))
        if shrink < 0.7:
            small = resized(source, shrink)
            sx, sy = small.shape[1] / source.shape[1], small.shape[0] / source.shape[0]
            grow = np.array([[1 / sx, 0, (1 / sx - 1) / 2], [0, 1 / sy, (1 / sy - 1) / 2],
                             [0, 0, 1.0]])
            source, homography = small, homography @ grow
    out = cv2.warpPerspective(np.ascontiguousarray(source), homography, size,
                              flags=cv2.INTER_LINEAR, borderMode=border)
    return out.reshape(size[1], size[0], 4)


@node("find-object")
def find_object(request):
    image = request.inputs["image"]
    thing = sanitize(request.inputs["object"])
    height, width = image.shape[:2]
    object_height, object_width = thing.shape[:2]
    show_last(request, image)

    left, top, right, bottom = content(thing)
    x0, y0 = max(0, left - AROUND), max(0, top - AROUND)
    part = thing[y0 : bottom + AROUND, x0 : right + AROUND]
    outline = (left - x0, top - y0, right - left, bottom - top)
    homography, matches, why = locate(request, image, part, outline)
    scale = request.scale if request.scale > 0 else 1.0
    values = dict.fromkeys(("x", "y", "width", "height", "angle"))
    coverage = np.zeros((height, width), np.uint8)
    aligned = np.zeros_like(image, dtype=np.float32)
    flattened = np.zeros_like(thing, dtype=np.float32)
    shapes = []

    if homography is None:
        status = f"not found: {why}"
    else:
        quad = projected(homography, corners(*outline[2:]) + outline[:2])
        shapes = [quad]
        cv2.fillConvexPoly(coverage, np.int32(np.rint(quad * 16)), 255, cv2.LINE_AA, 4)
        # The quad's coverage also cuts off what a steep homography mirrors back in.
        aligned = warped(part, homography, (width, height), cv2.BORDER_REPLICATE)
        aligned = aligned * (coverage.astype(np.float32) / 255.0)[..., None]
        back = warped(image, np.linalg.inv(homography), (part.shape[1], part.shape[0]),
                      cv2.BORDER_CONSTANT)
        flattened[top:bottom, left:right] = back[top - y0 : bottom - y0, left - x0 : right - x0]

        low = np.clip(quad.min(axis=0) + 0.5, 0, (width, height))
        high = np.clip(quad.max(axis=0) + 0.5, 0, (width, height))
        box = full_size((float(v) for v in (*low, *(high - low))), scale)
        values.update(zip(("x", "y", "width", "height"), box))
        # The direction of the object's top edge; counter-clockwise is positive, as in
        # m00d's Transform.
        along = (quad[1] - quad[0]) + (quad[2] - quad[3])
        values["angle"] = round(math.degrees(math.atan2(-along[1], along[0])), 2) + 0.0
        status = (f"found: {matches} matches, {values['angle']:.1f} degrees, "
                  f"{box[0]},{box[1]} {box[2]}x{box[3]}")

    request.values = {**values, "matches": matches, "found": int(homography is not None)}
    publish(request, image, status)

    def draw(canvas, quad, thickness):
        points = np.int32(np.rint(quad))
        cv2.polylines(canvas, [points], True, 255, thickness, cv2.LINE_AA)
        x, y = points[0]  # the object's top left corner, which shows which way up it is
        return min(max(int(x), 0), width - 1), min(max(int(y), 0), height - 1)

    coverage = soften(request, coverage.astype(np.float32) / 255.0)
    boxes = outlined(image, shapes, {1}, draw)
    return mask_image(coverage), boxes, aligned.astype(np.float32), flattened.astype(np.float32)

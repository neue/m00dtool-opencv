"""The main subject of a picture, found by U²-Net in its small form (u2netp), a salient
object network."""

import cv2
import numpy as np

import models

from . import node
from .common import bgr8, bounds, cutout, expanded, mask_image, soften

SIZE = 320  # the side of the square the network was trained on
# ImageNet's statistics, RGB.
MEAN = np.float32((0.485, 0.456, 0.406))
STD = np.float32((0.229, 0.224, 0.225))
_net = None


def saliency(request, src):
    """The network's answer, SIZE square, 0..1: how much each part belongs to the subject.
    All zero when no part of it is sure to."""
    global _net
    if _net is None:
        _net = cv2.dnn.readNet(models.path("u2netp"))

    # As rembg prepares it: squeezed to the square, RGB over its brightest value, then
    # ImageNet's mean and spread.
    rgb = cv2.resize(bgr8(src), (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1]
    rgb = rgb.astype(np.float32) / max(1.0, float(rgb.max()))
    _net.setInput(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
    request.check_cancelled()
    # The first output is the fused map. A plain forward() gives one of the side maps.
    found = _net.forward(_net.getUnconnectedOutLayersNames()[0])[0, 0]
    # rembg stretches every answer to 0..1, which makes a subject out of the faint noise
    # on a picture that has none.
    return np.clip(found, 0.0, 1.0) if found.max() > 0.5 else np.zeros_like(found)


@node("subject-mask")
def subject_mask(request):
    src = request.inputs["image"]
    height, width = src.shape[:2]
    coverage = cv2.resize(saliency(request, src), (width, height),
                          interpolation=cv2.INTER_LINEAR).reshape(height, width)
    threshold = request.number("threshold")
    if threshold > 0.0:
        coverage = (coverage >= threshold).astype(np.float32)
    request.check_cancelled()
    coverage = expanded(coverage, request.number("expand"))
    # The numbers are the subject's, whether or not the mask is inverted or feathered.
    request.values = bounds(coverage, request.scale if request.scale > 0 else 1.0)
    coverage = soften(request, coverage)
    return mask_image(coverage), cutout(src, coverage)

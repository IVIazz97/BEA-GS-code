"""Segmentation metrics for one (view, object) pair, and their averages over a scene."""
import math

import cv2
import numpy as np

METRICS = ("acc", "iou", "biou")


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def mask_boundary(mask, ratio=0.02):
    """Inner boundary band of a binary mask (Cheng et al., Boundary IoU, CVPR 2021)."""
    h, w = mask.shape
    distance = max(1, int(round(ratio * math.hypot(h, w))))
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=distance)[1:-1, 1:-1]
    return mask & (eroded == 0)


def score_pair(pred, gt):
    """Pixel accuracy, IoU and Boundary IoU of two boolean masks, with their pixel counts."""
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.dtype != bool or gt.dtype != bool or pred.shape != gt.shape:
        raise ValueError("pred and gt must be boolean masks of the same shape")
    return {
        "acc": float((pred == gt).mean()),
        "iou": _iou(pred, gt),
        "biou": _iou(mask_boundary(pred), mask_boundary(gt)),
        "gt_pixels": int(gt.sum()),
        "pred_pixels": int(pred.sum()),
    }


def average(rows):
    """Mean over the (view, object) rows of one scene and one metric family, as in the paper.

    Every row needs the keys of `score_pair` and `has_extracted_gt`, which tells whether its view has an
    occlusion-free ground truth. Only views with extracted GT are used. For an object absent from the GT,
    IoU and BIoU are 1 if nothing is predicted, else 0; Acc is the usual pixel accuracy.
    """
    rows = [r for r in rows if r["has_extracted_gt"]]
    if not rows:
        raise ValueError("no view with extracted ground truth to average over")
    return {**{m: float(np.mean([r[m] for r in rows])) for m in METRICS}, "pairs": len(rows)}

"""Match ground-truth object ids to the label ids of the input masks.

In some datasets both mask sets show the same objects in a different order. The match uses input masks only,
never a prediction of the model, and only names the objects: no training stage reads it.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_ids(gt_masks, label_maps, num_labels, min_iou=0.5):
    """Return {gt id: label id} from views that have both a GT mask (C, H, W) and an input label map (H, W).

    The input is the single-label map and not the raw channels: if two input channels are duplicates, only the
    one that owns pixels after labelling can be matched.
    """
    objects = gt_masks[0].shape[0] - 1
    inter, union = np.zeros((objects, num_labels - 1)), np.zeros((objects, num_labels - 1))
    for gt, labels in zip(gt_masks, label_maps):
        gt, labels = np.asarray(gt).astype(bool), np.asarray(labels)
        for k in range(1, num_labels):
            m = labels == k
            for g in range(1, objects + 1):
                both = np.logical_and(gt[g], m).sum()
                inter[g - 1, k - 1] += both
                union[g - 1, k - 1] += gt[g].sum() + m.sum() - both
    iou = inter / np.maximum(union, 1)
    rows, cols = linear_sum_assignment(-iou)
    if len(rows) != objects:
        raise ValueError(f"{objects} GT objects but only {num_labels - 1} labels")
    bad = [(int(g) + 1, int(k) + 1, round(float(iou[g, k]), 3)) for g, k in zip(rows, cols) if iou[g, k] <= min_iou]
    if bad:
        raise ValueError(f"unreliable id match (gt, label, IoU): {bad}")
    return {int(g) + 1: int(k) + 1 for g, k in zip(rows, cols)}

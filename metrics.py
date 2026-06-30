"""Segmentation metrics on binary masks (numpy arrays of 0/1).

DSC and IoU measure region overlap; HD95 measures boundary error (pixels at
the working resolution). HD95 is undefined when exactly one mask is empty,
returned as NaN so it can be excluded from the aggregate.
"""
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree


def dice_coef(pred, gt, eps=1e-7):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    return float((2 * inter + eps) / (pred.sum() + gt.sum() + eps))


def iou_score(pred, gt, eps=1e-7):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float((inter + eps) / (union + eps))


def _surface_points(mask):
    mask = mask.astype(bool)
    struct = generate_binary_structure(mask.ndim, 1)
    border = mask & ~binary_erosion(mask, struct)
    return np.argwhere(border)


def hd95(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")  # undefined: exactly one mask is empty

    sp = _surface_points(pred)
    sg = _surface_points(gt)
    d_pred_to_gt = cKDTree(sg).query(sp)[0]
    d_gt_to_pred = cKDTree(sp).query(sg)[0]
    return float(np.percentile(np.concatenate([d_pred_to_gt, d_gt_to_pred]), 95))


def all_metrics(pred, gt):
    return {
        "dice": dice_coef(pred, gt),
        "iou": iou_score(pred, gt),
        "hd95": hd95(pred, gt),
    }

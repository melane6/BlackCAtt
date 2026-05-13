# src/metrics.py
import logging

import numpy as np
from typing import Tuple

from PIL import Image
import torch
import lpips

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = lpips.LPIPS(net='alex').to(device)

def bbox_to_mask(bbox: Tuple[int,int,int,int]|str, h: int, w: int):
    if isinstance(bbox, str):
        if ',' in bbox:
            bbox = bbox.replace("  ", "").replace("],", "")
            x1, y1, x2, y2 = map(float, bbox.strip('[]').split(','))
        else:
            x1, y1, x2, y2 = map(float, bbox.strip("[]").strip().split())
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    else:
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    x1 = int(np.clip(x1, 0, w-1))
    x2 = int(np.clip(x2, 0, w-1))
    y1 = int(np.clip(y1, 0, h-1))
    y2 = int(np.clip(y2, 0, h-1))
    mask = np.zeros((h, w), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask

def overlap_metrics_from_masks(exp_mask, bbox_mask):
    exp_bin = (exp_mask > 0).astype(np.uint8)
    bb = (bbox_mask > 0).astype(np.uint8)
    inside = exp_bin & bb
    outside = exp_bin & (1 - bb)
    inside_area = int(inside.sum())
    outside_area = int(outside.sum())
    exp_area = int(exp_bin.sum())
    bbox_area = int(bb.sum())
    inter_area = inside_area
    union_area = exp_area + bbox_area - inter_area
    iou = float(inter_area) / union_area if union_area > 0 else 0.0
    frac_exp_inside = float(inside_area) / exp_area if exp_area > 0 else 0.0
    frac_bbox_covered_by_exp = float(inside_area) / bbox_area if bbox_area > 0 else 0.0
    return {
        "exp_area": exp_area,
        "bbox_area": bbox_area,
        "inside_area": inside_area,
        "outside_area": outside_area,
        "iou": iou,
        "frac_exp_inside": frac_exp_inside,
        "frac_bbox_covered_by_exp": frac_bbox_covered_by_exp
    }


def l1_norm(img1, img2):
    return float(np.sum(np.abs(img1 - img2)))

def l2_norm(img1, img2):
    return float(np.sqrt(np.sum((img1 - img2) ** 2)))

def linf_norm(img1, img2):
    return float(np.max(np.abs(img1 - img2)))

def to_tensor(img):
    if isinstance(img, Image.Image):
        arr = np.array(img)
    else:
        arr = img
    arr = arr.astype(np.float32)
    # normalize to [0,1] if values look like 0-255
    if arr.max() > 1.1:
        arr = arr / 255.0
    # convert to tensor CxHxW and scale to [-1,1]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(torch.float32)
    t = (t * 2.0) - 1.0
    return t

def compute_lpips(img_a, img_b):
    """
    Compute LPIPS perceptual distance between two images.
    Accepts PIL.Image or numpy arrays (H,W,C) uint8/float.
    Returns float distance or None if lpips/torch not available.
    """
    try:
        t1 = to_tensor(img_a).to(device)
        t2 = to_tensor(img_b).to(device)
        with torch.no_grad():
            d = loss_fn(t1, t2).item()
        return float(d)
    except Exception as e:
        logging.exception(f"Failed to compute LPIPS: {e}")
        return None
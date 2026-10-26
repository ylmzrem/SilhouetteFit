"""
SilhouetteFit - Automatic Garment Background Removal
Turns a product photo on a reasonably plain background into a transparent cut-out:
a border colour model seeds OpenCV GrabCut, which refines the garment boundary.
"""

from typing import Tuple
import numpy as np
import cv2

WORK_SIZE = 512  # GrabCut runs on a downscaled copy; the mask is upsampled afterwards.


def has_transparency(img_rgba: np.ndarray) -> bool:
    """True when at least 1% of the pixels are already (partly) transparent."""
    return float(np.mean(img_rgba[:, :, 3] < 250)) > 0.01


def _seed_mask(rgb: np.ndarray) -> np.ndarray:
    """GrabCut seeds: pixels far from the border colour are probably garment."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    edge = 4
    border = np.concatenate([lab[:edge].reshape(-1, 3), lab[-edge:].reshape(-1, 3),
                             lab[:, :edge].reshape(-1, 3), lab[:, -edge:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    border_distance = np.linalg.norm(border - background, axis=1)
    threshold = max(18.0, float(np.percentile(border_distance, 98)) * 1.5)

    mask = np.full(distance.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    mask[distance > threshold] = cv2.GC_PR_FGD
    mask[distance < threshold * 0.4] = cv2.GC_BGD
    mask[:2], mask[-2:], mask[:, :2], mask[:, -2:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    return mask


def _clean(foreground: np.ndarray) -> np.ndarray:
    """Smooth the mask, keep the garment's main component(s) and fill pinholes."""
    mask = foreground.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(areas >= areas.max() * 0.15)
        mask = np.isin(labels, keep).astype(np.uint8) * 255

    # Fill small enclosed holes (prints, shadows) but keep large openings such as necklines.
    holes = cv2.bitwise_not(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    limit = mask.size * 0.004
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + w == mask.shape[1] or y + h == mask.shape[0]
        if not touches_edge and area < limit:
            mask[labels == i] = 255
    return mask


def remove_background(img_rgba: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Returns (rgba, removed). Images that already carry transparency are only trimmed;
    opaque photos get a GrabCut alpha matte with a lightly feathered edge.
    """
    if has_transparency(img_rgba):
        return trim_to_content(img_rgba), False
    result = img_rgba.copy()
    result[:, :, 3] = estimate_alpha(img_rgba)
    return trim_to_content(result), True


def estimate_alpha(img_rgba: np.ndarray) -> np.ndarray:
    """Alpha matte (uint8, same size as the image) separating the garment from a plain background."""
    h, w = img_rgba.shape[:2]
    scale = min(1.0, WORK_SIZE / max(h, w))
    small = cv2.resize(img_rgba[:, :, :3], (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    mask = _seed_mask(small)

    if np.mean(np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))) < 0.02:
        # Low contrast with the background: fall back to a centred rectangle.
        mask[:] = cv2.GC_BGD
        sh, sw = mask.shape
        mask[int(sh * 0.05):int(sh * 0.95), int(sw * 0.05):int(sw * 0.95)] = cv2.GC_PR_FGD

    bgd_model, fgd_model = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(np.ascontiguousarray(small), mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass  # Degenerate seeds (e.g. a single colour); keep the colour-distance estimate.
    foreground = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    if foreground.mean() < 0.01:
        raise ValueError("Could not separate the garment from the background. "
                         "Try a transparent PNG or a photo on a plain, contrasting background.")

    alpha = cv2.resize(_clean(foreground), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(alpha, (3, 3), 0)


def trim_to_content(img_rgba: np.ndarray, padding: int = 8) -> np.ndarray:
    """Crop away fully transparent margins so control points follow the garment, not the canvas."""
    visible = img_rgba[:, :, 3] > 20
    ys, xs = np.flatnonzero(visible.any(axis=1)), np.flatnonzero(visible.any(axis=0))
    if ys.size == 0:
        return img_rgba
    h, w = visible.shape
    return img_rgba[max(0, ys[0] - padding):min(h, ys[-1] + padding + 1),
                    max(0, xs[0] - padding):min(w, xs[-1] + padding + 1)].copy()

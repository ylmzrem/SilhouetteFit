"""Deskew front-view dress cutouts before extracting horizontal landmarks."""

import math

import cv2
import numpy as np

from app.vision.background import trim_to_content


def _dress_correction(alpha: np.ndarray) -> float:
    height, width = alpha.shape
    scale = min(1.0, 240 / max(height, width))
    small = cv2.resize(alpha, (max(1, round(width * scale)), max(1, round(height * scale))),
                       interpolation=cv2.INTER_AREA)
    mask = (small > 96).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return 0.0
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[largest, cv2.CC_STAT_AREA]
    if area < 50 or area < mask.sum() * 0.88:
        return 0.0
    y, x = np.nonzero(labels == largest)
    xy = np.column_stack((x, y))
    center = xy.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(xy, rowvar=False))
    vx, vy = axes[:, -1]
    if vy < 0:
        vx, vy = -vx, -vy
    guess = -math.degrees(math.atan2(vx, vy))
    if abs(guess) > 55 or values[1] < 1.6 * values[0]:
        return 0.0

    # A good front view is much more symmetric upright than at the input angle.
    # Let symmetry refine PCA's axis so an uneven hem doesn't rotate the waist.
    side = 2 * math.ceil(math.hypot(*small.shape)) + 1
    middle = side // 2
    foreground = (labels == largest).astype(np.uint8)

    def symmetry(angle: float) -> float:
        transform = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
        transform[:, 2] += middle - center
        rotated = cv2.warpAffine(foreground, transform, (side, side), flags=cv2.INTER_NEAREST)
        return float(np.count_nonzero(rotated & rotated[:, ::-1]) / max(rotated.sum(), 1))

    low, high = max(-45.0, guess - 10), min(45.0, guess + 10)
    angle = max(np.linspace(low, high, 11), key=symmetry)
    angle = max(np.linspace(max(-45.0, angle - 2), min(45.0, angle + 2), 9), key=symmetry)
    score = symmetry(angle)
    if abs(angle) < 2 or score < 0.87 or score - symmetry(0.0) < 0.045:
        return 0.0
    return float(angle)


def align_dress(image: np.ndarray) -> np.ndarray:
    angle = _dress_correction(image[:, :, 3])
    if not angle:
        return image

    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) @ matrix[:, :2].T + matrix[:, 2]
    low, high = np.floor(corners.min(axis=0)), np.ceil(corners.max(axis=0))
    matrix[:, 2] -= low
    # Rotate premultiplied color to keep the old background out of the new edge.
    premultiplied = image.astype(np.float32) / 255
    premultiplied[:, :, :3] *= premultiplied[:, :, 3:]
    rotated = cv2.warpAffine(premultiplied, matrix, tuple((high - low).astype(int)))
    alpha = rotated[:, :, 3:]
    np.divide(rotated[:, :, :3], alpha, out=rotated[:, :, :3], where=alpha > 0)
    return trim_to_content(np.rint(rotated.clip(0, 1) * 255).astype(np.uint8))

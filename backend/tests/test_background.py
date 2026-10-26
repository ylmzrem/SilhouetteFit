"""
SilhouetteFit - Automatic Background Removal Tests
"""

import numpy as np
import cv2
import pytest
from app.vision.background import estimate_alpha, remove_background, has_transparency, trim_to_content


def _garment_photo(background):
    img = np.zeros((400, 340, 4), dtype=np.uint8)
    img[:, :, :3] = background
    img[:, :, 3] = 255
    pts = np.array([[110, 40], [230, 40], [310, 110], [270, 160], [245, 140],
                    [240, 370], [100, 370], [95, 140], [70, 160], [30, 110]], np.int32)
    truth = np.zeros((400, 340), dtype=np.uint8)
    cv2.fillPoly(truth, [pts], 255)
    img[truth > 0, :3] = (180, 40, 60)
    return img, truth > 0


@pytest.mark.parametrize("background", [(245, 245, 245), (40, 40, 48), (200, 220, 235)])
def test_remove_background_recovers_garment(background):
    img, truth = _garment_photo(background)
    predicted = estimate_alpha(img) > 127
    iou = np.logical_and(predicted, truth).sum() / np.logical_or(predicted, truth).sum()
    assert iou > 0.95

    result, removed = remove_background(img)
    assert removed is True
    assert result.shape[0] < img.shape[0] and result.shape[1] < img.shape[1]  # trimmed to the garment


def test_transparent_images_are_only_trimmed():
    img = np.zeros((200, 200, 4), dtype=np.uint8)
    img[50:150, 60:140] = [10, 200, 10, 255]
    assert has_transparency(img)
    result, removed = remove_background(img)
    assert removed is False
    assert result.shape[:2] == (116, 96)
    assert trim_to_content(np.zeros((10, 10, 4), dtype=np.uint8)).shape == (10, 10, 4)

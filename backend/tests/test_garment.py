"""
SilhouetteFit - Garment Catalog and Landmark Extraction Tests
"""

import numpy as np
import pytest
from app.services.garment_service import GarmentService
from app.vision.control_points import (
    KEYS_BY_FAMILY,
    V_NECK_KEYS,
    estimate_control_points_from_image,
    map_garment_to_silhouette_targets,
)
from app.vision.fit import analyze_fit, body_dimensions, garment_family
from app.services.silhouette_service import SilhouetteService
from app.models.schemas import BodyMeasurements


def test_garment_catalog_loading():
    garments = GarmentService.list_garments()
    assert len(garments) >= 3, "Catalog must contain at least 3 sample garments"
    assert {"tshirt", "pants", "skirt", "dress"} <= {g["category"] for g in garments}

    # Control landmarks validation
    for g in garments:
        expected = KEYS_BY_FAMILY[garment_family(g["category"])]
        missing = set(expected) - set(g["control_points"]) - {"sleeve_left_end", "sleeve_right_end"}
        assert not missing, f"{g['id']} is missing control points {missing}"
        assert g["image_data"].startswith("data:image/png;base64,")
        assert len(g["size_chart"]) >= 4, "Catalog garments ship with a size chart"


def test_estimate_control_points():
    # Create a synthetic sample garment patch with transparent background
    test_img = np.zeros((400, 300, 4), dtype=np.uint8)
    test_img[50:350, 40:260] = [100, 150, 200, 255]

    cp = estimate_control_points_from_image(test_img, category="tshirt")
    assert "collar_center" in cp
    assert "shoulder_left" in cp
    assert "hem_left" in cp
    assert cp["shoulder_left"][0] < cp["shoulder_right"][0]


def _targets_for(garment_id, size=None, m=None):
    m = m or BodyMeasurements()
    landmarks = SilhouetteService.calculate_landmarks(m)
    body = body_dimensions(m, landmarks)
    _, src_points, category, chart = GarmentService.get_garment(garment_id)
    fit = analyze_fit(chart, category, body, "regular", size)
    return landmarks, map_garment_to_silhouette_targets(
        garment_src_points=src_points,
        silhouette_landmarks=landmarks,
        garment_category=category,
        garment_dims=fit["garment_dims"],
        body=body,
    )


def test_mapping_to_silhouette():
    _, (src_arr, dst_arr, targets) = _targets_for("tshirt_white")
    assert src_arr.shape == dst_arr.shape
    assert src_arr.shape[0] >= 10
    assert targets["shoulder_left"][0] < targets["shoulder_right"][0]


def test_catalog_dress_preserves_the_v_neck_geometry():
    _, source, _, _ = GarmentService.get_garment("dress_teal")
    _, (_, _, target) = _targets_for("dress_teal")
    src = np.asarray([source[key] for key in V_NECK_KEYS])
    dst = np.asarray([target[key] for key in V_NECK_KEYS])
    scale = np.ptp(dst[:, 0]) / np.ptp(src[:, 0])
    np.testing.assert_allclose(dst - dst[2], (src - src[2]) * scale)
    assert dst[2, 1] < target["chest_center"][1]


def test_straight_neckline_does_not_get_v_anchors():
    dress = np.zeros((420, 260, 4), dtype=np.uint8)
    dress[15:405, 50:210] = (30, 130, 150, 255)
    points = estimate_control_points_from_image(dress, category="dress")
    assert "collar_left_mid" not in points
    assert "collar_right_mid" not in points


def test_larger_size_drapes_wider_and_longer():
    _, (_, _, small) = _targets_for("tshirt_white", "S")
    _, (_, _, large) = _targets_for("tshirt_white", "XXL")
    width = lambda t, key: t[f"{key}_right"][0] - t[f"{key}_left"][0]  # noqa: E731
    assert width(large, "armpit") > width(small, "armpit")
    assert width(large, "waist") > width(small, "waist")
    assert large["hem_center"][1] > small["hem_center"][1]


@pytest.mark.parametrize("garment_id", ["pants_chino", "skirt_burgundy", "dress_teal"])
def test_lower_and_full_body_targets_stay_on_the_body(garment_id):
    landmarks, (_, dst_arr, targets) = _targets_for(garment_id)
    cx = landmarks["head_top"][0]
    assert targets["waist_left"][0] < cx < targets["waist_right"][0]
    assert dst_arr[:, 1].max() <= landmarks["foot_right"][1]
    if "crotch" in targets:
        # Inseams never cross the centreline, so the legs stay separate
        assert targets["knee_left_inner"][0] < cx < targets["knee_right_inner"][0]
        assert targets["hem_left_outer"][1] > landmarks["knee_left"][1]


def test_estimate_lower_body_control_points():
    pants = np.zeros((500, 300, 4), dtype=np.uint8)
    pants[20:180, 50:250] = [90, 90, 140, 255]       # seat
    pants[180:480, 55:145] = [90, 90, 140, 255]      # left leg
    pants[180:480, 155:245] = [90, 90, 140, 255]     # right leg
    cp = estimate_control_points_from_image(pants, category="pants")
    assert abs(cp["crotch"][1] - 180) <= 2
    assert cp["knee_left_outer"][0] < cp["knee_left_inner"][0] < cp["knee_right_inner"][0] < cp["knee_right_outer"][0]

    skirt = np.zeros((400, 300, 4), dtype=np.uint8)
    for row in range(20, 390):
        half = 60 + (row - 20) * 0.25
        skirt[row, int(150 - half):int(150 + half)] = [150, 30, 60, 255]
    cp = estimate_control_points_from_image(skirt, category="skirt")
    assert cp["hem_right"][0] - cp["hem_left"][0] > cp["waist_right"][0] - cp["waist_left"][0]

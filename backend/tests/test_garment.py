"""
SilhouetteFit - Garment Catalog and Landmark Extraction Tests
"""

import numpy as np
from app.services.garment_service import GarmentService
from app.vision.control_points import estimate_control_points_from_image, map_garment_to_silhouette_targets
from app.services.silhouette_service import SilhouetteService
from app.models.schemas import BodyMeasurements


def test_garment_catalog_loading():
    garments = GarmentService.list_garments()
    assert len(garments) >= 3, "Catalog must contain at least 3 sample garments"

    # Control landmarks validation
    for g in garments:
        assert "control_points" in g
        assert len(g["control_points"]) >= 10
        assert "collar_center" in g["control_points"]
        assert "shoulder_left" in g["control_points"]
        assert "hem_center" in g["control_points"]
        assert g["image_data"].startswith("data:image/png;base64,")


def test_estimate_control_points():
    # Create a synthetic sample garment patch with transparent background
    test_img = np.zeros((400, 300, 4), dtype=np.uint8)
    test_img[50:350, 40:260] = [100, 150, 200, 255]

    cp = estimate_control_points_from_image(test_img, category="tshirt")
    assert "collar_center" in cp
    assert "shoulder_left" in cp
    assert "hem_left" in cp
    assert cp["shoulder_left"][0] < cp["shoulder_right"][0]


def test_mapping_to_silhouette():
    m = BodyMeasurements()
    landmarks = SilhouetteService.calculate_landmarks(m)
    garment_rgba, src_points, category = GarmentService.get_garment_rgba("tshirt_white")

    src_arr, dst_arr = map_garment_to_silhouette_targets(
        garment_src_points=src_points,
        silhouette_landmarks=landmarks,
        garment_category=category,
        fit_style="regular"
    )

    assert src_arr.shape == dst_arr.shape
    assert src_arr.shape[0] >= 10

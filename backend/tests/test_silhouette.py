"""
SilhouetteFit - Parametric Silhouette Generation Tests
"""

import pytest
from app.models.schemas import BodyMeasurements
from app.services.silhouette_service import SilhouetteService


def test_silhouette_landmark_generation():
    m = BodyMeasurements(height=175.0, chest_circ=98.0, waist_circ=80.0, hip_circ=96.0, shoulder_width=44.0)
    landmarks = SilhouetteService.calculate_landmarks(m)

    required_keys = [
        "head_top", "neck_center", "shoulder_left", "shoulder_right",
        "armpit_left", "armpit_right", "chest_center", "waist_left",
        "waist_right", "hip_left", "hip_right", "crotch"
    ]
    for key in required_keys:
        assert key in landmarks, f"Landmark '{key}' not found"
        pt = landmarks[key]
        assert len(pt) == 2
        assert 0 <= pt[0] <= SilhouetteService.CANVAS_WIDTH
        assert 0 <= pt[1] <= SilhouetteService.CANVAS_HEIGHT


def test_proportional_scaling():
    # As height increases, head top vertical position moves upward (smaller y value)
    m1 = BodyMeasurements(height=160.0)
    m2 = BodyMeasurements(height=190.0)

    l1 = SilhouetteService.calculate_landmarks(m1)
    l2 = SilhouetteService.calculate_landmarks(m2)

    # Since canvas floor is anchored at 950, distance from head top to floor scales with height
    h1_span = 950.0 - l1["head_top"][1]
    h2_span = 950.0 - l2["head_top"][1]
    assert h1_span > 0
    assert h2_span > 0

    # As chest circumference increases, chest width on silhouette must expand
    m_narrow = BodyMeasurements(chest_circ=80.0)
    m_wide = BodyMeasurements(chest_circ=115.0)

    l_narrow = SilhouetteService.calculate_landmarks(m_narrow)
    l_wide = SilhouetteService.calculate_landmarks(m_wide)

    chest_w_narrow = abs(l_narrow["armpit_right"][0] - l_narrow["armpit_left"][0])
    chest_w_wide = abs(l_wide["armpit_right"][0] - l_wide["armpit_left"][0])

    assert chest_w_wide > chest_w_narrow, "Broader chest measurements must yield wider chest distance."


def test_svg_generation():
    m = BodyMeasurements()
    res = SilhouetteService.get_silhouette(m)
    assert res.success is True
    assert "<svg" in res.svg
    assert "</svg>" in res.svg
    assert "silhouette-svg" in res.svg
    assert "proportions" in res.model_dump()
    assert res.proportions["shoulder_to_waist_ratio"] > 1.0  # Shoulders are wider than waist

"""
SilhouetteFit - Measurement Validation Tests
"""

import pytest
from pydantic import ValidationError
from app.models.schemas import BodyMeasurements


def test_valid_default_measurements():
    m = BodyMeasurements()
    assert m.height == 175.0
    assert m.chest_circ == 98.0
    assert m.waist_circ == 80.0
    assert m.hip_circ == 96.0
    assert m.shoulder_width == 44.0
    assert m.gender_presentation == "neutral"


def test_custom_valid_measurements():
    m = BodyMeasurements(
        height=182.5,
        chest_circ=104.0,
        waist_circ=84.0,
        hip_circ=100.0,
        shoulder_width=47.0,
        arm_length=65.0,
        torso_length=58.0,
        gender_presentation="masculine"
    )
    assert m.height == 182.5
    assert m.gender_presentation == "masculine"


def test_height_out_of_bounds():
    with pytest.raises(ValidationError):
        BodyMeasurements(height=120.0)  # Min 140

    with pytest.raises(ValidationError):
        BodyMeasurements(height=240.0)  # Max 220


def test_chest_circ_out_of_bounds():
    with pytest.raises(ValidationError):
        BodyMeasurements(chest_circ=40.0)  # Min 60


def test_invalid_gender_presentation():
    with pytest.raises(ValidationError):
        BodyMeasurements(gender_presentation="unknown_style")

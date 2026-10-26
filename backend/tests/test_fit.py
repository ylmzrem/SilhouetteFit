"""
SilhouetteFit - Size Recommendation and Zone Fit Tests
"""

import pytest
from app.models.schemas import BodyMeasurements
from app.services.garment_service import GarmentService
from app.services.silhouette_service import SilhouetteService
from app.vision.fit import analyze_fit, body_dimensions, evaluate_zone


def _body(**overrides):
    m = BodyMeasurements(**overrides)
    return body_dimensions(m, SilhouetteService.calculate_landmarks(m))


def _chart(garment_id):
    return GarmentService.get_garment(garment_id)[3]


SIZE_ORDER = ["XS", "S", "M", "L", "XL", "XXL"]


def test_recommended_size_grows_with_chest():
    sizes = [
        analyze_fit(_chart("tshirt_white"), "tshirt",
                    _body(chest_circ=chest, waist_circ=chest - 16, hip_circ=chest - 2,
                          shoulder_width=36 + chest / 10), "regular")["recommended_size"]
        for chest in (84, 96, 108, 120)
    ]
    indices = [SIZE_ORDER.index(s) for s in sizes]
    assert indices == sorted(indices) and indices[0] < indices[-1]


def test_fit_style_shifts_recommendation():
    body = _body(chest_circ=100, waist_circ=86, hip_circ=100, shoulder_width=45)
    slim = analyze_fit(_chart("tshirt_white"), "tshirt", body, "slim")["recommended_size"]
    relaxed = analyze_fit(_chart("tshirt_white"), "tshirt", body, "relaxed")["recommended_size"]
    assert SIZE_ORDER.index(relaxed) > SIZE_ORDER.index(slim)


@pytest.mark.parametrize("ease, status", [(-4, "tight"), (2, "snug"), (10, "good"), (20, "loose")])
def test_girth_zone_status(ease, status):
    body = _body(chest_circ=100)
    zone = evaluate_zone("chest", "top", "tshirt", 100 + ease, body, "regular")
    assert zone["status"] == status
    assert zone["ease_cm"] == ease


def test_length_zone_status():
    body = _body(height=170)
    assert evaluate_zone("length", "pants", "pants", body["inseam"] - 6, body, "regular")["status"] == "short"
    assert evaluate_zone("length", "pants", "pants", body["inseam"] + 6, body, "regular")["status"] == "long"


def test_selected_size_is_reported_but_recommendation_kept():
    body = _body()
    fit = analyze_fit(_chart("pants_chino"), "pants", body, "regular", selected_size="38")
    assert fit["selected_size"] == "38"
    assert fit["recommended_size"] != "38"
    assert "38" in fit["summary"] and fit["recommended_size"] in fit["summary"]


def test_garment_without_chart_follows_fit_preference():
    fit = analyze_fit({}, "dress", _body(), "relaxed")
    assert fit["has_size_chart"] is False
    assert fit["selected_size"] == "One Size"
    assert all(z["status"] == "good" for z in fit["zones"])
    assert fit["fit_verdict"] == "Relaxed Fit"

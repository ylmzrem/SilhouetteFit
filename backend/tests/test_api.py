"""
SilhouetteFit - API Endpoints Integration Tests
"""

import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert "SilhouetteFit" in data["app"]


def test_api_root():
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "Active"


def test_api_silhouette():
    payload = {
        "height": 178.0,
        "chest_circ": 100.0,
        "waist_circ": 82.0,
        "hip_circ": 98.0,
        "shoulder_width": 45.0,
        "gender_presentation": "neutral"
    }
    res = client.post("/api/silhouette", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert "<svg" in data["svg"]
    assert "landmarks" in data
    assert "shoulder_left" in data["landmarks"]


def test_api_silhouette_invalid():
    # Height out of valid bounds
    payload = {"height": 110.0}
    res = client.post("/api/silhouette", json=payload)
    assert res.status_code == 422  # Pydantic validation error


def test_api_garments_list():
    res = client.get("/api/garments")
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["count"] >= 3
    assert len(data["items"]) >= 3


def test_api_try_on():
    payload = {
        "measurements": {
            "height": 175.0,
            "chest_circ": 98.0,
            "waist_circ": 80.0,
            "hip_circ": 96.0,
            "shoulder_width": 44.0
        },
        "garment_id": "tshirt_white",
        "fit_style": "regular",
        "warp_smoothness": 0.001
    }
    res = client.post("/api/try-on", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["result_image"].startswith("data:image/png;base64,")
    assert data["silhouette_image"].startswith("data:image/png;base64,")
    assert data["garment_warped"].startswith("data:image/png;base64,")
    assert "fit_analysis" in data
    assert "execution_time_ms" in data
    assert data["execution_time_ms"] > 0

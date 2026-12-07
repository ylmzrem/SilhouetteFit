"""
SilhouetteFit - API Endpoints Integration Tests
"""

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from app.services.garment_service import GarmentService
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


@pytest.mark.parametrize(("route", "payload"), [
    ("/api/silhouette", {"waist_circ": 82, "waist_depth": 42}),
    ("/api/try-on", {"measurements": {"chest_circ": 90, "chest_width": 40, "chest_depth": 28}}),
])
def test_api_rejects_incompatible_section_measurements(route, payload):
    res = client.post(route, json=payload)
    assert res.status_code == 422
    assert res.json()["detail"][0]["type"] == "torso_section"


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
    assert data["fit_map_image"].startswith("data:image/png;base64,")
    assert data["garment_warped"] is None  # only sent when include_garment_layer is set
    assert "fit_analysis" in data
    assert "execution_time_ms" in data
    assert data["execution_time_ms"] > 0


MEASUREMENTS = {"height": 175.0, "chest_circ": 98.0, "waist_circ": 80.0, "hip_circ": 96.0, "shoulder_width": 44.0}


@pytest.mark.parametrize("garment_id", ["sweater_navy", "pants_chino", "skirt_burgundy", "dress_teal"])
def test_api_try_on_every_category(garment_id):
    res = client.post("/api/try-on", json={"measurements": MEASUREMENTS, "garment_id": garment_id})
    assert res.status_code == 200
    fit = res.json()["fit_analysis"]
    assert fit["has_size_chart"] is True
    assert fit["selected_size"] == fit["recommended_size"]
    assert {z["status"] for z in fit["zones"]} <= {"tight", "snug", "good", "loose", "short", "long"}
    assert len(fit["sizes"]) >= 4


def test_api_try_on_size_override_and_garment_layer():
    res = client.post("/api/try-on", json={
        "measurements": MEASUREMENTS, "garment_id": "tshirt_white", "size": "XS", "include_garment_layer": True,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["fit_analysis"]["selected_size"] == "XS"
    assert data["fit_analysis"]["fit_verdict"] == "Too Tight"
    assert data["garment_warped"].startswith("data:image/png;base64,")


def test_api_try_on_rejects_bad_input():
    bad_style = client.post("/api/try-on", json={"measurements": MEASUREMENTS, "fit_style": "baggy"})
    assert bad_style.status_code == 422
    missing = client.post("/api/try-on", json={"measurements": MEASUREMENTS, "garment_id": "custom_gone"})
    assert missing.status_code == 404
    assert "upload" in missing.json()["detail"].lower()


def _photo_bytes(fmt="JPEG"):
    """A green garment shape photographed on a light grey backdrop."""
    import io
    import cv2
    from PIL import Image
    img = np.full((420, 360, 3), 236, dtype=np.uint8)
    pts = np.array([[120, 40], [240, 40], [330, 120], [290, 170], [260, 150],
                    [255, 390], [105, 390], [100, 150], [70, 170], [30, 120]], np.int32)
    cv2.fillPoly(img, [pts], (30, 140, 90))
    buffer = io.BytesIO()
    Image.fromarray(img).save(buffer, format=fmt)
    return buffer.getvalue()


def test_api_upload_removes_background_and_tries_on():
    res = client.post("/api/garments/upload", files={"file": ("tee.jpg", _photo_bytes(), "image/jpeg")},
                      data={"category": "tshirt"})
    assert res.status_code == 200
    data = res.json()
    assert data["background_removed"] is True
    assert data["garment_id"].startswith("custom_")

    try_on = client.post("/api/try-on", json={"measurements": MEASUREMENTS, "garment_id": data["garment_id"]})
    assert try_on.status_code == 200
    assert try_on.json()["fit_analysis"]["has_size_chart"] is False


def test_dress_upload_deskews_both_directions_and_preserves_v_neck():
    rgba, _, _, _ = GarmentService.get_garment("dress_teal")
    dress = Image.fromarray(rgba)
    measurements = dict(height=180, shoulder_width=39, chest_circ=90, waist_circ=82, hip_circ=98,
                        arm_length=64, torso_length=57, gender_presentation="feminine")
    options = {"measurements": measurements, "include_garment_layer": True}
    masks = {}
    for angle in (0, 26, -26):
        rotated = dress.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        photo = Image.new("RGBA", rotated.size, "#f7f7f7")
        photo.alpha_composite(rotated)
        file = io.BytesIO()
        photo.convert("RGB").save(file, format="PNG")
        uploaded = client.post("/api/garments/upload", data={"category": "dress"},
                               files={"file": ("dress.png", file.getvalue(), "image/png")})
        assert uploaded.status_code == 200
        details = uploaded.json()
        points = details["control_points"]
        assert abs(points["collar_left"][1] - points["collar_right"][1]) <= 3
        assert points["collar_center"][1] - points["collar_left"][1] > 45
        assert {"collar_left_mid", "collar_right_mid"} <= points.keys()

        result = client.post("/api/try-on", json={**options, "garment_id": details["garment_id"]})
        assert result.status_code == 200
        layer = result.json()["garment_warped"]
        image = Image.open(io.BytesIO(base64.b64decode(layer.split(",", 1)[1])))
        masks[angle] = np.asarray(image)[:, :, 3] > 128
        edge = masks[angle][:, 360:441]
        assert edge.any(axis=0).all()
        top = edge.argmax(axis=0)
        assert top[40] - top.min() >= 38  # V tip is well below both corners in the actual result.

        if angle == 26:
            inline = client.post("/api/try-on", json={
                **options, "custom_category": "dress",
                "custom_image_base64": base64.b64encode(file.getvalue()).decode("ascii"),
            })
            assert inline.status_code == 200
            inline_data = base64.b64decode(inline.json()["garment_warped"].split(",", 1)[1])
            inline_mask = np.asarray(Image.open(io.BytesIO(inline_data)))[:, :, 3] > 128
            assert np.count_nonzero(inline_mask ^ masks[angle]) < masks[angle].sum() * 0.01

    for angle in (26, -26):
        similarity = (masks[0] & masks[angle]).sum() / (masks[0] | masks[angle]).sum()
        assert similarity >= 0.96


def test_api_upload_validation():
    not_image = client.post("/api/garments/upload", files={"file": ("x.png", b"not an image", "image/png")})
    assert not_image.status_code == 400
    bad_category = client.post("/api/garments/upload", files={"file": ("t.jpg", _photo_bytes(), "image/jpeg")},
                               data={"category": "hat"})
    assert bad_category.status_code == 400

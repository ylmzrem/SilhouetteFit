"""Regressions for connected adult contours and usable joint proportions."""

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from app.models.schemas import BodyMeasurements
from app.services.silhouette_service import SilhouetteService
from app.vision.body_geometry import build_body_paths
from app.vision.compositing import render_silhouette_to_rgba


PROFILES = [
    dict(height=180, chest_circ=102, waist_circ=82, hip_circ=98, shoulder_width=46,
         arm_length=64, torso_length=57, gender_presentation="masculine"),
    dict(height=184, chest_circ=108, waist_circ=78, hip_circ=96, shoulder_width=49,
         arm_length=66, torso_length=58, gender_presentation="masculine"),
    dict(height=176, chest_circ=94, waist_circ=76, hip_circ=92, shoulder_width=43,
         arm_length=62, torso_length=55, gender_presentation="masculine"),
    dict(height=168, chest_circ=90, waist_circ=70, hip_circ=96, shoulder_width=39,
         arm_length=59, torso_length=52, gender_presentation="feminine"),
    dict(height=166, chest_circ=95, waist_circ=68, hip_circ=102, shoulder_width=38.5,
         arm_length=58, torso_length=51, gender_presentation="feminine"),
    dict(height=140, chest_circ=160, waist_circ=150, hip_circ=160, shoulder_width=65,
         arm_length=90, torso_length=80),
    dict(height=220, chest_circ=60, waist_circ=50, hip_circ=60, shoulder_width=30,
         arm_length=40, torso_length=35),
]


@pytest.mark.parametrize("profile", PROFILES)
def test_full_body_is_connected_with_solid_neck_and_legs(profile):
    lm = SilhouetteService.calculate_landmarks(BodyMeasurements(**profile))
    image = render_silhouette_to_rgba(lm)
    opaque = (image[:, :, 3] > 250).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(opaque)
    # Ignore subpixel anti-aliasing islands, but never a detached head or limb.
    assert sum(stats[1:, cv2.CC_STAT_AREA] > 10) == 1
    cx = int(lm["head_top"][0])
    assert np.all(opaque[int(lm["chin"][1]) - 3:int(lm["neck_center"][1]) + 1, cx])
    for joint, minimum_width in (("knee", 26), ("ankle", 15)):
        x, y = map(round, lm[f"{joint}_right"])
        row = opaque[y]
        left = x
        right = x
        while left > cx and row[left - 1]:
            left -= 1
        while right < image.shape[1] - 1 and row[right + 1]:
            right += 1
        assert row[x] and right - left + 1 >= minimum_width


@pytest.mark.parametrize("profile", PROFILES)
def test_contours_stay_in_canvas_and_joints_stay_in_order(profile):
    m = BodyMeasurements(**profile)
    lm = SilhouetteService.calculate_landmarks(m)
    for path in build_body_paths(lm).values():
        samples = path.sample()
        assert np.isfinite(samples).all()
        assert np.all((samples[:, 0] > 0) & (samples[:, 0] < 800))
        assert np.all((samples[:, 1] >= 90) & (samples[:, 1] <= 950))
    names = ("head_top", "chin", "shoulder_right", "chest_center", "waist_center",
             "hip_center", "crotch", "knee_right", "ankle_right", "foot_right")
    assert all(lm[a][1] < lm[b][1] for a, b in zip(names, names[1:]))
    # The A-pose must preserve the entered shoulder-to-wrist length along the arm.
    actual = math.dist(lm["shoulder_right"], lm["elbow_right"])
    actual += math.dist(lm["elbow_right"], lm["wrist_right"])
    assert actual == pytest.approx(m.arm_length * 860 / m.height, abs=0.04)


def test_measurement_changes_affect_the_rendered_waist():
    widths = []
    for waist in (65, 110):
        lm = SilhouetteService.calculate_landmarks(BodyMeasurements(waist_circ=waist))
        image = render_silhouette_to_rgba(lm)
        y = round(lm["waist_center"][1])
        row = image[y, :, 3] > 250
        x = 400
        while row[x]:
            x += 1
        widths.append((x - 400) * 2)
    assert widths[1] > widths[0] * 1.5


def test_svg_is_valid_with_one_complete_toggleable_guide_layer():
    svg = ET.fromstring(SilhouetteService.get_silhouette(BodyMeasurements()).svg)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    guides = svg.find("svg:g[@id='measurement-guides']", ns)
    assert guides is not None
    assert len(guides.findall("svg:g", ns)) == 5
    assert guides.find("svg:g[@class='height-indicator']", ns) is not None


def test_raster_renderer_scales_the_complete_figure_to_requested_canvas():
    lm = SilhouetteService.calculate_landmarks(BodyMeasurements())
    small = render_silhouette_to_rgba(lm, canvas_shape=(500, 400))
    assert small.shape == (500, 400, 4)
    ys, xs = np.where(small[:, :, 3] > 250)
    assert ys.min() == pytest.approx(45, abs=2)
    assert ys.max() == pytest.approx(475, abs=2)
    assert xs.min() > 0 and xs.max() < 400

"""Regressions for connected adult contours and usable joint proportions."""

import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from app.models.schemas import BodyMeasurements
from app.services.silhouette_service import SilhouetteService
from app.vision.body_geometry import build_body_paths, limb_radii, limb_radii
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


@pytest.mark.parametrize(("profile", "shoulder"), [("masculine", 43), ("feminine", 39)])
def test_torso_outline_honors_actually_measured_widths(profile, shoulder):
    m = BodyMeasurements(
        height=180, shoulder_width=shoulder, chest_circ=90, waist_circ=82, hip_circ=98,
        chest_width=31, waist_width=28, hip_width=35, arm_length=64, torso_length=57,
        gender_presentation=profile,
    )
    lm = SilhouetteService.calculate_landmarks(m)
    points = build_body_paths(lm)["body"].sample()
    scale = 860 / m.height
    for section in ("chest", "waist", "hip"):
        left, right = lm[f"{section}_left"], lm[f"{section}_right"]
        assert right[0] - left[0] == pytest.approx(getattr(m, f"{section}_width") * scale, abs=0.02)
        assert np.any(np.all(np.isclose(points, right), axis=1))
        assert np.any(np.all(np.isclose(points, left), axis=1))
    assert lm["shoulder_right"][0] - lm["shoulder_left"][0] == pytest.approx(shoulder * scale, abs=0.02)
    assert lm["deltoid_right"][0] > lm["shoulder_right"][0]


def test_profile_changes_estimated_torso_while_keeping_shoulders_as_measured():
    measures = BodyMeasurements(height=180, shoulder_width=43, chest_circ=90, waist_circ=82, hip_circ=98)
    male = SilhouetteService.calculate_landmarks(measures.model_copy(update={"gender_presentation": "masculine"}))
    female = SilhouetteService.calculate_landmarks(measures.model_copy(update={"gender_presentation": "feminine"}))
    assert male["shoulder_right"][0] == female["shoulder_right"][0]
    assert male["chest_right"][1] < female["chest_right"][1]
    assert male["hip_right"][0] < female["hip_right"][0]


def test_depth_and_circumference_recover_circular_section_width():
    m = BodyMeasurements(height=180, waist_circ=math.pi * 30, waist_depth=30)
    lm = SilhouetteService.calculate_landmarks(m)
    actual = (lm["waist_right"][0] - lm["waist_left"][0]) * m.height / 860
    assert actual == pytest.approx(30, abs=0.005)


def test_arm_clearance_from_wide_chest_preserves_arm_length():
    m = BodyMeasurements(
        height=150, shoulder_width=33, chest_circ=125, chest_width=46, arm_length=48,
        gender_presentation="masculine",
    )
    lm = SilhouetteService.calculate_landmarks(m)
    shoulder, elbow, wrist = (lm[f"{joint}_right"] for joint in ("shoulder", "elbow", "wrist"))
    assert math.dist(shoulder, elbow) + math.dist(elbow, wrist) == pytest.approx(m.arm_length * 860 / m.height, abs=0.04)


@pytest.mark.parametrize("profile", ["masculine", "feminine"])
@pytest.mark.parametrize("measurements", [
    {"chest_circ": 160, "chest_width": 64, "arm_length": 40},
    {"hip_circ": 160, "hip_width": 70, "arm_length": 90},
])
def test_touching_arms_keep_solid_body_and_preserve_visible_gaps(profile, measurements):
    m = BodyMeasurements(height=140, shoulder_width=30, gender_presentation=profile, **measurements)
    lm = SilhouetteService.calculate_landmarks(m)
    paths = build_body_paths(lm)
    assert "contact_arms" in paths
    assert len(paths["body"].subpaths()) >= 3

    opaque = (render_silhouette_to_rgba(lm)[:, :, 3] > 245).astype(np.uint8)
    _, _, solid, _ = cv2.connectedComponentsWithStats(opaque)
    assert sum(solid[1:, cv2.CC_STAT_AREA] > 10) == 1
    _, _, air, _ = cv2.connectedComponentsWithStats(1 - opaque)
    gaps = [area for x, y, w, h, area in air[1:]
            if x > 0 and y > 0 and x + w < opaque.shape[1] and y + h < opaque.shape[0] and area > 10]
    assert len(gaps) >= 2

    svg = ET.fromstring(SilhouetteService.generate_svg(m, lm))
    ns = {"svg": "http://www.w3.org/2000/svg"}
    contour = svg.find(".//svg:path[@id='body-contour']", ns)
    assert contour.get("fill-rule") == "evenodd"
    assert contour.get("d") == paths["body"].svg()
    assert svg.find(".//svg:mask[@id='shorts-mask']", ns) is not None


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


@pytest.mark.parametrize("profile", PROFILES[:5])
def test_human_skeletal_proportions_and_natural_limb_alignment(profile):
    m = BodyMeasurements(**profile)
    lm = SilhouetteService.calculate_landmarks(m)
    height = lm["foot_right"][1] - lm["head_top"][1]
    leg_ratio = (lm["foot_right"][1] - lm["crotch"][1]) / height
    assert 0.45 <= leg_ratio <= 0.52
    assert lm["ankle_right"][0] <= lm["knee_right"][0] + 1.0
    assert lm["wrist_right"][0] >= lm["elbow_right"][0] - 1.0


def test_masculine_and_feminine_mannequin_anatomy_differ():
    male = SilhouetteService.calculate_landmarks(BodyMeasurements(**PROFILES[0]))
    female = SilhouetteService.calculate_landmarks(BodyMeasurements(**PROFILES[3]))
    male_radii = limb_radii(male, "masculine")
    female_radii = limb_radii(female, "feminine")

    assert female["neck_right"][0] < male["neck_right"][0]
    assert female_radii["upper"] < male_radii["upper"]
    assert female_radii["forearm"] < male_radii["forearm"]
    assert female["waist_right"][1] < male["waist_right"][1]


@pytest.mark.parametrize("profile", PROFILES[:5])
def test_mannequin_skeletal_proportions_and_limb_alignment(profile):
    m = BodyMeasurements(**profile)
    lm = SilhouetteService.calculate_landmarks(m)
    height = lm["foot_right"][1] - lm["head_top"][1]
    leg_ratio = (lm["foot_right"][1] - lm["crotch"][1]) / height
    assert 0.45 <= leg_ratio <= 0.52
    assert lm["ankle_right"][0] <= lm["knee_right"][0] + 1.0
    assert lm["wrist_right"][0] >= lm["elbow_right"][0] - 1.0


def test_masculine_and_feminine_mannequins_have_distinct_geometry():
    shared = dict(height=172, chest_circ=94, waist_circ=76, hip_circ=96, shoulder_width=41, arm_length=60, torso_length=54)
    male = SilhouetteService.calculate_landmarks(BodyMeasurements(**shared, gender_presentation="masculine"))
    female = SilhouetteService.calculate_landmarks(BodyMeasurements(**shared, gender_presentation="feminine"))

    assert female["neck_right"][0] < male["neck_right"][0]
    assert female["waist_right"][1] < male["waist_right"][1]

    male_radii = limb_radii(male, "masculine")
    female_radii = limb_radii(female, "feminine")
    assert female_radii["upper"] < male_radii["upper"]
    assert female_radii["calf"] < male_radii["calf"]

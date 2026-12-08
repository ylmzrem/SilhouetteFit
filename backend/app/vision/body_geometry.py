"""Shared, measurement-driven curves for the SVG preview and PNG try-on body.

Landmarks locate joints; the outline adds soft tissue around those joints.
Both renderers use these exact paths so fitting never changes the body shape.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

Point = Tuple[float, float]
Command = Tuple[str, Tuple[Point, ...]]


@dataclass
class BodyPath:
    commands: List[Command]

    def svg(self) -> str:
        return " ".join(
            kind + " " + " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            for kind, points in self.commands
        )

    def subpaths(self, steps: int = 16) -> List[np.ndarray]:
        """Flatten each loop separately, including holes in the visible outline."""
        result, vertices = [], []
        t = np.linspace(0, 1, steps + 1)[1:, None]
        u = 1 - t
        for kind, points in self.commands:
            if kind == "M":
                if vertices:
                    result.append(np.asarray(vertices))
                vertices = [np.asarray(points[0], dtype=float)]
                continue
            if kind == "Z":
                result.append(np.asarray(vertices))
                vertices = []
                continue
            if kind == "L":
                vertices.append(np.asarray(points[0], dtype=float))
                continue
            start = vertices[-1]
            values = np.asarray(points, dtype=float)
            if kind == "Q":
                vertices.extend(u * u * start + 2 * u * t * values[0] + t * t * values[1])
            else:
                vertices.extend(u ** 3 * start + 3 * u * u * t * values[0]
                                + 3 * u * t * t * values[1] + t ** 3 * values[2])
        if vertices:
            result.append(np.asarray(vertices))
        return result

    def sample(self, steps: int = 16) -> np.ndarray:
        return np.concatenate(self.subpaths(steps))


def reverse_segments(start: Point, segments: List[Command]) -> List[Command]:
    starts = [start] + [points[-1] for _, points in segments[:-1]]
    return [(kind, tuple(reversed(points[:-1])) + (previous,))
            for (kind, points), previous in reversed(list(zip(segments, starts)))]


def mirrored_outline(start: Point, segments: List[Command], cx: float) -> BodyPath:
    """Join a right-side contour to its reversed reflection at the centreline."""
    mirror = lambda p: (2 * cx - p[0], p[1])
    commands = [("M", (mirror(start),)), ("L", (start,))] + segments
    for kind, points in reverse_segments(start, segments):
        commands.append((kind, tuple(mirror(p) for p in points)))
    commands.append(("Z", ()))
    return BodyPath(commands)


def infer_gender(lm: Dict[str, Point], gender_presentation: str | None = None) -> str:
    """Resolve gender presentation explicitly or infer it from the landmark neck proportion."""
    if gender_presentation is not None:
        return gender_presentation
    head_h = max(lm["chin"][1] - lm["head_top"][1], 1.0)
    neck_ratio = (lm["neck_right"][0] - lm["head_top"][0]) / head_h
    if neck_ratio < 0.153:
        return "feminine"
    if neck_ratio > 0.167:
        return "masculine"
    return "neutral"


def limb_radii(lm: Dict[str, Point], gender_presentation: str | None = None) -> Dict[str, float]:
    """Scale arm and leg thickness with build and gender presentation."""
    cx, top = lm["head_top"]
    unit = (lm["foot_right"][1] - top) / 860.0
    gender = infer_gender(lm, gender_presentation)
    # Soft-tissue factor from waist/hip breadth relative to stature: thickens arms and legs with weight.
    index = ((lm["waist_right"][0] - cx) + (lm["hip_right"][0] - cx)) / 2 / (lm["foot_right"][1] - top)
    fat = float(np.clip(index / 0.086 - 1.0, -0.2, 0.6))
    feminine = gender == "feminine"
    masculine = gender == "masculine"
    gender_arm = 0.82 if feminine else (1.0 if masculine else 0.91)
    gender_leg = 0.94 if feminine else 1.0
    chest_build = float(np.clip((lm["chest_right"][0] - cx) / (76 * unit), 0.85, 1.32))
    arm_build = float(np.clip(1.22 * gender_arm * (0.72 + 0.28 * chest_build) * (1 + 0.8 * fat), 0.85, 2.0))
    leg_build = float(np.clip(1.2 * (lm["knee_right"][0] - cx) / (86 * 0.46 * unit) * gender_leg * (1 + 0.9 * fat), 0.9, 2.1))
    return {
        "unit": unit,
        "upper": 19.5 * unit * arm_build,
        "elbow": 15.5 * unit * arm_build,
        "forearm": 15.8 * unit * arm_build,
        "wrist": 9.5 * unit * arm_build,
        "knee": 18.5 * unit * leg_build,
        "calf": 20.0 * unit * leg_build,
        "calf_outer": 19.2 * unit * leg_build,
        "calf_inner": 21.0 * unit * leg_build,
        "ankle": 10.8 * unit * leg_build,
    }


def side_segments(points: List[Point], start_slope=None, end_slope=None) -> List[Command]:
    """Interpolate a side profile x(y) with cubic curves through the supplied levels."""
    xs, ys = zip(*points)
    slopes = PchipInterpolator(ys, xs).derivative()(ys)
    if start_slope is not None:
        slopes[0] = start_slope
    if end_slope is not None:
        slopes[-1] = end_slope

    segments: List[Command] = []
    for (x0, y0), (x1, y1), m0, m1 in zip(points, points[1:], slopes, slopes[1:]):
        dy = (y1 - y0) / 3
        segments.append(("C", ((x0 + m0 * dy, y0 + dy), (x1 - m1 * dy, y1 - dy), (x1, y1))))
    return segments


def between(p: Point, q: Point, x_fraction: float, y_fraction: float) -> Point:
    return (p[0] + (q[0] - p[0]) * x_fraction, p[1] + (q[1] - p[1]) * y_fraction)


def torso_segments(
    armpit: Point,
    chest: Point,
    waist: Point,
    hip: Point,
    gender_presentation: str = "neutral",
) -> List[Command]:
    # Smooth lateral torso contour keeping chest, waist, and hip as exact knots.
    feminine = gender_presentation == "feminine"
    ribcage = between(chest, waist, 0.68 if feminine else 0.58, 0.44)
    upper_hip = between(waist, hip, 0.44 if feminine else 0.34, 0.36)
    return side_segments([armpit, chest, ribcage, waist, upper_hip, hip], start_slope=0.0, end_slope=0.0)


def union_outline(core: BodyPath, arms: Tuple[BodyPath, BodyPath]) -> BodyPath:
    """Recover the visible contour of touching shapes, including enclosed gaps."""
    # Use subpixel resolution for the occasional contact case. Normal poses
    # retain their original cubic curves.
    scale = 4
    polygons = [np.rint(part.sample(24) * scale).astype(np.int32) for part in (core, *arms)]
    bounds = np.concatenate(polygons)
    origin = bounds.min(axis=0) - 2
    w, h = bounds.max(axis=0) - origin + 3
    mask = np.zeros((h, w), dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [polygon - origin], 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    commands = []
    for contour in contours:
        if abs(cv2.contourArea(contour)) < 4 * scale * scale:
            continue
        points = [tuple(p) for p in (cv2.approxPolyDP(contour, 0.8, True)[:, 0] + origin) / scale]
        if len(points) >= 3:
            commands.extend([("M", (points[0],)), *(("L", (p,)) for p in points[1:]), ("Z", ())])
    return BodyPath(commands)


def arm_contacts_body(armpit: Point, trunk: List[Command], arm: BodyPath) -> bool:
    trunk_edge = BodyPath([("M", (armpit,)), *trunk]).sample(32)
    arm_edge = arm.sample(32)
    x, y = arm_edge.T
    valid = (y > armpit[1] + 1.5) & (y <= trunk_edge[-1, 1])
    trunk_x = np.interp(y[valid], trunk_edge[:, 1], trunk_edge[:, 0])
    return bool(np.any(x[valid] < trunk_x))


def build_body_paths(lm: Dict[str, Point], gender_presentation: str | None = None) -> Dict[str, BodyPath]:
    """Create a poised mannequin front view with human proportions, smooth joints, and sculpted limbs."""
    cx, top = lm["head_top"]
    chin_y = lm["chin"][1]
    height = lm["foot_right"][1] - top
    gender = infer_gender(lm, gender_presentation)
    feminine = gender == "feminine"
    radii = limb_radii(lm, gender)
    unit = radii["unit"]
    head_h = chin_y - top
    head_r = lm["head_right"][0] - cx
    neck_r = lm["neck_right"][0] - cx
    shoulder_x, shoulder_y = lm["shoulder_right"]
    deltoid_x, deltoid_y = lm["deltoid_right"]
    deltoid_offset = deltoid_x - shoulder_x
    elbow_x, elbow_y = lm["elbow_right"]
    wrist_x, wrist_y = lm["wrist_right"]
    armpit_x, armpit_y = lm["armpit_right"]
    chest_x, chest_y = lm["chest_right"]
    waist_x, waist_y = lm["waist_right"]
    hip_x, hip_y = lm["hip_right"]
    _, crotch_y = lm["crotch"]
    knee_x, knee_y = lm["knee_right"]
    ankle_x, ankle_y = lm["ankle_right"]
    floor_y = lm["foot_right"][1]

    upper_r, elbow_r, forearm_r, wrist_r = (
        radii["upper"], radii["elbow"], radii["forearm"], radii["wrist"])
    knee_r, calf_outer_r, calf_inner_r, ankle_r = (
        radii["knee"], radii["calf_outer"], radii["calf_inner"], radii["ankle"])
    hand_h = height * 0.082
    forearm_x, forearm_y = between((elbow_x, elbow_y), (wrist_x, wrist_y), 0.32, 0.32)
    calf_out_x, calf_out_y = between((knee_x, knee_y), (ankle_x, ankle_y), 0.28, 0.28)
    calf_in_x, calf_in_y = between((knee_x, knee_y), (ankle_x, ankle_y), 0.35, 0.35)

    # Sculpted mannequin cranium, subtle ears, and gender-aware jaw taper.
    jaw_w = 0.72 if feminine else 0.80
    chin_w = 0.28 if feminine else 0.36
    head = mirrored_outline((cx, top), [
        ("C", ((cx + head_r * 0.72, top), (cx + head_r * 0.98, top + head_h * 0.18),
               (cx + head_r * 0.94, top + head_h * 0.45))),
        ("C", ((cx + head_r * 1.07, top + head_h * 0.43),
               (cx + head_r * 1.06, top + head_h * 0.63),
               (cx + head_r * 0.86, top + head_h * 0.64))),
        ("C", ((cx + head_r * jaw_w, top + head_h * 0.82),
               (cx + head_r * chin_w, chin_y), (cx, chin_y))),
    ], cx)

    # Neck flows naturally into trapezius slope and rounded deltoid cap.
    neck = (cx + neck_r, chin_y - head_h * 0.12)
    neck_base_y = lm["neck_right"][1]
    deltoid = (deltoid_x, deltoid_y)
    armpit = (armpit_x, armpit_y)
    trap_slope = 0.64 if feminine else 0.56
    crest = (shoulder_x - deltoid_offset * 0.48, shoulder_y - deltoid_offset * (0.06 if feminine else 0.10))
    upper_x, upper_y = between(deltoid, (elbow_x + elbow_r, elbow_y), 0.46, 0.42)
    upper_arm = (upper_x + 0.08 * upper_r, upper_y)
    deltoid_slope = 0.55 * (upper_arm[0] - deltoid_x) / max(upper_arm[1] - deltoid_y, 1.0)
    cap_tangent = (deltoid_x - deltoid_slope * 9.0 * unit, deltoid_y - 9.0 * unit)
    shoulder = [
        ("C", ((cx + neck_r * 0.94, neck_base_y + (shoulder_y - neck_base_y) * trap_slope),
               (crest[0] - 14 * unit, crest[1] - 1.5 * unit), crest)),
        ("C", ((crest[0] + 11 * unit, crest[1] + 2.5 * unit), cap_tangent, deltoid)),
    ]

    # Smooth inner arm contour directly from armpit without any outward ledge.
    inner_upper_x, inner_upper_y = between(armpit, (elbow_x - elbow_r, elbow_y), 0.42, 0.42)
    inner_upper = (inner_upper_x + 4.5 * unit, inner_upper_y - 2.0 * unit)
    inner = [
        ("Q", ((armpit_x + 8 * unit, armpit_y - 1.5 * unit), inner_upper)),
        *side_segments([
            inner_upper,
            (elbow_x - elbow_r, elbow_y),
            (forearm_x - forearm_r, forearm_y),
            (wrist_x - wrist_r, wrist_y),
        ]),
    ]

    # Slender mannequin hand with natural thumb angle and tapered fingertips.
    palm_out = wrist_x + wrist_r + 3.5 * unit
    hand = [
        ("C", ((palm_out, wrist_y + hand_h * 0.28),
               (wrist_x + wrist_r + 2 * unit, wrist_y + hand_h * 0.78),
               (wrist_x - 1 * unit, wrist_y + hand_h))),
        ("Q", ((wrist_x - 7.5 * unit, wrist_y + hand_h * 1.02),
               (wrist_x - 9.5 * unit, wrist_y + hand_h * 0.70))),
        ("L", ((wrist_x - 12 * unit, wrist_y + hand_h * 0.44),)),
        ("Q", ((wrist_x - 18 * unit, wrist_y + hand_h * 0.46),
               (wrist_x - 16.5 * unit, wrist_y + hand_h * 0.28))),
        ("Q", ((wrist_x - 13 * unit, wrist_y + hand_h * 0.12),
               (wrist_x - wrist_r, wrist_y))),
    ]

    arm = [
        *side_segments([deltoid, upper_arm, (elbow_x + elbow_r, elbow_y),
                        (forearm_x + forearm_r, forearm_y), (wrist_x + wrist_r, wrist_y)],
                       start_slope=deltoid_slope),
        *hand,
        *reverse_segments(armpit, inner),
    ]
    trunk = torso_segments(armpit, (chest_x, chest_y), (waist_x, waist_y), (hip_x, hip_y), gender)

    thigh_span = knee_y - hip_y
    outer_thigh_x = hip_x + (3.5 if feminine else 1.5) * unit
    outer_thigh_y = hip_y + thigh_span * 0.16
    outer_leg = [
        ("C", ((outer_thigh_x, outer_thigh_y),
               (knee_x + knee_r + 9 * unit, knee_y - thigh_span * 0.30),
               (knee_x + knee_r, knee_y))),
        ("C", ((knee_x + knee_r, knee_y + 14 * unit),
               (calf_out_x + calf_outer_r, calf_out_y - 16 * unit),
               (calf_out_x + calf_outer_r, calf_out_y))),
        ("C", ((calf_out_x + calf_outer_r, calf_out_y + 34 * unit),
               (ankle_x + ankle_r, ankle_y - 26 * unit),
               (ankle_x + ankle_r, ankle_y))),
        ("C", ((ankle_x + ankle_r, ankle_y + 8 * unit),
               (ankle_x + 18 * unit, floor_y - 11 * unit),
               (ankle_x + 18 * unit, floor_y - 3 * unit))),
        ("Q", ((ankle_x + 18 * unit, floor_y), (ankle_x + 12 * unit, floor_y))),
    ]
    inner_leg = [
        ("L", ((ankle_x - 9 * unit, floor_y),)),
        ("Q", ((ankle_x - 12 * unit, floor_y - 4 * unit), (ankle_x - ankle_r, ankle_y))),
        ("C", ((ankle_x - ankle_r, ankle_y - 30 * unit),
               (calf_in_x - calf_inner_r, calf_in_y + 24 * unit),
               (calf_in_x - calf_inner_r, calf_in_y))),
        ("C", ((calf_in_x - calf_inner_r, calf_in_y - 18 * unit),
               (knee_x - knee_r, knee_y + 15 * unit),
               (knee_x - knee_r, knee_y))),
        ("C", ((knee_x - knee_r - 2 * unit, knee_y - thigh_span * 0.28),
               (cx + 12 * unit, crotch_y + thigh_span * 0.14),
               (cx + 5 * unit, crotch_y + 3 * unit))),
        ("Q", ((cx + 2.5 * unit, crotch_y), (cx, crotch_y))),
    ]
    core = mirrored_outline(neck, [*shoulder, ("L", (armpit,)), *trunk, *outer_leg, *inner_leg], cx)
    right_arm = BodyPath([("M", (deltoid,)), *arm, ("Z", ())])
    paths = {"head": head, "core": core}
    if arm_contacts_body(armpit, [*trunk, *outer_leg], right_arm):
        left_arm = BodyPath([(kind, tuple((2 * cx - x, y) for x, y in points))
                             for kind, points in right_arm.commands])
        body = union_outline(core, (right_arm, left_arm))
        paths["contact_arms"] = BodyPath(right_arm.commands + left_arm.commands)
    else:
        body = mirrored_outline(neck, [*shoulder, *arm, *trunk, *outer_leg, *inner_leg], cx)

    # Fitted mannequin basewear contoured smoothly to the hip and upper thigh.
    band_y = waist_y + (hip_y - waist_y) * (0.58 if feminine else 0.54)
    band_x = waist_x + (hip_x - waist_x) * (0.60 if feminine else 0.56)
    shorts_y = crotch_y + (18 if feminine else 24) * unit
    shorts = mirrored_outline((cx, band_y + 3 * unit), [
        ("Q", ((cx + (band_x - cx) * 0.56, band_y + 3 * unit), (band_x + 2 * unit, band_y - 2 * unit))),
        ("Q", ((hip_x + 8 * unit, band_y + (hip_y - band_y) * 0.54), (hip_x + 5 * unit, hip_y))),
        ("L", ((hip_x + 6 * unit, shorts_y),)),
        ("Q", ((knee_x, shorts_y + 4 * unit), (cx + 7 * unit, shorts_y - (4 if feminine else 0) * unit))),
        ("L", ((cx, crotch_y + 3 * unit),)),
    ], cx)
    return {**paths, "body": body, "shorts": shorts}


def build_body_details(lm: Dict[str, Point], gender_presentation: str | None = None) -> List[BodyPath]:
    """Quiet anatomical surface cues (clavicles, navel, kneecaps) without skeletal clutter."""
    cx = lm["head_top"][0]
    unit = (lm["foot_right"][1] - lm["head_top"][1]) / 860
    neck_y = lm["neck_center"][1]
    details = []
    for side in (-1, 1):
        shoulder = lm["shoulder_right" if side == 1 else "shoulder_left"]
        details.append(BodyPath([
            ("M", ((cx + side * 7 * unit, neck_y + 11 * unit),)),
            ("C", ((cx + side * 24 * unit, neck_y + 15 * unit),
                   (cx + (shoulder[0] - cx) * 0.55, shoulder[1] - 4 * unit),
                   (shoulder[0] - side * 16 * unit, shoulder[1] - 1 * unit))),
        ]))
        knee = lm["knee_right" if side == 1 else "knee_left"]
        details.append(BodyPath([
            ("M", ((knee[0] - 6.5 * unit, knee[1] + 2 * unit),)),
            ("Q", ((knee[0], knee[1] + 7 * unit), (knee[0] + 6.5 * unit, knee[1] + 2 * unit))),
        ]))
    waist_y = lm["waist_center"][1]
    hip_y = lm["hip_center"][1]
    navel_y = waist_y + (hip_y - waist_y) * 0.20
    details.append(BodyPath([
        ("M", ((cx - 2.5 * unit, navel_y),)),
        ("Q", ((cx, navel_y + 2.5 * unit), (cx + 2.5 * unit, navel_y))),
    ]))
    return details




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


def limb_radii(lm: Dict[str, Point]) -> Dict[str, float]:
    """Scale leg thickness with stance and keep arm thickness independent of the hips."""
    cx, top = lm["head_top"]
    unit = (lm["foot_right"][1] - top) / 860.0
    leg_build = float(np.clip((lm["knee_right"][0] - cx) / (86 * 0.51 * unit), 0.78, 1.35))
    return {
        "unit": unit,
        "upper": 23 * unit, "elbow": 15 * unit,
        "forearm": 18 * unit, "wrist": 10 * unit,
        "knee": 19 * unit * leg_build, "calf": 26 * unit * leg_build, "ankle": 11 * unit * leg_build,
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


def torso_segments(armpit: Point, chest: Point, waist: Point, hip: Point) -> List[Command]:
    # The lower rib cage turns inward before the waist and the upper pelvis
    # rounds out before reaching the measured hip. The three measured spans
    # remain exact knots of the outline.
    ribcage = between(chest, waist, 0.63, 0.45)
    upper_hip = between(waist, hip, 0.36, 0.38)
    axilla_fold = (armpit[0] - 3, armpit[1] + 5)
    return [
        ("Q", ((armpit[0] - 4, armpit[1]), axilla_fold)),
        *side_segments([axilla_fold, chest, ribcage, waist, upper_hip, hip], end_slope=0.0),
    ]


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
        points = [tuple(p) for p in (cv2.approxPolyDP(contour, 0.8, True)[:, 0] + origin) / scale]
        if len(points) >= 3:
            commands.extend([("M", (points[0],)), *(("L", (p,)) for p in points[1:]), ("Z", ())])
    return BodyPath(commands)


def arm_contacts_body(armpit: Point, trunk: List[Command], arm: BodyPath) -> bool:
    trunk_edge = BodyPath([("M", (armpit,)), *trunk]).sample(32)
    arm_edge = arm.sample(32)
    x, y = arm_edge.T
    valid = (y > armpit[1] + 0.08) & (y <= trunk_edge[-1, 1])
    trunk_x = np.interp(y[valid], trunk_edge[:, 1], trunk_edge[:, 0])
    return bool(np.any(x[valid] < trunk_x))


def build_body_paths(lm: Dict[str, Point]) -> Dict[str, BodyPath]:
    """Create a relaxed front view with rounded joints, hands, calves and feet."""
    cx, top = lm["head_top"]
    chin_y = lm["chin"][1]
    height = lm["foot_right"][1] - top
    radii = limb_radii(lm)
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
    knee_r, calf_r, ankle_r = radii["knee"], radii["calf"], radii["ankle"]
    hand_h = height * 0.085
    forearm_x, forearm_y = between((elbow_x, elbow_y), (wrist_x, wrist_y), 0.31, 0.31)
    calf_x = knee_x + (ankle_x - knee_x) * 0.3
    calf_y = knee_y + (ankle_y - knee_y) * 0.3

    # Cranium, subtle ears and jaw. Neck overlaps the jaw so the head stays attached.
    head = mirrored_outline((cx, top), [
        ("C", ((cx + head_r * 0.76, top), (cx + head_r, top + head_h * 0.2),
               (cx + head_r * 0.94, top + head_h * 0.46))),
        ("C", ((cx + head_r * 1.16, top + head_h * 0.39),
               (cx + head_r * 1.14, top + head_h * 0.68),
               (cx + head_r * 0.87, top + head_h * 0.66))),
        ("C", ((cx + head_r * 0.8, top + head_h * 0.83),
               (cx + head_r * 0.38, chin_y), (cx, chin_y))),
    ], cx)

    neck = (cx + neck_r, chin_y - head_h * 0.12)
    deltoid = (deltoid_x, deltoid_y)
    armpit = (armpit_x, armpit_y)
    crest = (shoulder_x - deltoid_offset * 0.43, shoulder_y - deltoid_offset * 0.42)
    upper_x, upper_y = between(deltoid, (elbow_x + elbow_r, elbow_y), 0.53, 0.43)
    upper_arm = (upper_x + 0.14 * upper_r, upper_y)
    deltoid_slope = 0.66 * (upper_arm[0] - deltoid_x) / (upper_y - deltoid_y)
    cap_tangent = (deltoid_x - deltoid_slope * 9 * unit, deltoid_y - 9 * unit)
    shoulder = [
        ("C", ((cx + neck_r * 0.83, lm["neck_right"][1] + 2 * unit),
               (crest[0] - 20 * unit, crest[1] - 5 * unit), crest)),
        ("C", ((crest[0] + 17 * unit, crest[1] + 4.25 * unit), cap_tangent, deltoid)),
    ]
    axilla_fold = (armpit_x + 9 * unit, armpit_y + 5 * unit)
    inner = [
        ("Q", ((armpit_x + 6 * unit, armpit_y), axilla_fold)),
        *side_segments([axilla_fold, (elbow_x - elbow_r, elbow_y),
                        (forearm_x - forearm_r, forearm_y), (wrist_x - wrist_r, wrist_y)]),
    ]
    arm = [
        *side_segments([deltoid, upper_arm, (elbow_x + elbow_r, elbow_y),
                        (forearm_x + forearm_r, forearm_y), (wrist_x + wrist_r, wrist_y)],
                       start_slope=deltoid_slope),
        ("C", ((wrist_x + wrist_r + 6 * unit, wrist_y + hand_h * 0.3),
               (wrist_x + wrist_r + 5 * unit, wrist_y + hand_h * 0.85),
               (wrist_x + 2 * unit, wrist_y + hand_h))),
        ("Q", ((wrist_x - 10 * unit, wrist_y + hand_h * 1.06),
               (wrist_x - 13 * unit, wrist_y + hand_h * 0.72))),
        ("L", ((wrist_x - 17 * unit, wrist_y + hand_h * 0.42),)),
        ("Q", ((wrist_x - 27 * unit, wrist_y + hand_h * 0.47),
               (wrist_x - 25 * unit, wrist_y + hand_h * 0.28))),
        ("Q", ((wrist_x - 22 * unit, wrist_y + hand_h * 0.12),
               (wrist_x - wrist_r, wrist_y))),
        *reverse_segments(armpit, inner),
    ]
    trunk = torso_segments(armpit, (chest_x, chest_y), (waist_x, waist_y), (hip_x, hip_y))
    outer_leg = [
        ("C", ((hip_x, hip_y + 55 * unit),
               (knee_x + knee_r, knee_y - 52 * unit), (knee_x + knee_r, knee_y))),
        ("C", ((knee_x + knee_r, knee_y + 15 * unit),
               (calf_x + calf_r, calf_y - 15 * unit), (calf_x + calf_r, calf_y))),
        ("C", ((calf_x + calf_r, calf_y + 35 * unit),
               (ankle_x + ankle_r, ankle_y - 28 * unit), (ankle_x + ankle_r, ankle_y))),
        ("C", ((ankle_x + ankle_r, ankle_y + 8 * unit),
               (ankle_x + 30 * unit, floor_y - 14 * unit),
               (ankle_x + 30 * unit, floor_y - 4 * unit))),
        ("Q", ((ankle_x + 30 * unit, floor_y), (ankle_x + 22 * unit, floor_y))),
    ]
    inner_leg = [
        ("L", ((ankle_x - 14 * unit, floor_y),)),
        ("Q", ((ankle_x - 18 * unit, floor_y - 5 * unit), (ankle_x - ankle_r, ankle_y))),
        ("C", ((ankle_x - ankle_r, ankle_y - 32 * unit),
               (calf_x - calf_r, calf_y + 26 * unit), (calf_x - calf_r, calf_y))),
        ("C", ((calf_x - calf_r, calf_y - 18 * unit),
               (knee_x - knee_r, knee_y + 16 * unit), (knee_x - knee_r, knee_y))),
        ("C", ((knee_x - knee_r, knee_y - 55 * unit),
               (cx + 13 * unit, crotch_y + 16 * unit), (cx + 7 * unit, crotch_y + 5 * unit))),
        ("Q", ((cx + 4 * unit, crotch_y), (cx, crotch_y))),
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

    # Simple fitted shorts, clipped to the body by both renderers.
    band_y = waist_y + (hip_y - waist_y) * 0.55
    band_x = waist_x + (hip_x - waist_x) * 0.56
    shorts_y = crotch_y + 29 * unit
    shorts = mirrored_outline((cx, band_y + 3 * unit), [
        ("Q", ((cx + (band_x - cx) * 0.56, band_y + 3 * unit), (band_x + 2 * unit, band_y - 2 * unit))),
        ("Q", ((hip_x + 8 * unit, band_y + (hip_y - band_y) * 0.54), (hip_x + 5 * unit, hip_y))),
        ("L", ((hip_x + 6 * unit, shorts_y),)),
        ("Q", ((knee_x, shorts_y + 4 * unit), (cx + 8 * unit, shorts_y))),
        ("L", ((cx, crotch_y + 4 * unit),)),
    ], cx)
    return {**paths, "body": body, "shorts": shorts}


def build_body_details(lm: Dict[str, Point]) -> List[BodyPath]:
    """Quiet surface cues instead of dark skeletal circles and dashed bones."""
    cx = lm["head_top"][0]
    unit = (lm["foot_right"][1] - lm["head_top"][1]) / 860
    neck_y = lm["neck_center"][1]
    details = []
    for side in (-1, 1):
        shoulder = lm["shoulder_right" if side == 1 else "shoulder_left"]
        details.append(BodyPath([
            ("M", ((cx + side * 9 * unit, neck_y + 13 * unit),)),
            ("C", ((cx + side * 27 * unit, neck_y + 17 * unit),
                   (cx + (shoulder[0] - cx) * 0.57, shoulder[1] - 6 * unit),
                   (shoulder[0] - side * 19 * unit, shoulder[1] - 2 * unit))),
        ]))
        knee = lm["knee_right" if side == 1 else "knee_left"]
        details.append(BodyPath([
            ("M", ((knee[0] - 8 * unit, knee[1] + 2 * unit),)),
            ("Q", ((knee[0], knee[1] + 8 * unit), (knee[0] + 8 * unit, knee[1] + 2 * unit))),
        ]))
    waist_y = lm["waist_center"][1]
    details.append(BodyPath([
        ("M", ((cx - 3 * unit, waist_y - 6 * unit),)),
        ("Q", ((cx, waist_y - 3 * unit), (cx + 3 * unit, waist_y - 6 * unit))),
    ]))
    return details

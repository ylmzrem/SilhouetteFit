"""Shared, measurement-driven curves for the SVG preview and PNG try-on body.

Landmarks locate joints; the outline adds soft tissue around those joints.
Both renderers use these exact paths so fitting never changes the body shape.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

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

    def sample(self, steps: int = 16) -> np.ndarray:
        """Flatten Bézier segments for the raster renderer without a second model."""
        result = []
        current = np.zeros(2)
        for kind, points in self.commands:
            if kind == "Z":
                continue
            values = np.asarray(points, dtype=float)
            if kind in ("M", "L"):
                current = values[0]
                result.append(current)
                continue
            start = current
            for t in np.linspace(0, 1, steps + 1)[1:]:
                u = 1 - t
                if kind == "Q":
                    point = u * u * start + 2 * u * t * values[0] + t * t * values[1]
                else:
                    point = (u ** 3 * start + 3 * u * u * t * values[0]
                             + 3 * u * t * t * values[1] + t ** 3 * values[2])
                result.append(point)
            current = values[-1]
        return np.asarray(result)


def mirrored_outline(start: Point, segments: List[Command], cx: float) -> BodyPath:
    """Join a right-side contour to its reversed reflection at the centreline."""
    mirror = lambda p: (2 * cx - p[0], p[1])
    commands = [("M", (mirror(start),)), ("L", (start,))] + segments
    starts = [start] + [points[-1] for _, points in segments[:-1]]
    for (kind, points), previous in reversed(list(zip(segments, starts))):
        controls = tuple(mirror(p) for p in reversed(points[:-1]))
        commands.append((kind, controls + (mirror(previous),)))
    commands.append(("Z", ()))
    return BodyPath(commands)


def limb_radii(lm: Dict[str, Point]) -> Dict[str, float]:
    """Limb half-widths scale with the figure and body build, rather than fixed 6px bones."""
    cx, top = lm["head_top"]
    unit = (lm["foot_right"][1] - top) / 860.0
    build = float(np.clip((lm["hip_right"][0] - cx) / (86 * unit), 0.78, 1.35))
    return {
        "unit": unit,
        "upper": 25 * unit * build, "elbow": 18 * unit * build,
        "forearm": 21 * unit * build, "wrist": 11 * unit * build,
        "knee": 19 * unit * build, "calf": 26 * unit * build, "ankle": 11 * unit * build,
    }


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
    forearm_x = elbow_x + (wrist_x - elbow_x) * 0.35
    forearm_y = elbow_y + (wrist_y - elbow_y) * 0.35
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

    body = mirrored_outline((cx + neck_r, chin_y - head_h * 0.12), [
        ("C", ((cx + neck_r * 0.95, lm["neck_right"][1]),
               (shoulder_x - upper_r * 0.8, shoulder_y - 9 * unit),
               (shoulder_x, shoulder_y))),
        ("C", ((shoulder_x + upper_r, shoulder_y + 2 * unit),
               (elbow_x + upper_r, elbow_y - upper_r),
               (elbow_x + elbow_r, elbow_y))),
        ("C", ((elbow_x + elbow_r, elbow_y + 12 * unit),
               (forearm_x + forearm_r, forearm_y - 12 * unit),
               (forearm_x + forearm_r, forearm_y))),
        ("C", ((forearm_x + forearm_r, forearm_y + 25 * unit),
               (wrist_x + wrist_r, wrist_y - 18 * unit), (wrist_x + wrist_r, wrist_y))),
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
        ("C", ((wrist_x - wrist_r, wrist_y - 20 * unit),
               (forearm_x - forearm_r, forearm_y + 20 * unit),
               (elbow_x - elbow_r, elbow_y))),
        ("C", ((elbow_x - upper_r, elbow_y - upper_r),
               (armpit_x + 10 * unit, armpit_y - 18 * unit), (armpit_x, armpit_y))),
        ("C", ((armpit_x - 2 * unit, armpit_y + 10 * unit),
               (chest_x, chest_y - 12 * unit), (chest_x, chest_y))),
        ("C", ((chest_x, chest_y + (waist_y - chest_y) * 0.4),
               (waist_x, waist_y - 22 * unit), (waist_x, waist_y))),
        ("C", ((waist_x, waist_y + 30 * unit),
               (hip_x, hip_y - 32 * unit), (hip_x, hip_y))),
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
        ("L", ((ankle_x - 14 * unit, floor_y),)),
        ("Q", ((ankle_x - 18 * unit, floor_y - 5 * unit), (ankle_x - ankle_r, ankle_y))),
        ("C", ((ankle_x - ankle_r, ankle_y - 32 * unit),
               (calf_x - calf_r, calf_y + 26 * unit), (calf_x - calf_r, calf_y))),
        ("C", ((calf_x - calf_r, calf_y - 18 * unit),
               (knee_x - knee_r, knee_y + 16 * unit), (knee_x - knee_r, knee_y))),
        ("C", ((knee_x - knee_r, knee_y - 55 * unit),
               (cx + 13 * unit, crotch_y + 16 * unit), (cx + 7 * unit, crotch_y + 5 * unit))),
        ("Q", ((cx + 4 * unit, crotch_y), (cx, crotch_y))),
    ], cx)

    # Simple fitted shorts, clipped to the body by both renderers.
    band_y = waist_y + (hip_y - waist_y) * 0.55
    shorts_y = crotch_y + 29 * unit
    shorts = mirrored_outline((cx, band_y + 3 * unit), [
        ("Q", ((hip_x - 15 * unit, band_y), (hip_x + 6 * unit, band_y - 2 * unit))),
        ("L", ((hip_x + 6 * unit, shorts_y),)),
        ("Q", ((knee_x, shorts_y + 4 * unit), (cx + 8 * unit, shorts_y))),
        ("L", ((cx, crotch_y + 4 * unit),)),
    ], cx)
    return {"head": head, "body": body, "shorts": shorts}


def build_body_details(lm: Dict[str, Point]) -> List[BodyPath]:
    """Quiet surface cues instead of dark skeletal circles and dashed bones."""
    cx = lm["head_top"][0]
    unit = (lm["foot_right"][1] - lm["head_top"][1]) / 860
    details = []
    for side in (-1, 1):
        shoulder = lm["shoulder_right" if side == 1 else "shoulder_left"]
        details.append(BodyPath([
            ("M", ((cx + side * 6 * unit, shoulder[1] + 5 * unit),)),
            ("Q", ((cx + side * 35 * unit, shoulder[1] - 2 * unit),
                   (shoulder[0] - side * 17 * unit, shoulder[1] + 5 * unit))),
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

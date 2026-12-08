"""Measurement-driven adult proportions and a shared vector body silhouette."""

import math
from typing import Dict, Tuple

from app.models.schemas import BodyMeasurements, SilhouetteResponse
from app.vision.mannequin import render_mannequin_svg
from app.vision.torso import PROFILES, ellipse_perimeter, frontal_width


class SilhouetteService:
    """Locate anatomical joints, then draw a rounded outline around them."""

    CANVAS_WIDTH = 800
    CANVAS_HEIGHT = 1000

    @classmethod
    def calculate_landmarks(cls, m: BodyMeasurements) -> Dict[str, Tuple[float, float]]:
        # Real stature scaling: 170 cm = 820 px, feet fixed on the floor (capped so tall bodies fit the canvas).
        scale = min(820.0 / 170.0, 930.0 / m.height)
        height = m.height * scale
        cx, floor = cls.CANVAS_WIDTH / 2, 950.0
        top = floor - height
        feminine = m.gender_presentation == "feminine"
        masculine = m.gender_presentation == "masculine"
        profile = PROFILES[m.gender_presentation or "neutral"]
        head_h = height / (7.75 if feminine else (7.6 if masculine else 7.675))
        # Body-mass index proxy from waist/hip girth vs. stature (0 = average build).
        fat = min(max((m.waist_circ + m.hip_circ) / 2 / m.height / 0.503 - 1.0, -0.2), 0.6)
        head_r = head_h * (0.315 if feminine else (0.34 if masculine else 0.328)) * (1 + 0.12 * fat)
        chin = top + head_h
        neck_r = head_h * (0.195 if feminine else (0.230 if masculine else 0.212))
        neck_r *= 1 + 0.55 * fat
        neck_y = chin + head_h * (0.20 if feminine else 0.18)
        shoulder_y = floor - height * profile.shoulder_height
        shoulder_r = m.shoulder_width * scale / 2
        deltoid_offset = height * profile.deltoid_offset

        chest_ratio = 1 / ellipse_perimeter(1.0, profile.chest_depth_ratio)
        chest_r = frontal_width(m.chest_circ, m.chest_width, m.chest_depth, chest_ratio) * scale / 2
        waist_r = frontal_width(m.waist_circ, m.waist_width, m.waist_depth, profile.waist_width_ratio) * scale / 2
        hip_r = frontal_width(m.hip_circ, m.hip_width, m.hip_depth, profile.hip_width_ratio) * scale / 2

        torso = min(max((m.torso_length or m.height * 0.31) * 0.88 * scale, height * 0.22), height * 0.34)
        armpit_y = shoulder_y + torso * profile.axilla
        armpit_r = min(chest_r * 0.96, shoulder_r + deltoid_offset * 0.55)
        chest_y = shoulder_y + torso * profile.chest
        waist_y = shoulder_y + torso * profile.waist
        hip_y = shoulder_y + torso
        crotch_y = hip_y + height * (0.044 if feminine else 0.048)
        ankle_y = floor - height * 0.042
        knee_y = crotch_y + (ankle_y - crotch_y) * 0.48

        arm = (m.arm_length or m.height * 0.34) * scale
        clearance = max(chest_r, waist_r, hip_r) + height * 0.055
        spread = min(max(height * 0.045, clearance - shoulder_r), arm * 0.80)
        upper_len, lower_len = arm * 0.54, arm * 0.46
        arm_clearance = 18.0
        clearance_slope = max(
            0.0,
            (chest_r + arm_clearance - shoulder_r) / (chest_y - shoulder_y),
            (waist_r + arm_clearance - shoulder_r) / (waist_y - shoulder_y),
            (hip_r + arm_clearance - shoulder_r) / (hip_y - shoulder_y),
        )
        clearance_sine = clearance_slope / math.hypot(clearance_slope, 1.0)
        hand_limit = cx - shoulder_r - 36.0
        min_upper_sin = 0.095 if feminine else 0.105
        upper_dx = min(upper_len * 0.84, hand_limit, max(upper_len * min_upper_sin, upper_len * clearance_sine))
        carry_sin = 0.11 if feminine else 0.075
        lower_dx = min(
            lower_len * 0.72,
            max(0.0, hand_limit - upper_dx),
            max(lower_len * carry_sin, (spread - upper_dx) * 0.55 if spread > upper_dx else 0.0),
        )
        elbow_y = shoulder_y + math.sqrt(upper_len ** 2 - upper_dx ** 2)
        wrist_y = elbow_y + math.sqrt(lower_len ** 2 - lower_dx ** 2)
        deltoid_y = shoulder_y + min(deltoid_offset * 1.15, (elbow_y - shoulder_y) * 0.42)
        armpit_y = min(armpit_y, elbow_y - 14.0)

        stance_radius = m.hip_circ / 2.78 * scale / 2
        knee_offset = stance_radius * (0.46 if feminine else 0.50)
        ankle_offset = stance_radius * (0.44 if feminine else 0.49)

        lm = {
            "head_top": (cx, top), "head_center": (cx, top + head_h * 0.48),
            "head_left": (cx - head_r, top + head_h * 0.45),
            "head_right": (cx + head_r, top + head_h * 0.45),
            "chin": (cx, chin), "neck_center": (cx, neck_y),
            "chest_center": (cx, chest_y), "waist_center": (cx, waist_y),
            "hip_center": (cx, hip_y), "crotch": (cx, crotch_y),
        }
        for side, sign in (("left", -1), ("right", 1)):
            for name, radius, y in (
                ("neck", neck_r, neck_y),
                ("shoulder", shoulder_r, shoulder_y),
                ("deltoid", shoulder_r + deltoid_offset, deltoid_y),
                ("armpit", armpit_r, armpit_y),
                ("chest", chest_r, chest_y),
                ("waist", waist_r, waist_y), ("hip", hip_r, hip_y),
                ("elbow", shoulder_r + upper_dx, elbow_y),
                ("wrist", shoulder_r + upper_dx + lower_dx, wrist_y),
                ("knee", knee_offset, knee_y),
                ("ankle", ankle_offset, ankle_y),
                ("foot", ankle_offset, floor),
            ):
                lm[f"{name}_{side}"] = (cx + sign * radius, y)
        return {key: (round(x, 2), round(y, 2)) for key, (x, y) in lm.items()}

    @classmethod
    def generate_svg(cls, m: BodyMeasurements, landmarks: Dict[str, Tuple[float, float]]) -> str:
        guides = []
        for name, label, measurement, color in (
            ("shoulder", "Shoulder width", m.shoulder_width, "#6366f1"),
            ("chest", "Chest circumference", m.chest_circ, "#4f46e5"),
            ("waist", "Waist circumference", m.waist_circ, "#8b5cf6"),
            ("hip", "Hip circumference", m.hip_circ, "#d946ef"),
        ):
            left, right = landmarks[f"{name}_left"], landmarks[f"{name}_right"]
            y = left[1]
            label_x = min(right[0] + 34, cls.CANVAS_WIDTH - 183)
            guides.append(f'''<g class="guide-line {name}-guide">
                <line x1="{left[0]}" y1="{y}" x2="{right[0]}" y2="{y}" stroke="{color}" stroke-width="1.5" stroke-dasharray="4 4" />
                <circle cx="{left[0]}" cy="{y}" r="3" fill="{color}" />
                <circle cx="{right[0]}" cy="{y}" r="3" fill="{color}" />
                <rect x="{label_x}" y="{y - 12}" width="171" height="24" rx="6" fill="#f8fafc" stroke="#e2e8f0" />
                <text x="{label_x + 85.5}" y="{y + 4}" text-anchor="middle" fill="#475569" font-size="11" font-family="sans-serif">{label}: {measurement:.1f} cm</text>
            </g>''')
        top, floor = landmarks["head_top"][1], landmarks["foot_right"][1]
        guides_svg = f'''<g id="measurement-guides">
            {''.join(guides)}
            <g class="height-indicator">
                <path d="M 126,{top} H 138 M 132,{top} V {floor} M 126,{floor} H 138" fill="none" stroke="#94a3b8" stroke-width="1.4" />
                <text x="112" y="{(top + floor) / 2}" text-anchor="middle" fill="#64748b" font-size="12" font-family="sans-serif" transform="rotate(-90 112 {(top + floor) / 2})">Height: {m.height:.1f} cm</text>
            </g>
        </g>'''
        return render_mannequin_svg(landmarks, m.gender_presentation or "feminine", guides_svg)

    @classmethod
    def get_silhouette(cls, m: BodyMeasurements) -> SilhouetteResponse:
        landmarks = cls.calculate_landmarks(m)
        widths = {
            name: landmarks[f"{name}_right"][0] - landmarks[f"{name}_left"][0]
            for name in ("shoulder", "chest", "waist", "hip")
        }
        return SilhouetteResponse(
            success=True,
            svg=cls.generate_svg(m, landmarks),
            canvas_width=cls.CANVAS_WIDTH,
            canvas_height=cls.CANVAS_HEIGHT,
            landmarks={key: list(point) for key, point in landmarks.items()},
            proportions={
                "shoulder_to_waist_ratio": round(widths["shoulder"] / widths["waist"], 3),
                "chest_to_waist_ratio": round(widths["chest"] / widths["waist"], 3),
                "waist_to_hip_ratio": round(widths["waist"] / widths["hip"], 3),
                "height_to_shoulder_ratio": round(m.height / m.shoulder_width, 2),
            },
        )


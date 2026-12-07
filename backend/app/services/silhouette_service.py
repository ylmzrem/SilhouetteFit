"""Measurement-driven adult proportions and a shared vector body silhouette."""

import math
from typing import Dict, Tuple

from app.models.schemas import BodyMeasurements, SilhouetteResponse
from app.vision.body_geometry import build_body_paths, build_body_details
from app.vision.body_surface import CONTOUR, DETAIL, SHORTS, SHORTS_EDGE, SKIN_SPAN, SKIN_STOPS, torso_tones
from app.vision.torso import PROFILES, ellipse_perimeter, frontal_width


class SilhouetteService:
    """Locate anatomical joints, then draw a rounded outline around them."""

    CANVAS_WIDTH = 800
    CANVAS_HEIGHT = 1000

    @classmethod
    def calculate_landmarks(cls, m: BodyMeasurements) -> Dict[str, Tuple[float, float]]:
        # Fit the full adult into the viewport; height changes relative body widths.
        height = 860.0
        scale = height / m.height
        cx, floor = cls.CANVAS_WIDTH / 2, 950.0
        top = floor - height
        feminine = m.gender_presentation == "feminine"
        profile = PROFILES[m.gender_presentation or "neutral"]
        head_h = height / 7.5
        head_r = head_h * (0.325 if feminine else 0.35)
        chin = top + head_h
        neck_r = head_h * (0.155 if feminine else 0.175)
        shoulder_y = floor - height * profile.shoulder_height
        shoulder_r = m.shoulder_width * scale / 2
        deltoid_offset = height * profile.deltoid_offset

        # ANSUR II compresses soft tissue for chest breadth, so use its aspect
        # ratio as an ellipse prior instead of using the measured breadth directly.
        chest_ratio = 1 / ellipse_perimeter(1.0, profile.chest_depth_ratio)
        chest_r = frontal_width(m.chest_circ, m.chest_width, m.chest_depth, chest_ratio) * scale / 2
        waist_r = frontal_width(m.waist_circ, m.waist_width, m.waist_depth, profile.waist_width_ratio) * scale / 2
        hip_r = frontal_width(m.hip_circ, m.hip_width, m.hip_depth, profile.hip_width_ratio) * scale / 2

        # Bound implausible combinations so a long torso cannot invert the legs.
        torso = min(max((m.torso_length or m.height * 0.31) * scale, height * 0.24), height * 0.38)
        armpit_y = shoulder_y + torso * profile.axilla
        armpit_r = min(chest_r * 0.96, shoulder_r + deltoid_offset * 0.65)
        chest_y = shoulder_y + torso * profile.chest
        waist_y = shoulder_y + torso * profile.waist
        hip_y = shoulder_y + torso
        crotch_y = hip_y + height * 0.065
        ankle_y = floor - height * 0.03
        knee_y = crotch_y + (ankle_y - crotch_y) * 0.51

        # Slight A-pose separates the arms from the torso. Joint distances follow
        # the entered arm length, with enough clearance for broader waist/hips.
        arm = (m.arm_length or m.height * 0.35) * scale
        clearance = max(chest_r, waist_r, hip_r) + height * 0.075
        spread = min(max(height * 0.075, clearance - shoulder_r), arm * 0.80)
        upper_len, lower_len = arm * 0.52, arm * 0.48
        # Set the upper-arm angle from the steepest clearance needed below the shoulder.
        arm_clearance = 26.0
        clearance_slope = max(
            0.0,
            (chest_r + arm_clearance - shoulder_r) / (chest_y - shoulder_y),
            (waist_r + arm_clearance - shoulder_r) / (waist_y - shoulder_y),
            (hip_r + arm_clearance - shoulder_r) / (hip_y - shoulder_y),
        )
        clearance_sine = clearance_slope / math.hypot(clearance_slope, 1.0)
        hand_limit = cx - shoulder_r - 36.0
        upper_dx = min(upper_len * 0.88, hand_limit, max(spread * 0.58, upper_len * clearance_sine))
        lower_dx = min(spread * 0.42, hand_limit - upper_dx)
        elbow_y = shoulder_y + math.sqrt(upper_len ** 2 - upper_dx ** 2)
        wrist_y = elbow_y + math.sqrt(lower_len ** 2 - lower_dx ** 2)
        deltoid_y = shoulder_y + min(deltoid_offset * 0.88, (elbow_y - shoulder_y) * 0.46)
        armpit_y = min(armpit_y, elbow_y - 14.0)

        # Keep leg stance tied to the existing girth estimate. A better hip
        # width refines the trunk outline without moving the knee and ankle out.
        stance_radius = m.hip_circ / 2.78 * scale / 2

        lm = {
            "head_top": (cx, top), "head_center": (cx, top + head_h * 0.48),
            "head_left": (cx - head_r, top + head_h * 0.45),
            "head_right": (cx + head_r, top + head_h * 0.45),
            "chin": (cx, chin), "neck_center": (cx, chin + head_h * 0.18),
            "chest_center": (cx, chest_y), "waist_center": (cx, waist_y),
            "hip_center": (cx, hip_y), "crotch": (cx, crotch_y),
        }
        for side, sign in (("left", -1), ("right", 1)):
            for name, radius, y in (
                ("neck", neck_r, chin + head_h * 0.18),
                ("shoulder", shoulder_r, shoulder_y),
                ("deltoid", shoulder_r + deltoid_offset, deltoid_y),
                ("armpit", armpit_r, armpit_y),
                ("chest", chest_r, chest_y),
                ("waist", waist_r, waist_y), ("hip", hip_r, hip_y),
                ("elbow", shoulder_r + upper_dx, elbow_y),
                ("wrist", shoulder_r + upper_dx + lower_dx, wrist_y),
                ("knee", stance_radius * 0.51, knee_y),
                ("ankle", stance_radius * 0.56, ankle_y),
                ("foot", stance_radius * 0.56, floor),
            ):
                lm[f"{name}_{side}"] = (cx + sign * radius, y)
        return {key: (round(x, 2), round(y, 2)) for key, (x, y) in lm.items()}

    @classmethod
    def generate_svg(cls, m: BodyMeasurements, landmarks: Dict[str, Tuple[float, float]]) -> str:
        paths = build_body_paths(landmarks)
        details = "".join(
            f'<path d="{path.svg()}" />' for path in build_body_details(landmarks)
        )
        skin_stops = "".join(f'<stop offset="{offset}" stop-color="{color}" />' for offset, color in SKIN_STOPS)
        tone_definitions, tone_shapes = [], []
        for index, tone in enumerate(torso_tones(landmarks)):
            x, y = tone.center
            rx, ry = tone.radii
            tone_definitions.append(f'''<radialGradient id="body-tone-{index}">
                <stop offset="0" stop-color="{tone.color}" stop-opacity="{tone.opacity}" />
                <stop offset="1" stop-color="{tone.color}" stop-opacity="0" />
            </radialGradient>''')
            tone_shapes.append(f'<ellipse cx="{x:.2f}" cy="{y:.2f}" rx="{rx:.2f}" ry="{ry:.2f}" fill="url(#body-tone-{index})" />')
        shorts_mask = ""
        shorts_clip = 'clip-path="url(#torso-clip)"'
        if "contact_arms" in paths:
            shorts_mask = f'''<mask id="shorts-mask" maskUnits="userSpaceOnUse" x="0" y="0" width="{cls.CANVAS_WIDTH}" height="{cls.CANVAS_HEIGHT}">
                <path d="{paths['core'].svg()}" fill="white" />
                <path d="{paths['contact_arms'].svg()}" fill="black" />
            </mask>'''
            shorts_clip = 'mask="url(#shorts-mask)"'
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
        return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cls.CANVAS_WIDTH} {cls.CANVAS_HEIGHT}" width="100%" height="100%" id="silhouette-svg" role="img" aria-label="Body silhouette based on your measurements">
            <defs>
                <linearGradient id="body-skin" gradientUnits="userSpaceOnUse" x1="{SKIN_SPAN[0]}" x2="{SKIN_SPAN[1]}" y1="0" y2="0">
                    {skin_stops}
                </linearGradient>
                {''.join(tone_definitions)}
                <clipPath id="body-clip"><path d="{paths['body'].svg()}" clip-rule="evenodd" /></clipPath>
                <clipPath id="torso-clip"><path d="{paths['core'].svg()}" /></clipPath>
                {shorts_mask}
            </defs>
            <ellipse cx="400" cy="957" rx="135" ry="12" fill="#dfe5ec" opacity="0.65" />
            <g id="body-silhouette" fill="url(#body-skin)" stroke="{CONTOUR}" stroke-width="1.15" stroke-linejoin="round">
                <path id="body-contour" d="{paths['body'].svg()}" fill-rule="evenodd" stroke="none" />
                <g clip-path="url(#body-clip)" stroke="none">{''.join(tone_shapes)}</g>
                <path d="{paths['body'].svg()}" fill="none" />
                <path id="head-contour" d="{paths['head'].svg()}" />
                <path d="{paths['shorts'].svg()}" {shorts_clip} fill="{SHORTS}" stroke="{SHORTS_EDGE}" />
                <g fill="none" stroke="{DETAIL}" stroke-width="1.15" stroke-linecap="round" opacity="0.45">{details}</g>
            </g>
            <g id="measurement-guides">
                {''.join(guides)}
                <g class="height-indicator">
                    <path d="M 126,{top} H 138 M 132,{top} V {floor} M 126,{floor} H 138" fill="none" stroke="#94a3b8" stroke-width="1.4" />
                    <text x="112" y="{(top + floor) / 2}" text-anchor="middle" fill="#64748b" font-size="12" font-family="sans-serif" transform="rotate(-90 112 {(top + floor) / 2})">Height: {m.height:.1f} cm</text>
                </g>
            </g>
        </svg>'''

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

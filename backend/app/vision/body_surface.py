"""Lighting anchored to the same joints in the vector preview and the raster body."""

from dataclasses import dataclass

from app.vision.body_geometry import Point, between, infer_gender


SKIN_STOPS = (
    (0.0, "#bfb6a8"),
    (0.35, "#f3efe8"),
    (0.65, "#e4ddd2"),
    (1.0, "#bfb6a8"),
)
CONTOUR = "#9d9385"
DETAIL = "#a89e8f"


@dataclass(frozen=True)
class Tone:
    center: Point
    radii: Point
    color: str
    opacity: float


def torso_tones(landmarks: dict[str, Point], gender_presentation: str | None = None) -> list[Tone]:
    cx, chest_y = landmarks["chest_center"]
    _, waist_y = landmarks["waist_center"]
    _, hip_y = landmarks["hip_center"]
    _, crotch_y = landmarks["crotch"]
    chin_y = landmarks["chin"][1]
    neck_y = landmarks["neck_center"][1]
    unit = (landmarks["foot_right"][1] - landmarks["head_top"][1]) / 860.0
    feminine = infer_gender(landmarks, gender_presentation) == "feminine"
    chest_half = landmarks["chest_right"][0] - cx
    waist_half = landmarks["waist_right"][0] - cx
    hip_half = landmarks["hip_right"][0] - cx
    shoulder_y = landmarks["shoulder_right"][1]
    rib_height = waist_y - chest_y
    tones = [
        # Soft chin/neck shadow and subtle studio highlight on the forehead/cranium.
        Tone((cx, chin_y + 6 * unit), (22 * unit, 16 * unit), "#9e8175", 0.34),
        Tone((cx - 7 * unit, landmarks["head_top"][1] + 34 * unit), (24 * unit, 32 * unit), "#fff6eb", 0.42),
    ]
    for side, direction in (("left", -1), ("right", 1)):
        shoulder = landmarks[f"shoulder_{side}"]
        deltoid = landmarks[f"deltoid_{side}"]
        elbow = landmarks[f"elbow_{side}"]
        wrist = landmarks[f"wrist_{side}"]
        knee = landmarks[f"knee_{side}"]
        ankle = landmarks[f"ankle_{side}"]
        upper = between(shoulder, elbow, 0.46, 0.46)
        forearm = between(elbow, wrist, 0.42, 0.42)
        thigh_mid = (
            (cx + direction * hip_half * 0.54 + knee[0]) * 0.5,
            (crotch_y + knee[1]) * 0.5,
        )
        calf_mid = between(knee, ankle, 0.34, 0.34)
        light = "#fff6eb" if side == "left" else "#f6e6da"
        shade = "#a38277"

        # Torso & bust / pectoral modeling
        if feminine:
            tones.extend([
                Tone((cx + direction * chest_half * 0.44, shoulder_y + (chest_y - shoulder_y) * 0.72),
                     (chest_half * 0.46, (chest_y - shoulder_y) * 0.48), light, 0.58),
                Tone((cx + direction * chest_half * 0.45, chest_y + rib_height * 0.22),
                     (chest_half * 0.52, rib_height * 0.20), shade, 0.28),
            ])
        else:
            tones.extend([
                Tone((cx + direction * chest_half * 0.48, shoulder_y + (chest_y - shoulder_y) * 0.76),
                     (chest_half * 0.60, (chest_y - shoulder_y) * 0.44), light, 0.52),
                Tone((cx + direction * chest_half * 0.48, chest_y + rib_height * 0.16),
                     (chest_half * 0.62, rib_height * 0.18), shade, 0.26),
            ])

        tones.extend([
            # Waist/hip lateral cylindrical roll-off
            Tone((cx + direction * waist_half * 0.92, waist_y + 4 * unit),
                 (waist_half * 0.42, (hip_y - chest_y) * 0.50), shade, 0.32),
            # Deltoid studio highlight and subtle arm volumetric shading
            Tone((deltoid[0] - direction * 8 * unit, deltoid[1] + 18 * unit),
                 (22 * unit, 44 * unit), light, 0.52),
            Tone((upper[0] - direction * 6 * unit, upper[1] + 10 * unit),
                 (16 * unit, max(18.0, (elbow[1] - shoulder_y) * 0.40)), light, 0.34),
            Tone((forearm[0] - direction * 2 * unit, forearm[1]),
                 (14 * unit, max(16.0, (wrist[1] - elbow[1]) * 0.42)), light, 0.44),
            # Thigh, knee, and calf cylindrical studio modeling
            Tone((thigh_mid[0] - direction * 4 * unit, thigh_mid[1] - 6 * unit),
                 (20 * unit, max(24.0, (knee[1] - crotch_y) * 0.45)), light, 0.45),
            Tone((knee[0] - direction * 2 * unit, knee[1] - 4 * unit),
                 (13 * unit, 16 * unit), light, 0.36),
            Tone((calf_mid[0] - direction * 3 * unit, calf_mid[1]),
                 (13 * unit, max(20.0, (ankle[1] - knee[1]) * 0.34)), light, 0.40),
        ])
    return tones

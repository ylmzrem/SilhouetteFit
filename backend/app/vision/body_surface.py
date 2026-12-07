"""Lighting anchored to the same joints in the vector preview and the raster body."""

from dataclasses import dataclass

from app.vision.body_geometry import Point, between


SKIN_STOPS = (
    (0.0, "#bea99e"),
    (0.36, "#e9d8c9"),
    (0.53, "#eddbcc"),
    (1.0, "#baa399"),
)
SKIN_SPAN = (180.0, 620.0)
CONTOUR = "#8c7a72"
SHORTS = "#8696aa"
SHORTS_EDGE = "#718599"
DETAIL = "#9b8074"


@dataclass(frozen=True)
class Tone:
    center: Point
    radii: Point
    color: str
    opacity: float


def torso_tones(landmarks: dict[str, Point]) -> list[Tone]:
    cx, chest_y = landmarks["chest_center"]
    _, waist_y = landmarks["waist_center"]
    _, hip_y = landmarks["hip_center"]
    chest_half = landmarks["chest_right"][0] - cx
    waist_half = landmarks["waist_right"][0] - cx
    shoulder_y = landmarks["shoulder_right"][1]
    rib_height = waist_y - chest_y
    tones = []
    for side, direction in (("left", -1), ("right", 1)):
        shoulder = landmarks[f"shoulder_{side}"]
        deltoid = landmarks[f"deltoid_{side}"]
        elbow = landmarks[f"elbow_{side}"]
        wrist = landmarks[f"wrist_{side}"]
        upper = between(shoulder, elbow, 0.43, 0.43)
        forearm = between(elbow, wrist, 0.38, 0.38)
        light = "#fff5e6" if side == "left" else "#f5e4d8"
        tones.extend([
            Tone((cx + direction * waist_half * 0.93, waist_y + 3),
                 (waist_half * 0.44, (hip_y - chest_y) * 0.53), "#99776e", 0.39),
            Tone((cx + direction * chest_half * 0.49, chest_y + rib_height * 0.19),
                 (chest_half * 0.64, rib_height * 0.22), "#a38379", 0.29),
            Tone((cx + direction * chest_half * 0.47, shoulder_y + (chest_y - shoulder_y) * 0.76),
                 (chest_half * 0.63, (chest_y - shoulder_y) * 0.48), light, 0.59),
            Tone((deltoid[0] - direction * 13, deltoid[1] + 19),
                 (28, 55), light, 0.64),
            Tone((upper[0] - direction * 13, upper[1] + 17),
                 (19, (elbow[1] - shoulder_y) * 0.43), "#96756d", 0.37),
            Tone((forearm[0] - direction * 3, forearm[1]),
                 (17, (wrist[1] - elbow[1]) * 0.45), light, 0.54),
        ])
    return tones

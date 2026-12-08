"""Photo-like shaded human mannequin rendered from the measurement-driven body paths.

The geometry (``build_body_paths``) stays the single source of truth for the outline,
so garments always fit the body. This module only adds realistic volume: an inflated
height-field lighting model, anatomical highlights/shadows that depend on gender and
build, basewear, hair and a softly modelled face.
"""

from typing import Dict, Tuple

import cv2
import numpy as np

from app.vision.body_geometry import BodyPath, build_body_paths, infer_gender

Point = Tuple[float, float]

SKIN = {"feminine": (211, 160, 134), "masculine": (200, 148, 121)}
WEAR = {"feminine": (58, 57, 63), "masculine": (52, 56, 66)}
HAIR = {"feminine": (28, 20, 19), "masculine": (36, 27, 22)}
LIGHT_DIR = np.array([-0.42, -0.50, 0.76], dtype=np.float32)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)


class _Canvas:
    """Helpers that work in 800x1000 landmark coordinates on a supersampled raster."""

    def __init__(self, hh: int, ww: int):
        self.hh, self.ww = hh, ww
        self.sx, self.sy = ww / 800.0, hh / 1000.0
        self.lum = np.zeros((hh, ww), np.float32)       # additive relative lightness
        self.groove = np.zeros((hh, ww), np.uint8)      # thin creases / seams
        self.tint = np.zeros((hh, ww, 3), np.float32)   # additive colour (lips, brows)

    def pts(self, poly) -> np.ndarray:
        return np.rint(np.asarray(poly, float) * [self.sx, self.sy]).astype(np.int32)

    def mask(self, path: BodyPath) -> np.ndarray:
        m = np.zeros((self.hh, self.ww), np.uint8)
        cv2.fillPoly(m, [self.pts(v) for v in path.subpaths()], 255, cv2.LINE_AA)
        return m

    def blob(self, x, y, rx, ry, amount, field=None):
        field = self.lum if field is None else field
        x, y, rx, ry = x * self.sx, y * self.sy, rx * self.sx, ry * self.sy
        x0, x1 = max(0, int(x - 3 * rx)), min(self.ww, int(x + 3 * rx) + 1)
        y0, y1 = max(0, int(y - 3 * ry)), min(self.hh, int(y + 3 * ry) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        u = (np.arange(x0, x1) - x) / rx
        v = (np.arange(y0, y1) - y) / ry
        field[y0:y1, x0:x1] += amount * np.exp(-(u[None, :] ** 2 + v[:, None] ** 2))

    def both(self, x, y, cx, rx, ry, amount):
        self.blob(cx + x, y, rx, ry, amount)
        self.blob(cx - x, y, rx, ry, amount)

    def line(self, pts, thickness=1.2, strength=255):
        cv2.polylines(self.groove, [self.pts(pts)], False, int(strength),
                      max(1, round(thickness * self.sx)), cv2.LINE_AA)

    def curve(self, p0, p1, p2, n=24):
        t = np.linspace(0, 1, n)[:, None]
        return (1 - t) ** 2 * np.asarray(p0) + 2 * (1 - t) * t * np.asarray(p1) + t ** 2 * np.asarray(p2)


def _inflate(mask: np.ndarray, radius: float, ss: float) -> np.ndarray:
    """Dome-like height field: round limbs, wide torso lit like a soft cylinder."""
    d = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    r = radius * ss
    t = np.clip(d / r, 0, 1)
    h = r * np.sqrt(1 - (1 - t) ** 2)
    return cv2.GaussianBlur(h, (0, 0), 4 * ss)


def _diffuse(height: np.ndarray, bump: np.ndarray | None = None) -> np.ndarray:
    if bump is not None:
        height = height + bump
    gy, gx = np.gradient(height)
    n = np.dstack([-gx, -gy, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.clip(n @ LIGHT_DIR, 0, 1)


def _shade(mask: np.ndarray, radius: float, ss: float, lum: np.ndarray, bump_gain: float) -> np.ndarray:
    height = _inflate(mask, radius, ss)
    diffuse = _diffuse(height, lum * bump_gain * ss * 8)
    base = _diffuse(height)
    light = 0.30 + 0.78 * diffuse
    light += 0.10 * (diffuse - base)          # emphasise sculpted anatomy
    light *= np.clip(1 + lum * 0.55, 0.55, 1.35)
    return np.clip(light, 0.18, 1.2)


def _anatomy(c: _Canvas, lm: Dict[str, Point], feminine: bool, paths: Dict[str, BodyPath],
             body_build: float) -> None:
    cx, top = lm["head_top"]
    u = (lm["foot_right"][1] - top) / 860.0
    chin_y = lm["chin"][1]
    neck_y = lm["neck_center"][1]
    shoulder_y = lm["shoulder_right"][1]
    chest_y, waist_y = lm["chest_center"][1], lm["waist_center"][1]
    hip_y, crotch_y = lm["hip_center"][1], lm["crotch"][1]
    chest_h = lm["chest_right"][0] - cx
    waist_h = lm["waist_right"][0] - cx
    hip_h = lm["hip_right"][0] - cx
    torso = hip_y - shoulder_y

    # Neck, throat and clavicles
    c.blob(cx, chin_y + 14 * u, 34 * u, 15 * u, -0.34)
    c.both(21 * u, neck_y - 6 * u, cx, 7 * u, 28 * u, -0.10)
    c.blob(cx, neck_y + 3 * u, 5 * u, 6 * u, -0.10)
    for side in (-1, 1):
        sh = lm["shoulder_right" if side == 1 else "shoulder_left"]
        a = (cx + side * 9 * u, neck_y + 4 * u)
        b = (cx + side * (sh[0] - cx) * 0.55, neck_y + 9 * u)
        d = (sh[0] - side * 18 * u, sh[1] + 3 * u)
        c.line(c.curve(a, b, d), 1.6 * u * 1.2, 120)
        c.blob(cx + side * (sh[0] - cx) * 0.45, neck_y + 13 * u, 28 * u, 5 * u, 0.10)
        # trapezius slope and deltoid caps
        c.blob(cx + side * (sh[0] - cx) * 0.45, shoulder_y - 8 * u, 30 * u, 8 * u, 0.06)
        d_x = lm["deltoid_right" if side == 1 else "deltoid_left"][0]
        c.blob(d_x - side * 8 * u, shoulder_y + 24 * u, 11 * u, 28 * u, 0.12)
        # upper arm / forearm volume, elbow crease
        el = lm["elbow_right" if side == 1 else "elbow_left"]
        wr = lm["wrist_right" if side == 1 else "wrist_left"]
        c.blob(el[0] - side * 3 * u, (shoulder_y + el[1]) / 2 + 10 * u, 8 * u, 38 * u, 0.12 + (0.05 if not feminine else 0))
        c.blob(el[0], el[1] + 3 * u, 12 * u, 4 * u, -0.12)
        c.blob(el[0] * 0.7 + wr[0] * 0.3, (el[1] + wr[1]) / 2 - 10 * u, 7 * u, 28 * u, 0.09)
        # armpit
        ar = lm["armpit_right" if side == 1 else "armpit_left"]
        c.blob(ar[0] - side * 2 * u, ar[1] + 4 * u, 8 * u, 16 * u, -0.28)
        # legs
        kn = lm["knee_right" if side == 1 else "knee_left"]
        an = lm["ankle_right" if side == 1 else "ankle_left"]
        c.blob(cx + side * (hip_h * 0.62), (crotch_y + kn[1]) / 2 - 15 * u, 20 * u, 62 * u, 0.15)
        c.blob(cx + side * 6 * u, crotch_y + 45 * u, 7 * u, 60 * u, -0.26)   # inner-thigh gap
        c.blob(kn[0], kn[1] + 1 * u, 11 * u, 9 * u, 0.12)
        c.blob(kn[0], kn[1] - 14 * u, 11 * u, 6 * u, -0.07)
        c.line(c.curve((kn[0] - 7 * u, kn[1] - 2 * u), (kn[0], kn[1] + 6 * u), (kn[0] + 7 * u, kn[1] - 2 * u)), 1.2 * u, 70)
        c.blob(kn[0] + side * 4 * u, kn[1] + (an[1] - kn[1]) * 0.3, 9 * u, 34 * u, 0.12)
        c.blob(an[0], an[1] - 4 * u, 9 * u, 8 * u, -0.07)

    # Torso: ribcage, waist and hips
    c.both(waist_h * 0.98, waist_y, cx, 12 * u, 38 * u, -0.20)          # waist sides
    c.both(hip_h * 0.9, hip_y + 8 * u, cx, 12 * u, 36 * u, 0.08)
    c.blob(cx, waist_y + (hip_y - waist_y) * 0.2, 2.6 * u, 3.4 * u, -0.30)  # navel
    c.line([(cx, neck_y + 18 * u), (cx, (chest_y + waist_y) / 2)], 1.0 * u, 55)

    if feminine:
        bust_x = chest_h * 0.42
        for s in (-1, 1):
            c.blob(cx + s * bust_x, chest_y - 2 * u, 20 * u, 17 * u, 0.20)      # breast volume
            c.blob(cx + s * bust_x * 0.9, chest_y - 10 * u, 9 * u, 7 * u, 0.12)  # highlight
            c.blob(cx + s * bust_x, chest_y + 17 * u, 23 * u, 7 * u, -0.34)      # under-bust shadow
            c.blob(cx + s * bust_x * 1.55, chest_y + 4 * u, 8 * u, 24 * u, -0.10)
        c.blob(cx, chest_y + 2 * u, 5 * u, 15 * u, -0.22)                    # cleavage
        c.blob(cx, (waist_y + hip_y) / 2, 20 * u, 30 * u, 0.04)
    else:
        for s in (-1, 1):
            c.blob(cx + s * chest_h * 0.42, chest_y - 8 * u, 24 * u, 16 * u, 0.16)    # pectorals
            c.blob(cx + s * chest_h * 0.42, chest_y + 10 * u, 28 * u, 6 * u, -0.30)   # pec underside
            c.blob(cx + s * chest_h * 0.88, chest_y + 28 * u, 7 * u, 36 * u, -0.10)
        c.blob(cx, chest_y - 4 * u, 4 * u, 18 * u, -0.14)
        # abdominal definition, fades with a heavier build
        tone = float(np.clip(1.25 - body_build, 0, 1))
        if tone > 0.05:
            for k in range(3):
                y = chest_y + 28 * u + k * 21 * u
                c.both(8.5 * u, y, cx, 8 * u, 7.5 * u, 0.09 * tone)
                c.line([(cx - 17 * u, y + 11 * u), (cx, y + 13 * u), (cx + 17 * u, y + 11 * u)], 0.9 * u, 40 * tone)
            c.line([(cx, chest_y + 14 * u), (cx, waist_y + (hip_y - waist_y) * 0.4)], 0.9 * u, 55 * tone)
    # Overall chest-to-hip roundness (belly / hips on heavier builds)
    c.blob(cx - chest_h * 0.2, (chest_y + waist_y) / 2, chest_h * 0.7, torso * 0.25, 0.04)


def _wear_masks(c: _Canvas, lm: Dict[str, Point], paths: Dict[str, BodyPath], feminine: bool,
                body_mask: np.ndarray) -> np.ndarray:
    cx, top = lm["head_top"]
    u = (lm["foot_right"][1] - top) / 860.0
    chest_y = lm["chest_center"][1]
    chest_h = lm["chest_right"][0] - cx
    crotch_y = lm["crotch"][1]
    X = (np.arange(c.ww, dtype=np.float32)[None, :] / c.sx - cx)
    Y = (np.arange(c.hh, dtype=np.float32)[:, None] / c.sy)
    shorts = c.mask(paths["shorts"]).astype(np.float32) / 255
    wear = np.zeros((c.hh, c.ww), np.float32)
    if feminine:
        limit = crotch_y + 9 * u - 0.62 * np.maximum(np.abs(X) - 10 * u, 0)
        wear = shorts * (Y < limit)
        y1, y2 = chest_y - 25 * u, chest_y + 17 * u
        band = ((Y > y1 + 3 * u * (np.abs(X) / max(chest_h, 1)) ** 2) & (Y < y2) &
                (np.abs(X) < chest_h * 0.93)).astype(np.float32)
        wear = np.maximum(wear, band)
    else:
        wear = shorts
    wear = cv2.GaussianBlur(wear, (0, 0), 0.7 * c.sx)
    return np.minimum(wear, body_mask.astype(np.float32) / 255)


def _hair(c: _Canvas, lm: Dict[str, Point], feminine: bool) -> Tuple[np.ndarray, np.ndarray]:
    cx, top = lm["head_top"]
    chin_y = lm["chin"][1]
    head_h = chin_y - top
    head_r = lm["head_right"][0] - cx
    u = (lm["foot_right"][1] - top) / 860.0
    shoulder_y = lm["shoulder_right"][1]
    mask = np.zeros((c.hh, c.ww), np.uint8)
    cap = []
    if feminine:
        # Crown + long loose waves falling over both shoulders
        for s in (1, -1):
            outer = [(cx + s * head_r * 1.12, top + head_h * 0.30),
                     (cx + s * head_r * 1.28, top + head_h * 0.60),
                     (cx + s * head_r * 1.46, chin_y + 18 * u),
                     (cx + s * head_r * 1.80, shoulder_y + 14 * u),
                     (cx + s * head_r * 1.95, shoulder_y + 80 * u),
                     (cx + s * head_r * 1.55, shoulder_y + 118 * u),
                     (cx + s * head_r * 1.05, shoulder_y + 70 * u),
                     (cx + s * head_r * 0.92, chin_y + 12 * u),
                     (cx + s * head_r * 0.90, top + head_h * 0.50)]
            cap.append((s, outer))
        crown = np.array([(cx + head_r * 1.12 * np.cos(a), top + head_h * 0.47 - head_h * 0.52 * np.sin(a))
                          for a in np.linspace(0, np.pi, 40)])
        cv2.fillPoly(mask, [c.pts(crown)], 255, cv2.LINE_AA)
        for s, outer in cap:
            cv2.fillPoly(mask, [c.pts(outer)], 255, cv2.LINE_AA)
        face_open = [(cx - head_r * 0.86, top + head_h * 0.42), (cx - head_r * 0.80, top + head_h * 0.27),
                     (cx - head_r * 0.52, top + head_h * 0.16), (cx - head_r * 0.18, top + head_h * 0.115),
                     (cx, top + head_h * 0.11), (cx + head_r * 0.18, top + head_h * 0.115),
                     (cx + head_r * 0.52, top + head_h * 0.16), (cx + head_r * 0.80, top + head_h * 0.27),
                     (cx + head_r * 0.86, top + head_h * 0.42), (cx + head_r * 0.90, top + head_h * 0.72),
                     (cx + head_r * 0.60, top + head_h * 0.90), (cx, chin_y + 6 * u),
                     (cx - head_r * 0.60, top + head_h * 0.90), (cx - head_r * 0.90, top + head_h * 0.72)]
        carve = np.zeros_like(mask)
        cv2.fillPoly(carve, [c.pts(face_open)], 255, cv2.LINE_AA)
        carve = cv2.GaussianBlur(carve, (0, 0), 1.6 * c.sx)
        mask = np.where(carve > 128, 0, mask).astype(np.uint8)
        radius = 22
    else:
        # Short cut: cap over the cranium with a natural hairline
        shape = [(cx - head_r * 1.04, top + head_h * 0.40), (cx - head_r * 1.06, top + head_h * 0.22),
                 (cx - head_r * 0.80, top + head_h * 0.04), (cx, top - head_h * 0.025),
                 (cx + head_r * 0.80, top + head_h * 0.04), (cx + head_r * 1.06, top + head_h * 0.22),
                 (cx + head_r * 1.04, top + head_h * 0.40), (cx + head_r * 0.90, top + head_h * 0.31),
                 (cx + head_r * 0.62, top + head_h * 0.19), (cx + head_r * 0.2, top + head_h * 0.15),
                 (cx - head_r * 0.2, top + head_h * 0.16), (cx - head_r * 0.62, top + head_h * 0.19),
                 (cx - head_r * 0.90, top + head_h * 0.31)]
        cv2.fillPoly(mask, [c.pts(shape)], 255, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.0 * c.sx)
        mask = np.where(mask > 110, 255, 0).astype(np.uint8)
        radius = 14
    # strand texture
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((c.hh // 4 + 1, c.ww // 4 + 1)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.0)
    noise = cv2.resize(noise, (c.ww, c.hh), interpolation=cv2.INTER_LINEAR)
    streak = cv2.GaussianBlur(noise, (0, 0), sigmaX=1.2 * c.sx, sigmaY=9 * c.sy)
    return mask, streak / (np.abs(streak).max() + 1e-6) * 0.5 + 0.0 * radius


def _face(c: _Canvas, lm: Dict[str, Point], feminine: bool, head_mask: np.ndarray) -> np.ndarray:
    cx, top = lm["head_top"]
    chin = lm["chin"][1]
    h = chin - top
    r = lm["head_right"][0] - cx
    lum = np.zeros((c.hh, c.ww), np.float32)
    tint = np.zeros((c.hh, c.ww, 3), np.float32)
    brow_y, eye_y, nose_y, lip_y = top + h * 0.42, top + h * 0.47, top + h * 0.60, top + h * 0.755
    for s in (-1, 1):
        c.blob(cx + s * r * 0.40, eye_y, r * 0.21, h * 0.022, -0.34, lum)       # eye sockets / lashes
        c.blob(cx + s * r * 0.40, eye_y - h * 0.035, r * 0.28, h * 0.02, -0.12, lum)
        c.blob(cx + s * r * 0.41, brow_y, r * 0.25, h * 0.012, -0.42 if not feminine else -0.36, lum)
        c.blob(cx + s * r * 0.40, eye_y + h * 0.045, r * 0.2, h * 0.016, -0.06, lum)
        c.blob(cx + s * r * 0.17, nose_y + h * 0.01, r * 0.07, h * 0.018, -0.20, lum)  # nostril
        c.blob(cx + s * r * 0.15, nose_y - h * 0.08, r * 0.08, h * 0.06, -0.08, lum)    # nose side
        c.blob(cx + s * r * 0.54, top + h * 0.66, r * 0.16, h * 0.10, 0.04, lum)        # cheek
    c.blob(cx, nose_y - h * 0.05, r * 0.07, h * 0.07, 0.08, lum)                         # nose bridge light
    c.blob(cx, nose_y + h * 0.045, r * 0.17, h * 0.012, -0.22, lum)                      # under nose
    c.blob(cx, lip_y - h * 0.008, r * 0.23, h * 0.009, -0.30, lum)                       # mouth line
    c.blob(cx, lip_y + h * 0.020, r * 0.16, h * 0.012, -0.06, lum)
    c.blob(cx, lip_y + h * 0.065, r * 0.18, h * 0.014, -0.10, lum)                       # chin crease
    lip = np.zeros((c.hh, c.ww), np.float32)
    c.blob(cx, lip_y + 0.002 * h, r * 0.22, h * 0.017, 1.0, lip)
    colour = np.array([-26, -52, -46] if feminine else [-14, -34, -30], np.float32)
    tint += lip[..., None] * colour
    c.blob(cx, lip_y + 0.002 * h, r * 0.22, h * 0.017, 0, lum)
    return np.dstack([lum, tint[..., 0], tint[..., 1], tint[..., 2]])


def render_realistic_body(
    landmarks: Dict[str, Point],
    canvas_shape: Tuple[int, int] = (1000, 800),
    gender_presentation: str | None = None,
) -> np.ndarray:
    """Return an RGBA uint8 array (canvas_shape = (h, w)) of the shaded mannequin."""
    h, w = canvas_shape
    ss = 2
    hh, ww = h * ss, w * ss
    gender = infer_gender(landmarks, gender_presentation)
    feminine = gender == "feminine"
    key = "feminine" if feminine else "masculine"
    c = _Canvas(hh, ww)
    paths = build_body_paths(landmarks, gender)
    cx, top = landmarks["head_top"]
    u = (landmarks["foot_right"][1] - top) / 860.0
    unit_px = ss * c.sx

    chest_h = landmarks["chest_right"][0] - cx
    build = float(np.clip(chest_h / (49.0 * u), 0.7, 1.7))

    body_mask = c.mask(paths["body"])
    head_mask = c.mask(paths["head"])
    _anatomy(c, landmarks, feminine, paths, build)
    face = _face(c, landmarks, feminine, head_mask)

    # --- body shading
    lum = c.lum
    groove = cv2.GaussianBlur(c.groove.astype(np.float32) / 255, (0, 0), 1.6 * c.sx)
    body_lum = lum - groove * 0.45
    light = _shade(body_mask, 95 * u, c.sx, body_lum, 0.9)
    skin = np.array(SKIN[key], np.float32)
    rgb = np.empty((hh, ww, 3), np.float32)
    rgb[:] = skin

    wear = _wear_masks(c, landmarks, paths, feminine, body_mask)[..., None]
    wear_rgb = np.array(WEAR[key], np.float32)
    rgb = rgb * (1 - wear) + wear_rgb * wear

    # skin: warm bounce light in shadows, subtle sheen; wear: soft sheen only
    shade3 = light[..., None]
    shadow_warm = np.array([1.0, 0.82, 0.78], np.float32)
    lit = rgb * (shade3 + (1 - shade3) * 0 )
    lit = lit * (1 + (1 - np.clip(shade3, 0, 1)) * (shadow_warm - 1) * (1 - wear))
    spec = (np.clip(light - 0.86, 0, 1) ** 2 * 120)[..., None] * (1 - 0.6 * wear)
    lit = lit + spec
    # darker, redder contour just inside the silhouette edge
    d = cv2.distanceTransform((body_mask > 127).astype(np.uint8), cv2.DIST_L2, 3)
    rim = np.clip(1 - d / (2.8 * ss), 0, 1)[..., None] * 0.30
    lit = lit * (1 - rim) + np.array([120, 76, 62], np.float32) * rim * (1 - wear * 0.7)
    # wear band edges
    wedge = np.abs(cv2.GaussianBlur(wear[..., 0], (0, 0), 1.4 * ss) - wear[..., 0])[..., None]
    lit = lit * (1 - wedge * 1.6) + 0 * wedge

    # --- head: own dome so the face reads as a rounded form
    head_r_px = (landmarks["head_right"][0] - cx)
    head_lum = face[..., 0] + 0.0
    head_light = _shade(head_mask, head_r_px * 1.0, c.sx, head_lum, 0.8)
    head_rgb = skin * head_light[..., None]
    head_rgb = head_rgb + face[..., 1:4] * head_light[..., None]
    hd = cv2.distanceTransform((head_mask > 127).astype(np.uint8), cv2.DIST_L2, 3)
    hrim = np.clip(1 - hd / (2.2 * ss), 0, 1)[..., None] * 0.28
    head_rgb = head_rgb * (1 - hrim) + np.array([120, 76, 62], np.float32) * hrim

    out_rgb = lit
    hm = (head_mask.astype(np.float32) / 255)[..., None]
    out_rgb = out_rgb * (1 - hm) + head_rgb * hm
    alpha = np.maximum(body_mask, head_mask).astype(np.float32) / 255

    # --- hair on top
    hair_mask, streak = _hair(c, landmarks, feminine)
    hair_mask = cv2.GaussianBlur(hair_mask, (0, 0), 0.8 * ss)
    hair_light = _shade(hair_mask, (22 if feminine else 12) * u * 2.2, c.sx, streak, 0.5)
    hair_base = np.array(HAIR[key], np.float32)
    hair_rgb = hair_base * (0.55 + 0.9 * hair_light[..., None]) * (1 + streak[..., None] * 0.6)
    hair_rgb = hair_rgb + (np.clip(hair_light - 0.75, 0, 1) ** 2 * 120)[..., None] * np.array([1, 0.95, 0.9], np.float32)
    ha = (hair_mask.astype(np.float32) / 255)[..., None]
    out_rgb = out_rgb * (1 - ha) + hair_rgb * ha
    alpha = np.maximum(alpha, ha[..., 0])

    result = np.zeros((hh, ww, 4), np.uint8)
    result[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    result[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return result




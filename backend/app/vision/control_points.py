"""
SilhouetteFit - Control Point Mapping and Template Engine
Establishes geometric alignment between source control points on garments
and anatomical target landmarks on the user silhouette.

Target positions come from the selected size's real dimensions (cm): girth ease
widens the garment, lengths move hems and cuffs, and free design proportions such
as skirt flare or trouser leg width are carried over from the garment image.
"""

from typing import Dict, List, Tuple
import numpy as np
import cv2

from app.vision.body_geometry import limb_radii
from app.vision.fit import garment_family

Point = Tuple[float, float]

TOP_KEYS = [
    "collar_center", "collar_left", "collar_right",
    "shoulder_left", "shoulder_right", "armpit_left", "armpit_right", "chest_center",
    "waist_left", "waist_right", "hem_left", "hem_right", "hem_center",
    "sleeve_left_end", "sleeve_right_end",
]
DRESS_KEYS = TOP_KEYS[:10] + ["hip_left", "hip_right", "hem_left", "hem_right", "hem_center"]
V_NECK_KEYS = ("collar_left", "collar_left_mid", "collar_center", "collar_right_mid", "collar_right")
PANTS_KEYS = [
    "waist_left", "waist_right", "waist_center", "hip_left", "hip_right", "crotch",
    "knee_left_outer", "knee_left_inner", "knee_right_outer", "knee_right_inner",
    "hem_left_outer", "hem_left_inner", "hem_right_outer", "hem_right_inner",
]
SKIRT_KEYS = ["waist_left", "waist_right", "waist_center", "hip_left", "hip_right",
              "hem_left", "hem_right", "hem_center"]
KEYS_BY_FAMILY = {"top": TOP_KEYS, "dress": DRESS_KEYS, "pants": PANTS_KEYS, "skirt": SKIRT_KEYS}
# Kept for callers that only deal with upper-body garments.
LANDMARK_KEYS = TOP_KEYS

FABRIC_PX = 1.5  # Fabric thickness keeps even tight garments just outside the skin.
DRAPE_DIVISOR = 2.4  # Excess girth hangs flatter than the body's elliptical section.
ZONE_ELLIPSE_DIVISOR = {
    "chest": 2.75,  # Göğüs kesiti daha derin olduğu için yatay genişleme oranı daha düşüktür
    "waist": 2.40,  # Bel kesiti daha yassıdır
    "hip": 2.70,    # Kalça kesiti eliptik derinliğe sahiptir
}


def _body_half_at(lm: Dict[str, Point], y: float) -> float:
    """Half-width of the body outline (centre to outer edge) at canvas height y."""
    cx = lm["head_top"][0]
    radii = limb_radii(lm)
    knee_x, knee_y = lm["knee_right"]
    ankle_x, ankle_y = lm["ankle_right"]
    ys = [lm["chest_right"][1], lm["waist_right"][1], lm["hip_right"][1], lm["crotch"][1], knee_y, ankle_y]
    halves = [lm["chest_right"][0] - cx, lm["waist_right"][0] - cx, lm["hip_right"][0] - cx,
              (lm["hip_right"][0] - cx) * 0.97, knee_x - cx + radii["knee"], ankle_x - cx + radii["ankle"]]
    return float(np.interp(y, ys, halves))


def _arm_point(lm: Dict[str, Point], side: str, fraction: float) -> Point:
    """Point at `fraction` of the arm's length from shoulder to wrist (beyond 1 continues past it)."""
    sign = -1 if side == "left" else 1
    radii = limb_radii(lm)
    shoulder = np.array(lm[f"shoulder_{side}"]) + [-sign * radii["upper"] * 0.4, radii["upper"] * 0.6]
    elbow, wrist = np.array(lm[f"elbow_{side}"]), np.array(lm[f"wrist_{side}"])
    fraction = float(np.clip(fraction, 0.08, 1.1))
    if fraction <= 0.54:
        point = shoulder + (elbow - shoulder) * fraction / 0.54
    else:
        point = elbow + (wrist - elbow) * (fraction - 0.54) / 0.46
    return float(point[0]), float(point[1])


def _width(points: Dict[str, List[float]], left: str, right: str) -> float:
    return abs(points[right][0] - points[left][0])


def _upper_body_targets(lm, dims, body, grow, src) -> Dict[str, Point]:
    """Collar, shoulders, armholes, chest and waist shared by tops and dresses."""
    cx, s = lm["head_top"][0], body["scale"]
    shoulder_cm = max(dims.get("shoulder", body["shoulder"]), body["shoulder"])
    shoulder_half = shoulder_cm / 2 * s + FABRIC_PX
    drop = max(0.0, dims.get("shoulder", body["shoulder"]) - body["shoulder"]) / 2 * s * 0.35
    chest_half = grow(lm["chest_right"][0] - cx, "chest")
    armpit_half = max(lm["armpit_right"][0] - cx + 4.0, chest_half * 0.97)
    waist_half = grow(lm["waist_right"][0] - cx, "waist")
    if "sleeve_left_end" not in src and {"shoulder_left", "armpit_left"} <= src.keys():
        # Sleeveless: keep the design's strap width relative to the armholes.
        strap_ratio = _width(src, "shoulder_left", "shoulder_right") / max(_width(src, "armpit_left", "armpit_right"), 1.0)
        shoulder_half = min(shoulder_half, armpit_half * strap_ratio)
    shoulder_y, armpit_y = lm["shoulder_right"][1] + drop, lm["armpit_right"][1] + 5.0 + drop * 0.5
    waist_y = lm["waist_right"][1]
    targets = {
        "collar_center": (cx, lm["neck_center"][1] + 4.0),
        "collar_left": (lm["neck_left"][0] - 2.0, lm["neck_left"][1] + 2.0),
        "collar_right": (lm["neck_right"][0] + 2.0, lm["neck_right"][1] + 2.0),
        "chest_center": (cx, lm["chest_center"][1]),
    }
    for side, sign in (("left", -1), ("right", 1)):
        targets[f"shoulder_{side}"] = (cx + sign * shoulder_half, shoulder_y)
        targets[f"armpit_{side}"] = (cx + sign * armpit_half, armpit_y)
        targets[f"waist_{side}"] = (cx + sign * waist_half, waist_y)
        if "sleeve" in dims and f"sleeve_{side}_end" in src:
            x, y = _arm_point(lm, side, dims["sleeve"] / body["arm"])
            targets[f"sleeve_{side}_end"] = (x + sign * 2.0, y)
    return targets


def _preserve_v_neck(src: Dict[str, List[float]], targets: Dict[str, Point]) -> None:
    """Carry the neckline to the shoulders with one scale for both axes."""
    source = np.asarray([src[key] for key in ("shoulder_left", "shoulder_right")])
    dest = np.asarray([targets[key] for key in ("shoulder_left", "shoulder_right")])
    source_center, dest_center = source.mean(axis=0), dest.mean(axis=0)
    source_span = max(float(source[1, 0] - source[0, 0]), 1.0)
    scale = (dest[1, 0] - dest[0, 0]) / source_span
    depth = src["collar_center"][1] - source_center[1]
    scale = min(scale, max(0.0, targets["waist_left"][1] - dest_center[1] - 12) / max(depth, 1.0))
    for key in V_NECK_KEYS:
        x, y = dest_center + (np.asarray(src[key]) - source_center) * scale
        targets[key] = (float(x), float(y))

    # Keep the central fabric anchor below even a deep opening.
    x, y = targets["chest_center"]
    targets["chest_center"] = (x, max(y, targets["collar_center"][1] + 7))


def build_garment_targets(
    garment_src_points: Dict[str, List[float]],
    silhouette_landmarks: Dict[str, Point],
    garment_category: str,
    garment_dims: Dict[str, float],
    body: Dict[str, float],
) -> Dict[str, Point]:
    """
    Where each garment control point lands on the silhouette (800x1000 canvas).

    :param garment_dims: Selected size in cm (girths, shoulder, sleeve, length)
    :param body: Body sizes in cm plus the canvas `scale` (px per cm), from fit.body_dimensions
    """
    lm, src, dims = silhouette_landmarks, garment_src_points, garment_dims
    family = garment_family(garment_category)
    cx, s = lm["head_top"][0], body["scale"]
    neck_y, floor_y = lm["neck_left"][1], lm["foot_right"][1]
    waist_y, hip_y, crotch_y = lm["waist_center"][1], lm["hip_center"][1], lm["crotch"][1]
    knee_y = lm["knee_right"][1]

    def grow(body_half: float, zone: str) -> float:
        """Worn half-width: the body plus any excess girth draping outward."""
        excess = max(0.0, dims.get(zone, body[zone]) - body[zone])
        divisor = ZONE_ELLIPSE_DIVISOR.get(zone, DRAPE_DIVISOR)
        return body_half + excess / divisor * s / 2 + FABRIC_PX

    targets: Dict[str, Point] = {}
    if family in ("top", "dress"):
        targets.update(_upper_body_targets(lm, dims, body, grow, src))
        if family == "top":
            hem_y = float(np.clip(neck_y + dims["length"] * s, waist_y + 30, knee_y - 20))
            hem_half = grow(_body_half_at(lm, hem_y), "hip") + 1.0
        else:
            if set(V_NECK_KEYS) <= src.keys():
                _preserve_v_neck(src, targets)
            hip_half = grow(lm["hip_right"][0] - cx, "hip")
            targets["hip_left"], targets["hip_right"] = (cx - hip_half, hip_y), (cx + hip_half, hip_y)
            hem_y = float(np.clip(neck_y + dims["length"] * s, crotch_y + 20, floor_y - 30))
            flare = _width(src, "hem_left", "hem_right") / max(_width(src, "hip_left", "hip_right"), 1.0)
            hem_half = max(_body_half_at(lm, hem_y) + 4.0, hip_half * flare)
        targets["hem_left"], targets["hem_right"] = (cx - hem_half, hem_y), (cx + hem_half, hem_y)
        targets["hem_center"] = (cx, hem_y + 4.0)

    elif family == "skirt":
        band_y = waist_y + (hip_y - waist_y) * 0.1
        waist_half = grow(_body_half_at(lm, band_y), "waist")
        hip_half = max(grow(lm["hip_right"][0] - cx, "hip"), waist_half)
        hem_y = float(np.clip(band_y + dims["length"] * s, hip_y + 30, floor_y - 30))
        flare = _width(src, "hem_left", "hem_right") / max(_width(src, "hip_left", "hip_right"), 1.0)
        hem_half = max(_body_half_at(lm, hem_y) + 4.0, hip_half * flare)
        targets.update({
            "waist_center": (cx, band_y + 2.0), "hem_center": (cx, hem_y + 4.0),
            "waist_left": (cx - waist_half, band_y), "waist_right": (cx + waist_half, band_y),
            "hip_left": (cx - hip_half, hip_y), "hip_right": (cx + hip_half, hip_y),
            "hem_left": (cx - hem_half, hem_y), "hem_right": (cx + hem_half, hem_y),
        })

    elif family == "pants":
        radii = limb_radii(lm)
        rise_y = waist_y + (hip_y - waist_y) * 0.25
        waist_half = grow(_body_half_at(lm, rise_y), "waist")
        hip_excess = max(0.0, dims.get("hip", body["hip"]) - body["hip"])
        hip_half = max(grow(lm["hip_right"][0] - cx, "hip"), waist_half)
        leg_ease = 3.0 + hip_excess / DRAPE_DIVISOR * s / 2 * 0.6
        knee_half = radii["knee"] + leg_ease
        leg_px = lm["ankle_right"][1] - crotch_y
        hem_y = float(np.clip(crotch_y + dims["length"] / body["inseam"] * leg_px, crotch_y + 25, floor_y - 3))
        src_knee = _width(src, "knee_left_outer", "knee_left_inner")
        src_hem = _width(src, "hem_left_outer", "hem_left_inner")
        targets.update({
            "waist_center": (cx, rise_y + 2.0),
            "waist_left": (cx - waist_half, rise_y), "waist_right": (cx + waist_half, rise_y),
            "hip_left": (cx - hip_half, hip_y), "hip_right": (cx + hip_half, hip_y),
            "crotch": (cx, crotch_y + 5.0 + hip_excess * 0.12 * s),
        })
        for side, sign in (("left", -1), ("right", 1)):
            knee_x = lm[f"knee_{side}"][0]
            ankle_x = lm[f"ankle_{side}"][0]
            t = float(np.clip((hem_y - knee_y) / max(lm["ankle_right"][1] - knee_y, 1.0), 0.0, 1.0))
            leg_x = knee_x + (ankle_x - knee_x) * t
            taper = radii["knee"] + (radii["ankle"] - radii["knee"]) * t + leg_ease
            hem_half = max(taper, knee_half * src_hem / max(src_knee, 1.0))
            for name, x_center, half, y in (("knee", knee_x, knee_half, knee_y), ("hem", leg_x, hem_half, hem_y)):
                inner_x = x_center - sign * half
                inner_x = cx + sign * max(sign * (inner_x - cx), 2.0)  # never cross the centreline
                targets[f"{name}_{side}_outer"] = (x_center + sign * half, y)
                targets[f"{name}_{side}_inner"] = (inner_x, y)
    return targets


def map_garment_to_silhouette_targets(
    garment_src_points: Dict[str, List[float]],
    silhouette_landmarks: Dict[str, Point],
    garment_category: str,
    garment_dims: Dict[str, float],
    body: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Point]]:
    """
    Pairs garment source control points with their silhouette targets.

    :return: (src_points_array, dst_points_array, target_map); arrays are of shape (N, 2)
    """
    target_map = build_garment_targets(
        garment_src_points, silhouette_landmarks, garment_category, garment_dims, body)
    keys = [key for key in garment_src_points if key in target_map]
    if len(keys) < 3:
        raise ValueError(
            f"Insufficient matching control points found between garment and silhouette (minimum 3, found: {len(keys)})."
        )
    src = np.array([garment_src_points[k] for k in keys], dtype=np.float64)
    dst = np.array([target_map[k] for k in keys], dtype=np.float64)
    return src, dst, target_map


def garment_mask(img_rgba: np.ndarray) -> np.ndarray:
    """Binary garment mask from alpha, or from a plain background when the image is opaque."""
    alpha = img_rgba[:, :, 3]
    if np.all(alpha == 255):
        gray = cv2.cvtColor(img_rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
        border_val = (int(gray[0, 0]) + int(gray[0, -1]) + int(gray[-1, 0]) + int(gray[-1, -1])) / 4.0
        if border_val > 220:
            _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        else:
            _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        return mask
    return (alpha > 20).astype(np.uint8) * 255


def _row_runs(mask: np.ndarray, y: float) -> List[Tuple[int, int]]:
    """Filled [start, end] column runs on a mask row."""
    row = mask[int(np.clip(round(y), 0, mask.shape[0] - 1))] > 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a > 2]


def _row_extent(mask: np.ndarray, y: float, fallback: Tuple[float, float]) -> Tuple[float, float]:
    runs = _row_runs(mask, y)
    return (float(runs[0][0]), float(runs[-1][1])) if runs else fallback


def _lower_body_points(mask: np.ndarray, bbox: Tuple[int, int, int, int], category: str) -> Dict[str, List[float]]:
    """Measure waistband, hips, crotch and leg openings row by row on the garment mask."""
    x, y, bw, bh = bbox
    cx, bottom = x + bw / 2.0, y + bh - 1
    full = (float(x), float(x + bw - 1))
    r = lambda v: round(float(v), 1)  # noqa: E731
    band_y = y + bh * 0.03
    wl, wr = _row_extent(mask, band_y, full)
    points = {"waist_left": [r(wl), r(band_y)], "waist_right": [r(wr), r(band_y)],
              "waist_center": [r(cx), r(band_y + 2)]}

    if garment_family(category) == "skirt":
        hip_y, hem_y = y + bh * 0.25, y + bh * 0.97
        (hl, hr), (el, er) = _row_extent(mask, hip_y, full), _row_extent(mask, hem_y, full)
        points.update({"hip_left": [r(hl), r(hip_y)], "hip_right": [r(hr), r(hip_y)],
                       "hem_left": [r(el), r(hem_y)], "hem_right": [r(er), r(hem_y)],
                       "hem_center": [r(cx), r(bottom)]})
        return points

    # Crotch: first row (below the waistband) whose centre column is empty.
    centre = mask[:, int(cx)] > 0
    rows = np.arange(int(y + bh * 0.12), int(bottom))
    gaps = rows[~centre[rows]] if rows.size else rows
    crotch_y = float(gaps[0]) if gaps.size else y + bh * 0.3
    hip_y = y + (crotch_y - y) * 0.6
    hl, hr = _row_extent(mask, hip_y, full)
    points.update({"hip_left": [r(hl), r(hip_y)], "hip_right": [r(hr), r(hip_y)],
                   "crotch": [r(cx), r(crotch_y)]})
    for name, row_y in (("knee", crotch_y + (bottom - crotch_y) * 0.48), ("hem", bottom - bh * 0.02)):
        runs = _row_runs(mask, row_y)
        left = [run for run in runs if (run[0] + run[1]) / 2 < cx]
        right = [run for run in runs if (run[0] + run[1]) / 2 >= cx]
        lo, li = (left[0][0], left[-1][1]) if left else (x, cx - bw * 0.05)
        ri, ro = (right[0][0], right[-1][1]) if right else (cx + bw * 0.05, x + bw - 1)
        points.update({
            f"{name}_left_outer": [r(lo), r(row_y)], f"{name}_left_inner": [r(li), r(row_y)],
            f"{name}_right_inner": [r(ri), r(row_y)], f"{name}_right_outer": [r(ro), r(row_y)],
        })
    return points


def _v_neck_points(mask: np.ndarray, y: int, height: int, shoulder_left: float,
                   shoulder_right: float) -> Dict[str, List[float]]:
    """Trace the upper garment edge and accept a notch with two straight wings."""
    left = max(0, round(shoulder_left))
    right = min(mask.shape[1] - 1, round(shoulder_right))
    span = right - left
    if span < 20:
        return {}
    top_panel = mask[y:y + max(1, round(height * 0.26)), left:right + 1] > 0
    top = np.where(top_panel.any(axis=0), top_panel.argmax(axis=0), height).astype(np.float32)
    top = cv2.medianBlur(top[None, :], 5)[0]
    columns = np.arange(span + 1)
    left_side = columns[(columns >= span * 0.05) & (columns <= span * 0.44)]
    right_side = columns[(columns >= span * 0.56) & (columns <= span * 0.95)]
    a = left_side[top[left_side] <= top[left_side].min() + 2][-1]
    b = right_side[top[right_side] <= top[right_side].min() + 2][0]
    if b - a < span * 0.22 or max(top[a], top[b]) > height * 0.055:
        return {}

    search = np.arange(a + round((b - a) * 0.23), b - round((b - a) * 0.23) + 1)
    peak = top[search].max()
    center = int(np.median(search[top[search] >= peak - 1]))
    depth = top[center] - (top[a] + top[b]) / 2
    if min(center - a, b - center) < 4 or depth < max(5, (b - a) * 0.12) or top[center] > height * 0.23:
        return {}
    for first, last in ((a, center), (center, b)):
        indexes = np.arange(first, last + 1)
        straight = np.linspace(top[first], top[last], len(indexes))
        if np.quantile(np.abs(top[indexes] - straight), 0.85) > max(3, depth * 0.14):
            return {}

    notch = (a, (a + center) // 2, center, (center + b) // 2, b)
    return {key: [float(left + col), float(y + top[col])] for key, col in zip(V_NECK_KEYS, notch)}


def _dress_points(mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, List[float]]:
    x, y, bw, bh = bbox
    cx = x + bw / 2.0
    full = (float(x), float(x + bw - 1))
    r = lambda v: round(float(v), 1)  # noqa: E731
    points = {
        "collar_center": [r(cx), r(y + bh * 0.04)],
        "collar_left": [r(cx - bw * 0.14), r(y + bh * 0.01)],
        "collar_right": [r(cx + bw * 0.14), r(y + bh * 0.01)],
        "chest_center": [r(cx), r(y + bh * 0.2)],
        "hem_center": [r(cx), r(y + bh - 1)],
    }
    for name, frac in (("shoulder", 0.03), ("armpit", 0.17), ("waist", 0.36), ("hip", 0.5), ("hem", 0.97)):
        row_y = y + bh * frac
        left, right = _row_extent(mask, row_y, full)
        points[f"{name}_left"], points[f"{name}_right"] = [r(left), r(row_y)], [r(right), r(row_y)]
    neckline = _v_neck_points(mask, y, bh, points["shoulder_left"][0], points["shoulder_right"][0])
    if neckline:
        points.update(neckline)
        points["chest_center"][1] = max(points["chest_center"][1], neckline["collar_center"][1] + bh * 0.035)
    return points


def estimate_control_points_from_image(img_rgba: np.ndarray, category: str = "tshirt") -> Dict[str, List[float]]:
    """
    Estimates automatic control landmarks from an uploaded garment image (RGBA)
    using morphological contour analysis.
    """
    h, w = img_rgba.shape[:2]
    mask = garment_mask(img_rgba)

    # Find largest contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return get_default_normalized_points(w, h, category)

    largest_contour = max(contours, key=cv2.contourArea)
    bbox = cv2.boundingRect(largest_contour)
    family = garment_family(category)
    if family in ("pants", "skirt"):
        return _lower_body_points(mask, bbox, category)
    if family == "dress":
        return _dress_points(mask, bbox)

    x, y, bw, bh = bbox
    cx = x + bw / 2.0

    # Approximate anatomical levels
    collar_y = y + bh * 0.08
    shoulder_y = y + bh * 0.14
    armpit_y = y + bh * 0.38
    waist_y = y + bh * 0.65
    hem_y = y + bh * 0.95

    # Approximate widths
    sh_half = bw * 0.44
    armpit_half = bw * 0.36
    waist_half = bw * 0.34
    hem_half = bw * 0.35
    sleeve_half = bw * 0.48

    is_long_sleeve = category in ("sweater", "hoodie", "shirt")
    sleeve_y = (y + bh * 0.85) if is_long_sleeve else (y + bh * 0.40)

    points = {
        "collar_center": [round(cx, 1), round(collar_y, 1)],
        "collar_left": [round(cx - bw * 0.12, 1), round(collar_y + bh * 0.02, 1)],
        "collar_right": [round(cx + bw * 0.12, 1), round(collar_y + bh * 0.02, 1)],

        "shoulder_left": [round(cx - sh_half, 1), round(shoulder_y, 1)],
        "shoulder_right": [round(cx + sh_half, 1), round(shoulder_y, 1)],

        "armpit_left": [round(cx - armpit_half, 1), round(armpit_y, 1)],
        "armpit_right": [round(cx + armpit_half, 1), round(armpit_y, 1)],

        "chest_center": [round(cx, 1), round(armpit_y, 1)],

        "waist_left": [round(cx - waist_half, 1), round(waist_y, 1)],
        "waist_right": [round(cx + waist_half, 1), round(waist_y, 1)],

        "hem_left": [round(cx - hem_half, 1), round(hem_y, 1)],
        "hem_right": [round(cx + hem_half, 1), round(hem_y, 1)],
        "hem_center": [round(cx, 1), round(hem_y, 1)],

        "sleeve_left_end": [round(cx - sleeve_half, 1), round(sleeve_y, 1)],
        "sleeve_right_end": [round(cx + sleeve_half, 1), round(sleeve_y, 1)],
    }
    return points


def get_default_normalized_points(w: int, h: int, category: str = "tshirt") -> Dict[str, List[float]]:
    """Proportionally scaled default control points based on image dimensions."""
    family = garment_family(category)
    if family != "top":
        full = np.full((h, w), 255, dtype=np.uint8)
        if family == "pants":  # Leave a leg gap so the crotch and inseams can be located.
            full[int(h * 0.3):, int(w * 0.47):int(w * 0.53)] = 0
        if family == "dress":
            return _dress_points(full, (0, 0, w, h))
        return _lower_body_points(full, (0, 0, w, h), category)

    cx = w / 2.0
    return {
        "collar_center": [cx, h * 0.08],
        "collar_left": [cx - w * 0.12, h * 0.09],
        "collar_right": [cx + w * 0.12, h * 0.09],
        "shoulder_left": [cx - w * 0.40, h * 0.15],
        "shoulder_right": [cx + w * 0.40, h * 0.15],
        "armpit_left": [cx - w * 0.34, h * 0.38],
        "armpit_right": [cx + w * 0.34, h * 0.38],
        "chest_center": [cx, h * 0.38],
        "waist_left": [cx - w * 0.32, h * 0.65],
        "waist_right": [cx + w * 0.32, h * 0.65],
        "hem_left": [cx - w * 0.33, h * 0.94],
        "hem_right": [cx + w * 0.33, h * 0.94],
        "hem_center": [cx, h * 0.94],
        "sleeve_left_end": [cx - w * 0.46, h * 0.42 if category == "tshirt" else h * 0.85],
        "sleeve_right_end": [cx + w * 0.46, h * 0.42 if category == "tshirt" else h * 0.85],
    }

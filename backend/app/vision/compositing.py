"""
SilhouetteFit - Image Compositing and Alpha Blending Engine
Blends deformed garments over the silhouette background using the Porter-Duff Over operator,
anti-aliasing, and subtle contact drop shadows.
"""

import io
import base64
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict

from app.vision.body_geometry import build_body_paths, build_body_details
from app.vision.body_surface import CONTOUR, DETAIL, SHORTS, SHORTS_EDGE, SKIN_SPAN, SKIN_STOPS, torso_tones

PNG_COMPRESS_LEVEL = 3  # ~4x faster than optimize=True for a few percent larger files


def rgb(hex_color: str) -> tuple[int, int, int]:
    return tuple(bytes.fromhex(hex_color[1:]))


def apply_body_tones(layer: np.ndarray, landmarks: Dict[str, Tuple[float, float]],
                     coordinate_scale: np.ndarray) -> None:
    height, width = layer.shape[:2]
    for tone in torso_tones(landmarks):
        x, y = np.array(tone.center) * coordinate_scale
        rx, ry = np.array(tone.radii) * coordinate_scale
        x0, x1 = max(0, int(x - rx)), min(width, int(x + rx) + 1)
        y0, y1 = max(0, int(y - ry)), min(height, int(y + ry) + 1)
        u = (np.arange(x0, x1) - x) / rx
        v = (np.arange(y0, y1) - y) / ry
        radius = np.hypot(u[None, :], v[:, None])
        opacity = (np.maximum(1 - radius, 0) * tone.opacity)[..., None]
        patch = layer[y0:y1, x0:x1, :3]
        patch[:] = np.rint(patch * (1 - opacity) + np.array(rgb(tone.color)) * opacity)


def render_silhouette_to_rgba(
    landmarks: Dict[str, Tuple[float, float]],
    canvas_shape: Tuple[int, int] = (1000, 800)
) -> np.ndarray:
    """
    Rasterize the same smooth body paths as the live SVG, at 2x resolution.
    Cached per body: changing only the garment, size or fit style reuses the raster.
    The returned array is read-only; copy it before drawing on it.
    """
    return _render_silhouette_cached(tuple(sorted(landmarks.items())), tuple(canvas_shape))


def silhouette_png_base64(
    landmarks: Dict[str, Tuple[float, float]],
    canvas_shape: Tuple[int, int] = (1000, 800)
) -> str:
    """Base64 PNG of the silhouette, encoded once per body."""
    return _encode_silhouette_cached(tuple(sorted(landmarks.items())), tuple(canvas_shape))


@lru_cache(maxsize=32)
def _encode_silhouette_cached(landmark_items: tuple, canvas_shape: Tuple[int, int]) -> str:
    return rgba_to_base64_png(_render_silhouette_cached(landmark_items, canvas_shape))


@lru_cache(maxsize=32)
def _render_silhouette_cached(landmark_items: tuple, canvas_shape: Tuple[int, int]) -> np.ndarray:
    image = _render_silhouette(dict(landmark_items), canvas_shape)
    image.setflags(write=False)
    return image


def _render_silhouette(
    landmarks: Dict[str, Tuple[float, float]],
    canvas_shape: Tuple[int, int],
) -> np.ndarray:
    h, w = canvas_shape
    supersampling = 2
    hh, ww = h * supersampling, w * supersampling
    coordinate_scale = np.array([ww / 800, hh / 1000])
    paths = build_body_paths(landmarks)
    canvas = Image.new("RGBA", (ww, hh))

    def points(path):
        return [np.rint(vertices * coordinate_scale).astype(np.int32) for vertices in path.subpaths()]

    def mask_for(path):
        mask = np.zeros((hh, ww), dtype=np.uint8)
        cv2.fillPoly(mask, points(path), 255, cv2.LINE_AA)
        return mask

    stage = np.zeros((hh, ww, 4), dtype=np.uint8)
    cv2.ellipse(stage, (int(400 * coordinate_scale[0]), int(957 * coordinate_scale[1])),
                (int(135 * coordinate_scale[0]), int(12 * coordinate_scale[1])),
                0, 0, 360, (223, 229, 236, 166), -1, cv2.LINE_AA)
    canvas = Image.alpha_composite(canvas, Image.fromarray(stage))

    start, end = SKIN_SPAN
    stops = np.array([start + f * (end - start) for f, _ in SKIN_STOPS]) * coordinate_scale[0]
    colors = np.array([rgb(color) for _, color in SKIN_STOPS])
    gradient = np.stack([np.interp(np.arange(ww), stops, colors[:, i]) for i in range(3)], axis=1)

    for name in ("body", "head", "shorts"):
        mask = mask_for(paths[name])
        layer = np.zeros((hh, ww, 4), dtype=np.uint8)
        layer[:, :, :3] = rgb(SHORTS) if name == "shorts" else gradient
        layer[:, :, 3] = mask
        if name == "body":
            apply_body_tones(layer, landmarks, coordinate_scale)
        cv2.polylines(layer, points(paths[name]), True,
                      (*rgb(SHORTS_EDGE if name == "shorts" else CONTOUR), 255),
                      thickness=max(1, round(1.15 * ww / 800)), lineType=cv2.LINE_AA)
        if name == "shorts":
            layer[:, :, 3] = np.minimum(layer[:, :, 3], mask_for(paths["core"]))
            if "contact_arms" in paths:
                layer[:, :, 3] = np.minimum(layer[:, :, 3], 255 - mask_for(paths["contact_arms"]))
        canvas = Image.alpha_composite(canvas, Image.fromarray(layer))

    detail_layer = np.zeros((hh, ww, 4), dtype=np.uint8)
    for path in build_body_details(landmarks):
        cv2.polylines(detail_layer, points(path), False, (*rgb(DETAIL), 115),
                      thickness=max(1, round(1.15 * ww / 800)), lineType=cv2.LINE_AA)
    canvas = Image.alpha_composite(canvas, Image.fromarray(detail_layer))
    return np.array(canvas.resize((w, h), Image.Resampling.LANCZOS))


def composite_garment_over_silhouette(
    silhouette_rgba: np.ndarray,
    garment_warped_rgba: np.ndarray,
    feather_radius: int = 1,
) -> np.ndarray:
    """
    Composites warped garment over silhouette with smooth alpha blending and drop shadow.
    Only the garment's bounding box (plus the shadow's reach) is processed.
    """
    result = silhouette_rgba.copy()
    region = garment_region(garment_warped_rgba, margin=24)
    if region is None:
        return result
    rows, cols = region
    bg = result[rows, cols].astype(np.float32)
    fg = garment_warped_rgba[rows, cols].astype(np.float32)

    # Garment alpha mask
    garment_alpha = fg[:, :, 3] / 255.0

    # Anti-aliasing feathering
    if feather_radius > 0:
        kernel_size = feather_radius * 2 + 1
        garment_alpha = cv2.GaussianBlur(garment_alpha, (kernel_size, kernel_size), 0)

    # Blend a dark neutral drop shadow onto the background
    s_alpha = (cv2.GaussianBlur(garment_alpha, (21, 21), 0) * (90.0 / 255.0))[:, :, np.newaxis]
    bg[:, :, :3] = bg[:, :, :3] * (1.0 - s_alpha) + 15.0 * s_alpha

    # Composite garment onto shadow + silhouette via Porter-Duff Over
    alpha = garment_alpha[:, :, np.newaxis]
    out_rgb = fg[:, :, :3] * alpha + bg[:, :, :3] * (1.0 - alpha)
    out_a = np.clip((fg[:, :, 3:] * alpha + bg[:, :, 3:] * (1.0 - alpha)), 0, 255)

    result[rows, cols] = np.dstack([out_rgb, out_a]).astype(np.uint8)
    return result


def garment_region(garment_rgba: np.ndarray, margin: int = 0):
    """(row slice, column slice) bounding the visible garment pixels, or None if empty."""
    visible = garment_rgba[:, :, 3] > 0
    ys, xs = np.flatnonzero(visible.any(axis=1)), np.flatnonzero(visible.any(axis=0))
    if ys.size == 0:
        return None
    h, w = visible.shape
    return (slice(max(0, ys[0] - margin), min(h, ys[-1] + margin + 1)),
            slice(max(0, xs[0] - margin), min(w, xs[-1] + margin + 1)))


# Fit map colours: red = tight, amber = snug/short, green = on target, blue = loose/long.
STATUS_COLORS = {
    "tight": (239, 68, 68), "snug": (245, 158, 11), "good": (16, 185, 129),
    "loose": (59, 130, 246), "short": (245, 158, 11), "long": (99, 102, 241),
}
NEUTRAL_COLOR = (148, 163, 184)


def fit_zone_labels(
    shape: Tuple[int, int],
    landmarks: Dict[str, Tuple[float, float]],
    targets: Dict[str, Tuple[float, float]],
    family: str,
) -> Tuple[np.ndarray, list]:
    """Assigns every canvas pixel to the garment zone it belongs to (index into the returned names)."""
    names = ["neutral", "shoulder", "chest", "waist", "hip", "sleeve", "length"]
    idx = {name: i for i, name in enumerate(names)}
    h, w = shape
    y = np.arange(h, dtype=np.float32)[:, np.newaxis]
    dx = np.abs(np.arange(w, dtype=np.float32)[np.newaxis, :] - landmarks["head_top"][0])
    lm = landmarks
    labels = np.zeros((h, w), dtype=np.uint8)

    def band(upper, zone):
        labels[np.broadcast_to(y < upper, labels.shape) & (labels == 0)] = idx[zone]

    if family in ("top", "dress"):
        shoulder_y, armpit_y = targets["shoulder_left"][1], targets["armpit_left"][1]
        hem_y = targets["hem_left"][1]
        band(armpit_y - (armpit_y - shoulder_y) * 0.35, "shoulder")
        band((lm["chest_center"][1] + lm["waist_center"][1]) / 2, "chest")
        band((lm["waist_center"][1] + lm["hip_center"][1]) / 2, "waist")
        band(lm["crotch"][1] + 10 if family == "dress" else h, "hip")
        band(h, "length")
        sleeve = (dx > targets["armpit_right"][0] - lm["head_top"][0] + 6) & \
            (y > shoulder_y + (armpit_y - shoulder_y) * 0.3) & (family == "top")
        labels[sleeve] = idx["sleeve"]
        labels[np.broadcast_to(y > hem_y - 18, labels.shape) & ~sleeve] = idx["length"]
    elif family == "pants":
        rise_y, hem_y = targets["waist_center"][1], targets["hem_left_outer"][1]
        band(rise_y + (lm["hip_center"][1] - rise_y) * 0.4, "waist")
        band(lm["crotch"][1] + 12, "hip")
        labels[np.broadcast_to(y > hem_y - 22, labels.shape)] = idx["length"]
    else:  # skirt
        band_y, hip_y, hem_y = targets["waist_center"][1], lm["hip_center"][1], targets["hem_left"][1]
        band(band_y + (hip_y - band_y) * 0.4, "waist")
        band(hip_y + (hem_y - hip_y) * 0.35, "hip")
        labels[np.broadcast_to(y > hem_y - 22, labels.shape)] = idx["length"]
    return labels, names


def render_fit_map(
    composite_rgba: np.ndarray,
    garment_warped_rgba: np.ndarray,
    zone_labels: np.ndarray,
    zone_names: list,
    zone_status: Dict[str, str],
) -> np.ndarray:
    """Tints each garment zone by its fit status while keeping the fabric's shading visible."""
    lut = np.array([STATUS_COLORS.get(zone_status.get(name, ""), NEUTRAL_COLOR) for name in zone_names],
                   dtype=np.float32)
    result = composite_rgba.astype(np.float32)
    result[:, :, :3] = result[:, :, :3] * 0.55 + 255.0 * 0.45  # fade the body so colours stand out
    region = garment_region(garment_warped_rgba)
    if region is not None:
        rows, cols = region
        garment = garment_warped_rgba[rows, cols].astype(np.float32)
        # Median filtering keeps seams and folds but drops fabric grain, so the map compresses well.
        luminance = cv2.cvtColor(np.ascontiguousarray(garment_warped_rgba[rows, cols, :3]), cv2.COLOR_RGB2GRAY)
        shade = cv2.medianBlur(luminance, 5).astype(np.float32)[:, :, np.newaxis] / 255.0
        tint = lut[zone_labels[rows, cols]] * (0.72 + 0.28 * shade)
        alpha = garment[:, :, 3:] / 255.0
        result[rows, cols, :3] = tint * alpha + result[rows, cols, :3] * (1.0 - alpha)
    return np.clip(result, 0, 255).astype(np.uint8)


def rgba_to_base64_png(img_rgba: np.ndarray) -> str:
    """
    Converts RGBA NumPy array to Base64 PNG data URI (data:image/png;base64,...).
    """
    pil_img = Image.fromarray(img_rgba)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


def base64_to_rgba_image(b64_data: str) -> np.ndarray:
    """
    Converts Base64 data URI to RGBA NumPy array.
    """
    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]
    raw_bytes = base64.b64decode(b64_data)
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    return np.array(pil_img, dtype=np.uint8)

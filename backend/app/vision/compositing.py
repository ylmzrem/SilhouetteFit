"""
SilhouetteFit - Image Compositing and Alpha Blending Engine
Blends deformed garments over the silhouette background using the Porter-Duff Over operator,
anti-aliasing, and subtle contact drop shadows.
"""

import io
import base64
import numpy as np
import cv2
from PIL import Image
from typing import Tuple, Dict


def render_silhouette_to_rgba(
    landmarks: Dict[str, Tuple[float, float]],
    canvas_shape: Tuple[int, int] = (1000, 800)
) -> np.ndarray:
    """Rasterize the same smooth body paths as the live SVG, at 2x resolution."""
    from app.vision.body_geometry import build_body_paths, build_body_details

    h, w = canvas_shape
    supersampling = 2
    hh, ww = h * supersampling, w * supersampling
    coordinate_scale = np.array([ww / 800, hh / 1000])
    paths = build_body_paths(landmarks)
    canvas = Image.new("RGBA", (ww, hh))

    def points(path):
        return np.rint(path.sample() * coordinate_scale).astype(np.int32)

    def mask_for(path):
        mask = np.zeros((hh, ww), dtype=np.uint8)
        cv2.fillPoly(mask, [points(path)], 255, cv2.LINE_AA)
        return mask

    stage = np.zeros((hh, ww, 4), dtype=np.uint8)
    cv2.ellipse(stage, (int(400 * coordinate_scale[0]), int(957 * coordinate_scale[1])),
                (int(135 * coordinate_scale[0]), int(12 * coordinate_scale[1])),
                0, 0, 360, (223, 229, 236, 166), -1, cv2.LINE_AA)
    canvas = Image.alpha_composite(canvas, Image.fromarray(stage))

    stops = np.array([0, 0.45, 1]) * (ww - 1)
    colors = np.array([[203, 213, 223], [241, 244, 247], [213, 221, 230]])
    gradient = np.stack([np.interp(np.arange(ww), stops, colors[:, i]) for i in range(3)], axis=1)

    for name in ("body", "head", "shorts"):
        mask = mask_for(paths[name])
        layer = np.zeros((hh, ww, 4), dtype=np.uint8)
        layer[:, :, :3] = (168, 182, 200) if name == "shorts" else gradient
        layer[:, :, 3] = mask
        cv2.polylines(layer, [points(paths[name])], True,
                      (150, 166, 186, 255) if name == "shorts" else (132, 147, 164, 255),
                      thickness=max(1, round(1.4 * ww / 800)), lineType=cv2.LINE_AA)
        if name == "shorts":
            layer[:, :, 3] = np.minimum(layer[:, :, 3], mask_for(paths["body"]))
        canvas = Image.alpha_composite(canvas, Image.fromarray(layer))

    detail_layer = np.zeros((hh, ww, 4), dtype=np.uint8)
    for path in build_body_details(landmarks):
        cv2.polylines(detail_layer, [points(path)], False, (149, 163, 178, 166),
                      thickness=max(1, round(1.3 * ww / 800)), lineType=cv2.LINE_AA)
    canvas = Image.alpha_composite(canvas, Image.fromarray(detail_layer))
    return np.array(canvas.resize((w, h), Image.Resampling.LANCZOS))


def composite_garment_over_silhouette(
    silhouette_rgba: np.ndarray,
    garment_warped_rgba: np.ndarray,
    feather_radius: int = 1,
) -> np.ndarray:
    """
    Composites warped garment over silhouette with smooth alpha blending and drop shadow.
    """
    h, w = silhouette_rgba.shape[:2]
    result = silhouette_rgba.copy()

    # Garment alpha mask
    garment_alpha = garment_warped_rgba[:, :, 3].astype(np.float32) / 255.0

    # Anti-aliasing feathering
    if feather_radius > 0:
        kernel_size = feather_radius * 2 + 1
        garment_alpha = cv2.GaussianBlur(garment_alpha, (kernel_size, kernel_size), 0)

    # Drop shadow layer
    shadow_mask = cv2.GaussianBlur(garment_alpha, (21, 21), 0)
    shadow_layer = np.zeros_like(silhouette_rgba, dtype=np.float32)
    shadow_layer[:, :, :3] = 15.0  # Dark neutral shadow
    shadow_layer[:, :, 3] = shadow_mask * 90.0

    # Blend shadow onto background
    bg = result.astype(np.float32)
    s_alpha = shadow_layer[:, :, 3:] / 255.0
    bg[:, :, :3] = bg[:, :, :3] * (1.0 - s_alpha) + shadow_layer[:, :, :3] * s_alpha

    # Composite garment onto shadow + silhouette via Porter-Duff Over
    fg = garment_warped_rgba.astype(np.float32)
    alpha = garment_alpha[:, :, np.newaxis]

    out_rgb = fg[:, :, :3] * alpha + bg[:, :, :3] * (1.0 - alpha)
    out_a = np.clip((fg[:, :, 3:] * alpha + bg[:, :, 3:] * (1.0 - alpha)), 0, 255)

    composite = np.dstack([out_rgb, out_a]).astype(np.uint8)
    return composite


def rgba_to_base64_png(img_rgba: np.ndarray) -> str:
    """
    Converts RGBA NumPy array to Base64 PNG data URI (data:image/png;base64,...).
    """
    pil_img = Image.fromarray(img_rgba)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG", optimize=True)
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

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
    """
    Renders a high-quality RGBA silhouette layer adhering to Fashion Croquis standards
    from computed anatomical landmarks.
    """
    h, w = canvas_shape
    canvas = np.zeros((h, w, 4), dtype=np.uint8)

    cx = int(w / 2)
    # Stage floor ellipses
    cv2.ellipse(canvas, (cx, 955), (180, 16), 0, 0, 360, (226, 232, 240, 160), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, 955), (120, 10), 0, 0, 360, (203, 213, 225, 200), -1, cv2.LINE_AA)

    # Head and chin contour
    head_center = landmarks["head_center"]
    head_top = landmarks["head_top"]
    neck_l = landmarks["neck_left"]
    neck_r = landmarks["neck_right"]
    chin = landmarks.get("chin", (cx, neck_l[1] - 4))
    
    head_ry = int((chin[1] - head_top[1]) * 0.50)
    head_rx = int(head_ry * 0.70)
    
    # Head ellipse
    cv2.ellipse(canvas, (int(head_center[0]), int(head_center[1])), (head_rx, head_ry), 0, 0, 360, (241, 245, 249, 255), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (int(head_center[0]), int(head_center[1])), (head_rx, head_ry), 0, 0, 360, (30, 41, 59, 255), 2, cv2.LINE_AA)
    
    # Neck and torso landmarks
    sh_l = landmarks["shoulder_left"]
    sh_r = landmarks["shoulder_right"]
    armpit_l = landmarks["armpit_left"]
    armpit_r = landmarks["armpit_right"]
    ch_l = landmarks["chest_left"]
    ch_r = landmarks["chest_right"]
    waist_l = landmarks["waist_left"]
    waist_r = landmarks["waist_right"]
    hip_l = landmarks["hip_left"]
    hip_r = landmarks["hip_right"]
    crotch = landmarks["crotch"]
    knee_l = landmarks["knee_left"]
    knee_r = landmarks["knee_right"]
    ank_l = landmarks["ankle_left"]
    ank_r = landmarks["ankle_right"]
    foot_l = landmarks["foot_left"]
    foot_r = landmarks["foot_right"]
    elb_l = landmarks["elbow_left"]
    elb_r = landmarks["elbow_right"]
    wri_l = landmarks["wrist_left"]
    wri_r = landmarks["wrist_right"]

    # Curved contour sequence
    pts = [
        [int(neck_l[0]), int(chin[1] + 2)],
        [int(neck_l[0] - 12), int(sh_l[1] - 6)], # Trapezius
        [int(sh_l[0]), int(sh_l[1])],           # Shoulder
        [int(sh_l[0] - 6), int(sh_l[1] + 16)],  # Deltoid outer curve
        [int(elb_l[0] - 8), int(elb_l[1])],     # Elbow
        [int(elb_l[0] - 6), int(elb_l[1] + 25)],
        [int(wri_l[0] - 4), int(wri_l[1])],     # Wrist
        [int(wri_l[0] - 6), int(wri_l[1] + 28)],# Fingertips
        [int(wri_l[0] + 16), int(wri_l[1])],    # Inner wrist
        [int(elb_l[0] + 14), int(elb_l[1])],
        [int(armpit_l[0]), int(armpit_l[1])],   # Armpit
        [int(ch_l[0] - 3), int(ch_l[1] + 8)],   # Lats
        [int(waist_l[0]), int(waist_l[1])],     # Waist (V-taper)
        [int(hip_l[0]), int(hip_l[1])],         # Hip
        [int(hip_l[0] - 8), int(hip_l[1] + 45)],# Thigh outer curve
        [int(knee_l[0] - 6), int(knee_l[1])],   # Knee
        [int(knee_l[0] - 10), int(knee_l[1] + 55)], # Calf curve
        [int(ank_l[0] - 5), int(ank_l[1])],     # Ankle
        [int(foot_l[0] - 10), int(foot_l[1])],  # Foot
        [int(foot_l[0] + 12), int(foot_l[1])],
        [int(ank_l[0] + 6), int(ank_l[1])],
        [int(knee_l[0] + 6), int(knee_l[1])],
        [int(crotch[0]), int(crotch[1])],       # Crotch
        [int(knee_r[0] - 6), int(knee_r[1])],
        [int(ank_r[0] - 6), int(ank_r[1])],
        [int(foot_r[0] - 12), int(foot_r[1])],
        [int(foot_r[0] + 10), int(foot_r[1])],
        [int(ank_r[0] + 5), int(ank_r[1])],
        [int(knee_r[0] + 10), int(knee_r[1] + 55)], # Right calf
        [int(knee_r[0] + 6), int(knee_r[1])],
        [int(hip_r[0] + 8), int(hip_r[1] + 45)],
        [int(hip_r[0]), int(hip_r[1])],
        [int(waist_r[0]), int(waist_r[1])],
        [int(ch_r[0] + 3), int(ch_r[1] + 8)],
        [int(armpit_r[0]), int(armpit_r[1])],
        [int(elb_r[0] - 14), int(elb_r[1])],
        [int(wri_r[0] - 16), int(wri_r[1])],
        [int(wri_r[0] + 6), int(wri_r[1] + 28)],# Right hand
        [int(wri_r[0] + 4), int(wri_r[1])],
        [int(elb_r[0] + 8), int(elb_r[1])],
        [int(sh_r[0] + 6), int(sh_r[1] + 16)],
        [int(sh_r[0]), int(sh_r[1])],
        [int(neck_r[0] + 12), int(sh_r[1] - 6)],
        [int(neck_r[0]), int(chin[1] + 2)],
    ]

    poly_pts = np.array(pts, dtype=np.int32)
    # Porcelain mannequin tone fill
    cv2.fillPoly(canvas, [poly_pts], (241, 245, 249, 255), cv2.LINE_AA)
    # Clean outline
    cv2.polylines(canvas, [poly_pts], isClosed=True, color=(30, 41, 59, 255), thickness=2, lineType=cv2.LINE_AA)

    # Clavicles
    clavicle_y = int(sh_l[1] + 8)
    cv2.line(canvas, (cx - 6, clavicle_y + 4), (int(sh_l[0] + 22), clavicle_y - 2), (100, 116, 139, 180), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx + 6, clavicle_y + 4), (int(sh_r[0] - 22), clavicle_y - 2), (100, 116, 139, 180), 1, cv2.LINE_AA)

    # Pectoral lines
    pec_y = int(landmarks["chest_center"][1])
    pec_w = int(abs(ch_r[0] - ch_l[0]) / 2.0)
    cv2.ellipse(canvas, (cx - int(pec_w * 0.45), pec_y + 8), (int(pec_w * 0.42), 12), 0, 10, 170, (100, 116, 139, 160), 1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx + int(pec_w * 0.45), pec_y + 8), (int(pec_w * 0.42), 12), 0, 10, 170, (100, 116, 139, 160), 1, cv2.LINE_AA)

    # Kneecaps
    cv2.circle(canvas, (int(knee_l[0]), int(knee_l[1])), 8, (148, 163, 184, 180), 1, cv2.LINE_AA)
    cv2.circle(canvas, (int(knee_r[0]), int(knee_r[1])), 8, (148, 163, 184, 180), 1, cv2.LINE_AA)

    # Boxer waistband
    underwear_top_y = int(waist_l[1] + (hip_l[1] - waist_l[1]) * 0.42)
    cv2.line(canvas, (int(hip_l[0]), underwear_top_y), (int(hip_r[0]), underwear_top_y), (51, 65, 85, 220), 2, cv2.LINE_AA)

    return canvas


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

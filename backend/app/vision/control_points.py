"""
SilhouetteFit - Control Point Mapping and Template Engine
Establishes geometric alignment between source control points on garments
and anatomical target landmarks on the user silhouette.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2


# Standard upper-body garment control point identifiers
LANDMARK_KEYS = [
    "collar_center",
    "collar_left",
    "collar_right",
    "shoulder_left",
    "shoulder_right",
    "armpit_left",
    "armpit_right",
    "chest_center",
    "waist_left",
    "waist_right",
    "hem_left",
    "hem_right",
    "hem_center",
    "sleeve_left_end",
    "sleeve_right_end",
]


def map_garment_to_silhouette_targets(
    garment_src_points: Dict[str, List[float]],
    silhouette_landmarks: Dict[str, Tuple[float, float]],
    garment_category: str = "tshirt",
    fit_style: str = "regular",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aligns garment source control points with target silhouette landmarks.

    :param garment_src_points: {point_name: [x, y]} coordinates on garment (pixels)
    :param silhouette_landmarks: {point_name: (x, y)} coordinates on silhouette (800x1000)
    :param garment_category: "tshirt", "sweater", "shirt"
    :param fit_style: "slim", "regular", "relaxed"
    :return: (src_points_array, dst_points_array) -> Both of shape (N, 2)
    """
    # Looseness / ease allowance factor
    looseness = 0.0
    if fit_style == "slim":
        looseness = -4.0
    elif fit_style == "relaxed":
        looseness = 8.0

    sl = silhouette_landmarks

    # Hemline vertical offset according to garment category
    # T-shirt ends at upper hip; sweaters and shirts drape slightly lower
    hem_y_offset = 0.0
    if garment_category in ("sweater", "hoodie"):
        hem_y_offset = 25.0
    elif garment_category == "shirt":
        hem_y_offset = 15.0

    # Build target coordinate map
    target_map: Dict[str, Tuple[float, float]] = {
        "collar_center": (sl["neck_center"][0], sl["neck_center"][1] + 4.0),
        "collar_left": (sl["neck_left"][0] - 2.0, sl["neck_left"][1] + 2.0),
        "collar_right": (sl["neck_right"][0] + 2.0, sl["neck_right"][1] + 2.0),

        "shoulder_left": (sl["shoulder_left"][0] - (2.0 + looseness * 0.4), sl["shoulder_left"][1]),
        "shoulder_right": (sl["shoulder_right"][0] + (2.0 + looseness * 0.4), sl["shoulder_right"][1]),

        "armpit_left": (sl["armpit_left"][0] - (4.0 + looseness), sl["armpit_left"][1] + 5.0),
        "armpit_right": (sl["armpit_right"][0] + (4.0 + looseness), sl["armpit_right"][1] + 5.0),

        "chest_center": (sl["chest_center"][0], sl["chest_center"][1]),

        "waist_left": (sl["waist_left"][0] - (4.0 + looseness * 0.8), sl["waist_left"][1]),
        "waist_right": (sl["waist_right"][0] + (4.0 + looseness * 0.8), sl["waist_right"][1]),

        "hem_left": (sl["hip_left"][0] - (3.0 + looseness), sl["hip_left"][1] + hem_y_offset),
        "hem_right": (sl["hip_right"][0] + (3.0 + looseness), sl["hip_right"][1] + hem_y_offset),
        "hem_center": (sl["hip_center"][0], sl["hip_center"][1] + hem_y_offset),
    }

    # Sleeve ends: short vs long sleeves
    if garment_category in ("sweater", "hoodie", "shirt"):
        # Long sleeves -> near wrists
        target_map["sleeve_left_end"] = (sl["wrist_left"][0] - 4.0, sl["wrist_left"][1] - 15.0)
        target_map["sleeve_right_end"] = (sl["wrist_right"][0] + 4.0, sl["wrist_right"][1] - 15.0)
    else:
        # T-shirt short sleeves -> midpoint between shoulder and elbow
        sh_l = sl["shoulder_left"]
        elb_l = sl["elbow_left"]
        sh_r = sl["shoulder_right"]
        elb_r = sl["elbow_right"]
        target_map["sleeve_left_end"] = ((sh_l[0] + elb_l[0]) / 2.0 - 4.0, (sh_l[1] + elb_l[1]) / 2.0)
        target_map["sleeve_right_end"] = ((sh_r[0] + elb_r[0]) / 2.0 + 4.0, (sh_r[1] + elb_r[1]) / 2.0)

    # Match common control points
    src_list = []
    dst_list = []

    for key, src_pt in garment_src_points.items():
        if key in target_map:
            src_list.append([float(src_pt[0]), float(src_pt[1])])
            dst_pt = target_map[key]
            dst_list.append([float(dst_pt[0]), float(dst_pt[1])])

    if len(src_list) < 3:
        raise ValueError(
            f"Insufficient matching control points found between garment and silhouette (minimum 3, found: {len(src_list)})."
        )

    return np.array(src_list, dtype=np.float64), np.array(dst_list, dtype=np.float64)


def estimate_control_points_from_image(img_rgba: np.ndarray, category: str = "tshirt") -> Dict[str, List[float]]:
    """
    Estimates automatic control landmarks from an uploaded garment image (RGBA)
    using morphological contour analysis.
    """
    h, w = img_rgba.shape[:2]
    alpha = img_rgba[:, :, 3]

    # Threshold if alpha is fully opaque or single background color
    if np.all(alpha == 255):
        gray = cv2.cvtColor(img_rgba[:, :, :3], cv2.COLOR_BGR2GRAY)
        border_val = (int(gray[0, 0]) + int(gray[0, -1]) + int(gray[-1, 0]) + int(gray[-1, -1])) / 4.0
        if border_val > 220:
            _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        else:
            _, mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    else:
        mask = (alpha > 20).astype(np.uint8) * 255

    # Find largest contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return get_default_normalized_points(w, h, category)

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest_contour)

    cx = x + bw / 2.0
    cy = y + bh / 2.0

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

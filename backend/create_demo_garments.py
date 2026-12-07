"""
SilhouetteFit - Demo Garment Assets Generator Script
Generates high-quality local transparent PNG garment assets
and control points without requiring external URLs.
"""

import os
import json
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter


ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "garments")
os.makedirs(ASSETS_DIR, exist_ok=True)


def create_tshirt_asset(filename: str, color_rgb: tuple, name: str, is_dark: bool = False):
    w, h = 600, 700
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = w // 2
    # Main body and sleeves polygon
    collar_y = 65
    neck_w = 120
    sh_w = 230
    sh_y = 110
    sleeve_end_l = (50, 260)
    sleeve_end_r = (550, 260)
    armpit_l = (150, 275)
    armpit_r = (450, 275)
    waist_l = (165, 460)
    waist_r = (435, 460)
    hem_l = (160, 620)
    hem_r = (440, 620)

    # T-shirt contour
    points = [
        (cx - neck_w // 2, collar_y + 15),
        (cx - sh_w, sh_y),
        sleeve_end_l,
        (sleeve_end_l[0] + 55, sleeve_end_l[1] + 35),
        armpit_l,
        waist_l,
        hem_l,
        (cx, hem_l[1] + 12),
        hem_r,
        waist_r,
        armpit_r,
        (sleeve_end_r[0] - 55, sleeve_end_r[1] + 35),
        sleeve_end_r,
        (cx + sh_w, sh_y),
        (cx + neck_w // 2, collar_y + 15),
    ]

    # Base color fill
    draw.polygon(points, fill=(*color_rgb, 255))

    # Fabric texture and shading
    collar_ellipse = [cx - neck_w // 2, collar_y - 20, cx + neck_w // 2, collar_y + 40]
    draw.chord(collar_ellipse, 0, 180, fill=(0, 0, 0, 0))
    # Collar ribbing line
    rib_color = tuple(max(0, c - 35) for c in color_rgb) if not is_dark else tuple(min(255, c + 35) for c in color_rgb)
    draw.arc(collar_ellipse, 0, 180, fill=(*rib_color, 255), width=5)

    # Sleeve seams
    seam_color = tuple(max(0, c - 20) for c in color_rgb) if not is_dark else tuple(min(255, c + 25) for c in color_rgb)
    draw.line([(cx - sh_w + 35, sh_y + 20), (armpit_l[0] + 10, armpit_l[1] - 10)], fill=(*seam_color, 200), width=3)
    draw.line([(cx + sh_w - 35, sh_y + 20), (armpit_r[0] - 10, armpit_r[1] - 10)], fill=(*seam_color, 200), width=3)

    # Hem seam
    draw.line([(hem_l[0] + 10, hem_l[1] - 15), (hem_r[0] - 10, hem_r[1] - 15)], fill=(*seam_color, 180), width=3)

    # Subtle fabric texture layer
    arr = np.array(img)
    alpha_mask = arr[:, :, 3] > 0
    noise = np.random.normal(0, 4, arr[:, :, :3].shape).astype(np.int16)
    arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.int16) + noise * alpha_mask[:, :, None], 0, 255).astype(np.uint8)

    final_img = Image.fromarray(arr)
    filepath = os.path.join(ASSETS_DIR, filename)
    final_img.save(filepath, "PNG")

    # Control landmarks
    cp = {
        "collar_center": [float(cx), float(collar_y + 35)],
        "collar_left": [float(cx - neck_w // 2), float(collar_y + 18)],
        "collar_right": [float(cx + neck_w // 2), float(collar_y + 18)],
        "shoulder_left": [float(cx - sh_w), float(sh_y)],
        "shoulder_right": [float(cx + sh_w), float(sh_y)],
        "armpit_left": [float(armpit_l[0]), float(armpit_l[1])],
        "armpit_right": [float(armpit_r[0]), float(armpit_r[1])],
        "chest_center": [float(cx), float(armpit_l[1])],
        "waist_left": [float(waist_l[0]), float(waist_l[1])],
        "waist_right": [float(waist_r[0]), float(waist_r[1])],
        "hem_left": [float(hem_l[0]), float(hem_l[1])],
        "hem_right": [float(hem_r[0]), float(hem_r[1])],
        "hem_center": [float(cx), float(hem_l[1] + 10)],
        "sleeve_left_end": [float(sleeve_end_l[0] + 25), float(sleeve_end_l[1] + 20)],
        "sleeve_right_end": [float(sleeve_end_r[0] - 25), float(sleeve_end_r[1] + 20)],
    }
    return cp


def create_sweater_asset(filename: str, color_rgb: tuple, name: str):
    w, h = 600, 750
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = w // 2
    collar_y = 60
    neck_w = 110
    sh_w = 240
    sh_y = 100
    
    # Long sleeves
    wrist_l = (40, 560)
    wrist_r = (560, 560)
    armpit_l = (150, 280)
    armpit_r = (450, 280)
    waist_l = (160, 470)
    waist_r = (440, 470)
    hem_l = (155, 660)
    hem_r = (445, 660)

    points = [
        (cx - neck_w // 2, collar_y + 15),
        (cx - sh_w, sh_y),
        (80, 320),
        wrist_l,
        (wrist_l[0] + 45, wrist_l[1] + 15),
        (130, 370),
        armpit_l,
        waist_l,
        hem_l,
        (cx, hem_l[1] + 10),
        hem_r,
        waist_r,
        armpit_r,
        (470, 370),
        (wrist_r[0] - 45, wrist_r[1] + 15),
        wrist_r,
        (520, 320),
        (cx + sh_w, sh_y),
        (cx + neck_w // 2, collar_y + 15),
    ]

    draw.polygon(points, fill=(*color_rgb, 255))

    # Collar cavity
    collar_ellipse = [cx - neck_w // 2, collar_y - 20, cx + neck_w // 2, collar_y + 40]
    draw.chord(collar_ellipse, 0, 180, fill=(0, 0, 0, 0))
    rib_color = tuple(max(0, c - 30) for c in color_rgb)
    draw.arc(collar_ellipse, 0, 180, fill=(*rib_color, 255), width=7)

    # Sweater hem ribbing
    draw.rectangle([hem_l[0] + 5, hem_l[1] - 40, hem_r[0] - 5, hem_l[1] + 5], fill=(*rib_color, 255))
    # Sleeve cuff ribbings
    draw.polygon([wrist_l, (wrist_l[0] + 45, wrist_l[1] + 15), (wrist_l[0] + 40, wrist_l[1] - 35), (wrist_l[0] - 5, wrist_l[1] - 45)], fill=(*rib_color, 255))
    draw.polygon([wrist_r, (wrist_r[0] - 45, wrist_r[1] + 15), (wrist_r[0] - 40, wrist_r[1] - 35), (wrist_r[0] + 5, wrist_r[1] - 45)], fill=(*rib_color, 255))

    filepath = os.path.join(ASSETS_DIR, filename)
    img.save(filepath, "PNG")

    cp = {
        "collar_center": [float(cx), float(collar_y + 35)],
        "collar_left": [float(cx - neck_w // 2), float(collar_y + 18)],
        "collar_right": [float(cx + neck_w // 2), float(collar_y + 18)],
        "shoulder_left": [float(cx - sh_w), float(sh_y)],
        "shoulder_right": [float(cx + sh_w), float(sh_y)],
        "armpit_left": [float(armpit_l[0]), float(armpit_l[1])],
        "armpit_right": [float(armpit_r[0]), float(armpit_r[1])],
        "chest_center": [float(cx), float(armpit_l[1])],
        "waist_left": [float(waist_l[0]), float(waist_l[1])],
        "waist_right": [float(waist_r[0]), float(waist_r[1])],
        "hem_left": [float(hem_l[0]), float(hem_l[1])],
        "hem_right": [float(hem_r[0]), float(hem_r[1])],
        "hem_center": [float(cx), float(hem_l[1] + 5)],
        "sleeve_left_end": [float(wrist_l[0] + 20), float(wrist_l[1])],
        "sleeve_right_end": [float(wrist_r[0] - 20), float(wrist_r[1])],
    }
    return cp


def create_shirt_asset(filename: str, color_rgb: tuple, name: str):
    w, h = 600, 740
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = w // 2
    collar_y = 55
    neck_w = 120
    sh_w = 235
    sh_y = 105

    wrist_l = (55, 540)
    wrist_r = (545, 540)
    armpit_l = (155, 275)
    armpit_r = (445, 275)
    waist_l = (165, 460)
    waist_r = (435, 460)
    hem_l = (155, 650)
    hem_r = (445, 650)

    points = [
        (cx - neck_w // 2, collar_y + 10),
        (cx - sh_w, sh_y),
        (90, 310),
        wrist_l,
        (wrist_l[0] + 45, wrist_l[1] + 12),
        (135, 360),
        armpit_l,
        waist_l,
        hem_l,
        (cx, hem_l[1] + 20),  # Curved shirt hem
        hem_r,
        waist_r,
        armpit_r,
        (465, 360),
        (wrist_r[0] - 45, wrist_r[1] + 12),
        wrist_r,
        (510, 310),
        (cx + sh_w, sh_y),
        (cx + neck_w // 2, collar_y + 10),
    ]

    draw.polygon(points, fill=(*color_rgb, 255))

    # Pointed shirt collar flaps
    collar_color = tuple(min(255, c + 15) for c in color_rgb)
    collar_pts_l = [(cx, collar_y + 60), (cx - 60, collar_y + 10), (cx - 20, collar_y + 90)]
    collar_pts_r = [(cx, collar_y + 60), (cx + 60, collar_y + 10), (cx + 20, collar_y + 90)]
    draw.polygon(collar_pts_l, fill=(*collar_color, 255), outline=(180, 200, 220, 255))
    draw.polygon(collar_pts_r, fill=(*collar_color, 255), outline=(180, 200, 220, 255))

    # Button placket (center vertical strip)
    placket_color = tuple(max(0, c - 15) for c in color_rgb)
    draw.rectangle([cx - 14, collar_y + 60, cx + 14, hem_l[1] + 15], fill=(*placket_color, 255))

    # Buttons
    for by in range(collar_y + 90, hem_l[1], 80):
        draw.ellipse([cx - 5, by - 5, cx + 5, by + 5], fill=(245, 245, 250, 255), outline=(160, 175, 190, 255))

    # Chest pocket
    draw.rectangle([cx - 110, armpit_l[1] - 20, cx - 45, armpit_l[1] + 60], outline=(*placket_color, 220), width=2)

    filepath = os.path.join(ASSETS_DIR, filename)
    img.save(filepath, "PNG")

    cp = {
        "collar_center": [float(cx), float(collar_y + 35)],
        "collar_left": [float(cx - neck_w // 2), float(collar_y + 15)],
        "collar_right": [float(cx + neck_w // 2), float(collar_y + 15)],
        "shoulder_left": [float(cx - sh_w), float(sh_y)],
        "shoulder_right": [float(cx + sh_w), float(sh_y)],
        "armpit_left": [float(armpit_l[0]), float(armpit_l[1])],
        "armpit_right": [float(armpit_r[0]), float(armpit_r[1])],
        "chest_center": [float(cx), float(armpit_l[1])],
        "waist_left": [float(waist_l[0]), float(waist_l[1])],
        "waist_right": [float(waist_r[0]), float(waist_r[1])],
        "hem_left": [float(hem_l[0]), float(hem_l[1])],
        "hem_right": [float(hem_r[0]), float(hem_r[1])],
        "hem_center": [float(cx), float(hem_l[1] + 15)],
        "sleeve_left_end": [float(wrist_l[0] + 20), float(wrist_l[1])],
        "sleeve_right_end": [float(wrist_r[0] - 20), float(wrist_r[1])],
    }
    return cp


def _texture(img: Image.Image, strength: float = 4.0) -> Image.Image:
    """Subtle woven-fabric noise inside the garment only."""
    arr = np.array(img)
    alpha_mask = arr[:, :, 3] > 0
    noise = np.random.normal(0, strength, arr[:, :, :3].shape).astype(np.int16)
    arr[:, :, :3] = np.clip(arr[:, :, :3].astype(np.int16) + noise * alpha_mask[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _shade(color_rgb: tuple, delta: int) -> tuple:
    return tuple(int(np.clip(c + delta, 0, 255)) for c in color_rgb)


def create_pants_asset(filename: str, color_rgb: tuple, denim: bool = False):
    w, h = 600, 900
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = w // 2

    waist_l, waist_r = (170, 40), (430, 40)
    hip_l, hip_r = (150, 200), (450, 200)
    crotch = (cx, 330)
    knee_lo, knee_li, knee_ri, knee_ro = (165, 590), (285, 590), (315, 590), (435, 590)
    hem_lo, hem_li, hem_ri, hem_ro = (175, 870), (280, 870), (320, 870), (425, 870)

    outline = [
        (waist_l[0], 22), waist_l, (157, 120), hip_l, (154, 400), knee_lo, hem_lo, hem_li,
        knee_li, (292, 420), crotch, (308, 420), knee_ri, hem_ri, hem_ro, knee_ro,
        (446, 400), hip_r, (443, 120), waist_r, (waist_r[0], 22),
    ]
    draw.polygon(outline, fill=(*color_rgb, 255))

    seam = _shade(color_rgb, -28)
    stitch = (214, 140, 60, 230) if denim else (*_shade(color_rgb, -40), 200)
    # Waistband, belt loops and fly
    draw.rectangle([waist_l[0], 22, waist_r[0], 58], fill=(*_shade(color_rgb, -14), 255))
    for x in (190, 245, 355, 410):
        draw.rectangle([x - 4, 20, x + 4, 66], fill=(*seam, 255))
    draw.ellipse([cx - 7, 32, cx + 7, 46], fill=(200, 200, 205, 255) if denim else (*seam, 255))
    draw.line([(cx, 58), (cx, 300)], fill=(*seam, 220), width=3)
    draw.arc([cx - 6, 150, cx + 46, 300], 90, 180, fill=stitch, width=2)
    # Front pockets
    draw.arc([waist_l[0] - 10, 40, waist_l[0] + 90, 190], 0, 90, fill=stitch, width=3)
    draw.arc([waist_r[0] - 90, 40, waist_r[0] + 10, 190], 90, 180, fill=stitch, width=3)
    # Leg creases and hems
    for top_x, bottom_x in ((225, 228), (375, 372)):
        draw.line([(top_x, 220), (bottom_x, 860)], fill=(*_shade(color_rgb, -18), 140), width=2)
    for left, right in ((hem_lo, hem_li), (hem_ri, hem_ro)):
        draw.line([(left[0] + 2, left[1] - 14), (right[0] - 2, right[1] - 14)], fill=stitch, width=2)

    _texture(img, 6.0 if denim else 3.5).save(os.path.join(ASSETS_DIR, filename), "PNG")
    p = lambda pt: [float(pt[0]), float(pt[1])]  # noqa: E731
    return {
        "waist_left": p(waist_l), "waist_right": p(waist_r), "waist_center": [float(cx), 42.0],
        "hip_left": p(hip_l), "hip_right": p(hip_r), "crotch": p(crotch),
        "knee_left_outer": p(knee_lo), "knee_left_inner": p(knee_li),
        "knee_right_inner": p(knee_ri), "knee_right_outer": p(knee_ro),
        "hem_left_outer": [175.0, 866.0], "hem_left_inner": [280.0, 866.0],
        "hem_right_inner": [320.0, 866.0], "hem_right_outer": [425.0, 866.0],
    }


def create_skirt_asset(filename: str, color_rgb: tuple):
    w, h = 600, 620
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = w // 2

    waist_l, waist_r = (200, 35), (400, 35)
    hip_l, hip_r = (165, 170), (435, 170)
    hem_l, hem_r = (80, 590), (520, 590)
    hem_curve = [(hem_l[0] + (hem_r[0] - hem_l[0]) * t, hem_l[1] + 16 * np.sin(np.pi * t))
                 for t in np.linspace(0, 1, 24)]
    draw.polygon([(waist_l[0], 18), waist_l, hip_l, hem_l, *hem_curve, hem_r, hip_r, waist_r, (waist_r[0], 18)],
                 fill=(*color_rgb, 255))
    draw.rectangle([waist_l[0], 18, waist_r[0], 52], fill=(*_shade(color_rgb, -22), 255))
    # Soft pleats flaring from the hip line
    for t in np.linspace(0.15, 0.85, 6):
        top = (hip_l[0] + (hip_r[0] - hip_l[0]) * t, 120)
        bottom = (hem_l[0] + (hem_r[0] - hem_l[0]) * t, 590 + 16 * np.sin(np.pi * t))
        draw.line([top, bottom], fill=(*_shade(color_rgb, -26), 150), width=3)
    _texture(img, 3.0).save(os.path.join(ASSETS_DIR, filename), "PNG")
    return {
        "waist_left": [200.0, 35.0], "waist_right": [400.0, 35.0], "waist_center": [float(cx), 37.0],
        "hip_left": [165.0, 170.0], "hip_right": [435.0, 170.0],
        "hem_left": [82.0, 588.0], "hem_right": [518.0, 588.0], "hem_center": [float(cx), 604.0],
    }


def create_dress_asset(filename: str, color_rgb: tuple):
    w, h = 600, 1000
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = w // 2

    hem_l, hem_r = (95, 965), (505, 965)
    hem_curve = [(hem_l[0] + (hem_r[0] - hem_l[0]) * t, hem_l[1] + 20 * np.sin(np.pi * t))
                 for t in np.linspace(0, 1, 28)]
    left = [(250, 15), (205, 20), (214, 70), (200, 125), (190, 165), (188, 235), (215, 360), (185, 500), hem_l]
    right = [(w - x, y) for x, y in reversed(left)]
    neckline = [(350, 15), (cx, 92)]
    draw.polygon(left + hem_curve + right + neckline, fill=(*color_rgb, 255))

    # Waist seam, bodice darts and skirt folds
    dark = _shade(color_rgb, -30)
    draw.line([(215, 360), (385, 360)], fill=(*dark, 230), width=5)
    for x in (245, 355):
        draw.line([(x, 200), (x + (8 if x < cx else -8), 350)], fill=(*dark, 140), width=2)
    for t in np.linspace(0.18, 0.82, 5):
        draw.line([(215 + 170 * t, 372), (hem_l[0] + (hem_r[0] - hem_l[0]) * t, 965 + 20 * np.sin(np.pi * t))],
                  fill=(*dark, 120), width=3)
    _texture(img, 3.0).save(os.path.join(ASSETS_DIR, filename), "PNG")
    p = lambda x, y: [float(x), float(y)]  # noqa: E731
    return {
        "collar_center": p(cx, 92), "collar_left": p(250, 15), "collar_right": p(350, 15),
        "collar_left_mid": p(275, 53.5), "collar_right_mid": p(325, 53.5),
        "shoulder_left": p(205, 20), "shoulder_right": p(395, 20),
        "armpit_left": p(190, 165), "armpit_right": p(410, 165), "chest_center": p(cx, 200),
        "waist_left": p(215, 360), "waist_right": p(385, 360),
        "hip_left": p(185, 500), "hip_right": p(415, 500),
        "hem_left": p(97, 963), "hem_right": p(503, 963), "hem_center": p(cx, 983),
    }


def grade(sizes, base_index, base, increments):
    """Size chart (cm) graded evenly around a base size."""
    return {
        size: {key: round(value + increments.get(key, 0.0) * (i - base_index), 1) for key, value in base.items()}
        for i, size in enumerate(sizes)
    }


ALPHA_SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
TOP_GRADING = {"shoulder": 2, "chest": 6, "waist": 6, "hip": 6, "sleeve": 1, "length": 2}
WAIST_SIZES = ["28", "30", "32", "34", "36", "38"]  # waist in inches, 32" inseam


def trouser_chart(extra_hip: float):
    return {
        size: {"waist": round(int(size) * 2.54, 1), "hip": round(int(size) * 2.54 + extra_hip, 1), "length": 81.0}
        for size in WAIST_SIZES
    }


def main():
    np.random.seed(7)  # Reproducible fabric texture
    metadata = {}

    def add(gid, name, category, label, description, color_hex, control_points, size_chart):
        metadata[gid] = {
            "id": gid, "name": name, "category": category, "category_label": label,
            "description": description, "image_file": f"{gid}.png", "color_hex": color_hex,
            "control_points": control_points, "size_chart": size_chart,
        }

    tshirt_chart = grade(ALPHA_SIZES, 2, {"shoulder": 45, "chest": 104, "waist": 100, "hip": 104,
                                          "sleeve": 21, "length": 72}, TOP_GRADING)
    add("tshirt_white", "Classic White T-Shirt", "tshirt", "T-Shirt",
        "Breathable 100% cotton fabric with a timeless crew neck cut.", "#f1f5f9",
        create_tshirt_asset("tshirt_white.png", (246, 247, 250), "Classic White T-Shirt", False), tshirt_chart)
    add("sweater_navy", "Navy Relaxed Sweater", "sweater", "Sweater / Sweatshirt",
        "Ribbed cuff details and a relaxed drape, ideal for cooler days.", "#1e293b",
        create_sweater_asset("sweater_navy.png", (30, 41, 59), "Navy Relaxed Sweater"),
        grade(ALPHA_SIZES, 2, {"shoulder": 48, "chest": 112, "waist": 106, "hip": 108,
                               "sleeve": 63, "length": 70}, TOP_GRADING))
    add("shirt_oxford", "Light Blue Oxford Shirt", "shirt", "Oxford Shirt",
        "Classic button-down collar with pearl button accents, suitable for both office and casual wear.", "#93c5fd",
        create_shirt_asset("shirt_oxford.png", (186, 215, 245), "Light Blue Oxford Shirt"),
        grade(ALPHA_SIZES, 2, {"shoulder": 46, "chest": 108, "waist": 102, "hip": 106,
                               "sleeve": 64, "length": 78}, TOP_GRADING))
    add("tshirt_emerald", "Emerald Green Casual T-Shirt", "tshirt", "T-Shirt",
        "Organically dyed combed cotton with a modern, dynamic look.", "#059669",
        create_tshirt_asset("tshirt_emerald.png", (16, 110, 85), "Emerald Green Casual T-Shirt", True), tshirt_chart)

    add("pants_chino", "Stone Straight Chino", "pants", "Trousers",
        "Straight-leg cotton twill chino with a mid rise and pressed creases.", "#c2aa80",
        create_pants_asset("pants_chino.png", (194, 170, 128)), trouser_chart(24.0))
    add("pants_denim", "Dark Indigo Jeans", "pants", "Trousers",
        "Five-pocket denim with contrast stitching and a classic straight leg.", "#283a5c",
        create_pants_asset("pants_denim.png", (40, 58, 92), denim=True), trouser_chart(20.0))

    add("skirt_burgundy", "Burgundy A-Line Midi Skirt", "skirt", "Skirt",
        "Softly pleated A-line silhouette that sits at the natural waist.", "#801e3c",
        create_skirt_asset("skirt_burgundy.png", (128, 30, 60)),
        grade(ALPHA_SIZES[:5], 2, {"waist": 72, "hip": 100, "length": 64}, {"waist": 5, "hip": 5, "length": 1}))
    add("dress_teal", "Teal Fit & Flare Dress", "dress", "Dress",
        "Sleeveless bodice with a defined waist seam and a flowing knee-length skirt.", "#0e7490",
        create_dress_asset("dress_teal.png", (14, 116, 144)),
        grade(ALPHA_SIZES[:5], 2, {"shoulder": 38, "chest": 96, "waist": 80, "hip": 104, "length": 105},
              {"shoulder": 1.5, "chest": 5, "waist": 5, "hip": 5, "length": 1}))

    # Save metadata as JSON
    meta_path = os.path.join(ASSETS_DIR, "catalog.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Sample garments, control points and size charts generated successfully!")


if __name__ == "__main__":
    main()

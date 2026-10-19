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


def main():
    metadata = {}

    # 1. Classic White T-Shirt
    cp1 = create_tshirt_asset("tshirt_white.png", (246, 247, 250), "Classic White T-Shirt", False)
    metadata["tshirt_white"] = {
        "id": "tshirt_white",
        "name": "Classic White T-Shirt",
        "category": "tshirt",
        "category_label": "T-Shirt",
        "category_tr": "T-Shirt",
        "description": "Breathable 100% cotton fabric with a timeless crew neck cut.",
        "image_file": "tshirt_white.png",
        "color_hex": "#f1f5f9",
        "control_points": cp1,
    }

    # 2. Navy Relaxed Sweater
    cp2 = create_sweater_asset("sweater_navy.png", (30, 41, 59), "Navy Relaxed Sweater")
    metadata["sweater_navy"] = {
        "id": "sweater_navy",
        "name": "Navy Relaxed Sweater",
        "category": "sweater",
        "category_label": "Sweater / Sweatshirt",
        "category_tr": "Sweater / Sweatshirt",
        "description": "Ribbed cuff details and a relaxed drape, ideal for cooler days.",
        "image_file": "sweater_navy.png",
        "color_hex": "#1e293b",
        "control_points": cp2,
    }

    # 3. Light Blue Oxford Shirt
    cp3 = create_shirt_asset("shirt_oxford.png", (186, 215, 245), "Light Blue Oxford Shirt")
    metadata["shirt_oxford"] = {
        "id": "shirt_oxford",
        "name": "Light Blue Oxford Shirt",
        "category": "shirt",
        "category_label": "Oxford Shirt",
        "category_tr": "Oxford Shirt",
        "description": "Classic button-down collar with pearl button accents, suitable for both office and casual wear.",
        "image_file": "shirt_oxford.png",
        "color_hex": "#93c5fd",
        "control_points": cp3,
    }

    # 4. Emerald Green Casual T-Shirt
    cp4 = create_tshirt_asset("tshirt_emerald.png", (16, 110, 85), "Emerald Green Casual T-Shirt", True)
    metadata["tshirt_emerald"] = {
        "id": "tshirt_emerald",
        "name": "Emerald Green Casual T-Shirt",
        "category": "tshirt",
        "category_label": "T-Shirt",
        "category_tr": "T-Shirt",
        "description": "Organically dyed combed cotton with a modern, dynamic look.",
        "image_file": "tshirt_emerald.png",
        "color_hex": "#059669",
        "control_points": cp4,
    }

    # Save metadata as JSON
    meta_path = os.path.join(ASSETS_DIR, "catalog.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("Sample garments and control points generated successfully!")


if __name__ == "__main__":
    main()

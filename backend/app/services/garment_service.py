"""
SilhouetteFit - Garment Catalog & Upload Service
Manages local catalog assets, validates user uploads,
and extracts control points.
"""

import os
import json
import base64
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from PIL import Image

from app.models.schemas import GarmentInfo
from app.vision.control_points import estimate_control_points_from_image, get_default_normalized_points
from app.vision.compositing import rgba_to_base64_png, base64_to_rgba_image


ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets", "garments")


# Type alias for RGBA garment tuple
Tuple_RGBA = Tuple[np.ndarray, Dict[str, List[float]], str]


class GarmentService:
    """Garment catalog and custom upload management."""

    _catalog_cache: Optional[Dict[str, Any]] = None

    @classmethod
    def load_catalog(cls) -> Dict[str, Any]:
        """Loads and caches the catalog JSON file."""
        if cls._catalog_cache is not None:
            return cls._catalog_cache

        cat_path = os.path.join(ASSETS_DIR, "catalog.json")
        if not os.path.exists(cat_path):
            return {}

        with open(cat_path, "r", encoding="utf-8") as f:
            cls._catalog_cache = json.load(f)
        return cls._catalog_cache

    @classmethod
    def list_garments(cls) -> List[Dict[str, Any]]:
        """Returns catalog items along with base64 encoded preview images for the frontend."""
        catalog = cls.load_catalog()
        result = []

        for gid, item in catalog.items():
            img_filename = item["image_file"]
            img_path = os.path.join(ASSETS_DIR, img_filename)
            b64_img = ""
            if os.path.exists(img_path):
                with open(img_path, "rb") as img_f:
                    b64_data = base64.b64encode(img_f.read()).decode("utf-8")
                    b64_img = f"data:image/png;base64,{b64_data}"

            cat_label = item.get("category_label", item.get("category_tr", item["category"]))
            result.append({
                "id": item["id"],
                "name": item["name"],
                "category": item["category"],
                "category_label": cat_label,
                "category_tr": cat_label,
                "description": item["description"],
                "image_data": b64_img,
                "color_hex": item.get("color_hex", "#3b82f6"),
                "control_points": item["control_points"],
            })

        return result

    @classmethod
    def get_garment_rgba(cls, garment_id: str) -> Tuple_RGBA:
        """Returns RGBA NumPy array and control points for a catalog garment."""
        catalog = cls.load_catalog()
        if garment_id not in catalog:
            raise ValueError(f"Garment with ID '{garment_id}' was not found in catalog.")

        item = catalog[garment_id]
        img_path = os.path.join(ASSETS_DIR, item["image_file"])
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Garment image not found: {item['image_file']}")

        pil_img = Image.open(img_path).convert("RGBA")
        img_rgba = np.array(pil_img, dtype=np.uint8)
        return img_rgba, item["control_points"], item.get("category", "tshirt")

    @classmethod
    def process_custom_upload(
        cls,
        image_base64: str,
        category: str = "tshirt"
    ) -> Dict[str, Any]:
        """
        Validates user-uploaded custom image, converts to RGBA,
        and computes automatic landmark control points.
        """
        try:
            img_rgba = base64_to_rgba_image(image_base64)
        except Exception as e:
            raise ValueError(f"Invalid or corrupted image data: {str(e)}")

        h, w = img_rgba.shape[:2]
        if w < 50 or h < 50:
            raise ValueError("Uploaded image is too small (must be at least 50x50 pixels).")
        if w > 4000 or h > 4000:
            raise ValueError("Uploaded image resolution is too high (must not exceed 4000x4000 pixels).")

        # Automatically extract control points
        cp = estimate_control_points_from_image(img_rgba, category=category)

        return {
            "image_data": rgba_to_base64_png(img_rgba),
            "width": w,
            "height": h,
            "category": category,
            "control_points": cp,
        }

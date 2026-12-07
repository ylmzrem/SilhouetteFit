"""
SilhouetteFit - Garment Catalog & Upload Service
Manages local catalog assets, validates user uploads,
and extracts control points.
"""

import io
import os
import json
import base64
import threading
import uuid
from collections import OrderedDict
from functools import lru_cache
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.vision.background import remove_background
from app.vision.control_points import estimate_control_points_from_image
from app.vision.compositing import rgba_to_base64_png
from app.vision.fit import CATEGORIES
from app.vision.garment_alignment import align_dress


ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets", "garments")

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_UPLOAD_SIDE = 4000
MAX_STORED_SIDE = 900  # Uploads are downscaled; the canvas never shows garments larger than this.
MAX_CUSTOM_GARMENTS = 32


class GarmentNotFoundError(LookupError):
    """Raised when a garment id is neither in the catalog nor in the upload store."""


# (image, control points, category, size chart)
GarmentData = Tuple[np.ndarray, Dict[str, List[float]], str, Dict[str, Dict[str, float]]]


class GarmentService:
    """Garment catalog and custom upload management."""

    _catalog_cache: Optional[Dict[str, Any]] = None
    _listing_cache: Optional[List[Dict[str, Any]]] = None
    _custom: "OrderedDict[str, GarmentData]" = OrderedDict()
    _custom_lock = threading.Lock()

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
        """Returns catalog items along with base64 encoded preview images for the frontend (built once)."""
        if cls._listing_cache is not None:
            return cls._listing_cache

        result = []
        for item in cls.load_catalog().values():
            img_path = os.path.join(ASSETS_DIR, item["image_file"])
            b64_img = ""
            if os.path.exists(img_path):
                with open(img_path, "rb") as img_f:
                    b64_img = "data:image/png;base64," + base64.b64encode(img_f.read()).decode("utf-8")

            result.append({
                "id": item["id"],
                "name": item["name"],
                "category": item["category"],
                "category_label": item.get("category_label", item["category"]),
                "description": item["description"],
                "image_data": b64_img,
                "color_hex": item.get("color_hex", "#3b82f6"),
                "control_points": item["control_points"],
                "size_chart": item.get("size_chart", {}),
            })

        cls._listing_cache = result
        return result

    @classmethod
    def get_garment(cls, garment_id: str) -> GarmentData:
        """RGBA image (read-only), control points, category and size chart of a catalog or uploaded garment."""
        with cls._custom_lock:
            if garment_id in cls._custom:
                cls._custom.move_to_end(garment_id)
                return cls._custom[garment_id]

        item = cls.load_catalog().get(garment_id)
        if item is None:
            if garment_id.startswith("custom_"):
                raise GarmentNotFoundError(
                    "This uploaded garment is no longer available on the server (it may have restarted). "
                    "Please upload the image again."
                )
            raise GarmentNotFoundError(f"Garment with ID '{garment_id}' was not found in catalog.")
        return (_load_catalog_image(item["image_file"]), item["control_points"],
                item.get("category", "tshirt"), item.get("size_chart", {}))

    @classmethod
    def get_garment_rgba(cls, garment_id: str) -> Tuple[np.ndarray, Dict[str, List[float]], str]:
        """Returns RGBA NumPy array and control points for a catalog garment."""
        image, points, category, _ = cls.get_garment(garment_id)
        return image, points, category

    @classmethod
    def prepare_custom_image(cls, image_bytes: bytes, category: str = "tshirt") -> Dict[str, Any]:
        """
        Validates an uploaded image, removes a plain background if needed, and
        computes automatic landmark control points.
        """
        if category not in CATEGORIES:
            raise ValueError(f"Unsupported garment category '{category}'. Allowed: {', '.join(CATEGORIES)}.")
        img_rgba = decode_image(image_bytes)

        h, w = img_rgba.shape[:2]
        if w < 50 or h < 50:
            raise ValueError("Uploaded image is too small (must be at least 50x50 pixels).")
        return cls.prepare_garment_image(img_rgba, category)

    @staticmethod
    def prepare_garment_image(img_rgba: np.ndarray, category: str) -> Dict[str, Any]:
        """Prepare an uploaded or inline image in the same landmark space."""
        img_rgba, removed = remove_background(img_rgba)
        img_rgba = _limit_image_size(img_rgba)
        if category == "dress":
            img_rgba = _limit_image_size(align_dress(img_rgba))
        h, w = img_rgba.shape[:2]
        img_rgba.setflags(write=False)

        return {
            "image": img_rgba,
            "width": w,
            "height": h,
            "category": category,
            "background_removed": removed,
            "control_points": estimate_control_points_from_image(img_rgba, category=category),
        }

    @classmethod
    def process_custom_upload(cls, image_bytes: bytes, category: str = "tshirt") -> Dict[str, Any]:
        """Prepares an upload and keeps it server-side so try-on requests can refer to it by id."""
        prepared = cls.prepare_custom_image(image_bytes, category)
        garment_id = f"custom_{uuid.uuid4().hex[:12]}"
        with cls._custom_lock:
            cls._custom[garment_id] = (prepared["image"], prepared["control_points"], category, {})
            while len(cls._custom) > MAX_CUSTOM_GARMENTS:
                cls._custom.popitem(last=False)

        image = prepared.pop("image")
        return {"garment_id": garment_id, "image_data": rgba_to_base64_png(image), **prepared}


def _limit_image_size(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= MAX_STORED_SIDE:
        return image
    factor = MAX_STORED_SIDE / max(h, w)
    return np.array(Image.fromarray(image).resize(
        (max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.LANCZOS))


@lru_cache(maxsize=64)
def _load_catalog_image(filename: str) -> np.ndarray:
    img_path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Garment image not found: {filename}")
    image = np.array(Image.open(img_path).convert("RGBA"), dtype=np.uint8)
    image.setflags(write=False)
    return image


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decodes PNG/JPEG/WebP bytes to RGBA after checking the real format and pixel count."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            fmt, (w, h) = probe.format, probe.size
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Invalid or corrupted image data: {exc}") from exc
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image format ({fmt}). Please upload PNG, JPEG, or WebP.")
    if w > MAX_UPLOAD_SIDE or h > MAX_UPLOAD_SIDE:
        raise ValueError("Uploaded image resolution is too high (must not exceed 4000x4000 pixels).")
    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.array(img.convert("RGBA"), dtype=np.uint8)


def decode_base64_image(b64_data: str) -> np.ndarray:
    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64_data, validate=True)
    except ValueError as exc:
        raise ValueError("custom_image_base64 is not valid base64 data.") from exc
    return decode_image(raw)

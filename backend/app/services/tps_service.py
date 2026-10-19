"""
SilhouetteFit - Virtual Try-On and TPS Fitting Service
Combines parametric silhouette, garment control points, and Thin-Plate Spline (TPS)
engine to produce real-time virtual try-on output.
"""

import time
import numpy as np
from typing import Dict, Any

from app.models.schemas import TryOnRequest, TryOnResponse, FitAnalysis
from app.services.silhouette_service import SilhouetteService
from app.services.garment_service import GarmentService
from app.vision.control_points import (
    map_garment_to_silhouette_targets,
    estimate_control_points_from_image,
)
from app.vision.tps import warp_image_tps
from app.vision.compositing import (
    render_silhouette_to_rgba,
    composite_garment_over_silhouette,
    rgba_to_base64_png,
    base64_to_rgba_image,
)


class TPSService:
    """Virtual try-on and TPS coordination service."""

    @classmethod
    def execute_try_on(cls, req: TryOnRequest) -> TryOnResponse:
        start_time = time.perf_counter()

        m = req.measurements
        # 1. Compute silhouette landmarks
        landmarks = SilhouetteService.calculate_landmarks(m)

        # 2. Retrieve garment image and control points
        if req.custom_image_base64:
            garment_rgba = base64_to_rgba_image(req.custom_image_base64)
            category = "tshirt"
            src_points = estimate_control_points_from_image(garment_rgba, category=category)
        elif req.garment_id:
            garment_rgba, src_points, category = GarmentService.get_garment_rgba(req.garment_id)
        else:
            # Default to first catalog garment
            garment_rgba, src_points, category = GarmentService.get_garment_rgba("tshirt_white")

        # 3. Map control points (src_points -> target landmarks)
        src_arr, dst_arr = map_garment_to_silhouette_targets(
            garment_src_points=src_points,
            silhouette_landmarks=landmarks,
            garment_category=category,
            fit_style=req.fit_style,
        )

        # 4. Apply TPS Warping (Inverse mapping)
        warped_garment_rgba = warp_image_tps(
            src_img_rgba=garment_rgba,
            src_points=src_arr,
            dst_points=dst_arr,
            output_shape=(SilhouetteService.CANVAS_HEIGHT, SilhouetteService.CANVAS_WIDTH),
            regularization=req.warp_smoothness,
            bounding_box_margin=30,
        )

        # 5. Render silhouette background
        silhouette_rgba = render_silhouette_to_rgba(
            landmarks=landmarks,
            canvas_shape=(SilhouetteService.CANVAS_HEIGHT, SilhouetteService.CANVAS_WIDTH),
        )

        # 6. Composite layers
        composite_rgba = composite_garment_over_silhouette(
            silhouette_rgba=silhouette_rgba,
            garment_warped_rgba=warped_garment_rgba,
            feather_radius=1,
        )

        # 7. Pattern and fit analysis (Fit Metrics)
        # Expansion/contraction ratios at chest and waist
        src_chest_w = abs(src_points["armpit_right"][0] - src_points["armpit_left"][0])
        dst_chest_w = abs(landmarks["armpit_right"][0] - landmarks["armpit_left"][0])
        chest_ratio = round(dst_chest_w / max(src_chest_w, 1.0), 2)

        src_waist_w = abs(src_points["waist_right"][0] - src_points["waist_left"][0])
        dst_waist_w = abs(landmarks["waist_right"][0] - landmarks["waist_left"][0])
        waist_ratio = round(dst_waist_w / max(src_waist_w, 1.0), 2)

        if chest_ratio > 1.15:
            verdict = "Slim Fit"
            summary = f"Your chest measurement ({m.chest_circ:.0f} cm) produces a close-fitting, athletic drape with this garment pattern."
        elif chest_ratio < 0.88:
            verdict = "Relaxed Fit"
            summary = f"Your chest and waist measurements ({m.chest_circ:.0f} cm / {m.waist_circ:.0f} cm) provide a loose, relaxed drape relative to this garment pattern."
        else:
            verdict = "Regular Fit"
            summary = f"Your measurements ({m.chest_circ:.0f} cm chest, {m.waist_circ:.0f} cm waist) offer a well-balanced and natural match with standard sizing."

        fit_analysis = FitAnalysis(
            chest_fit_ratio=chest_ratio,
            waist_fit_ratio=waist_ratio,
            fit_verdict=verdict,
            summary=summary,
            summary_tr=summary,
        )

        # 8. Prepare Base64 PNG outputs
        result_b64 = rgba_to_base64_png(composite_rgba)
        silhouette_b64 = rgba_to_base64_png(silhouette_rgba)
        warped_b64 = rgba_to_base64_png(warped_garment_rgba)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 1)

        return TryOnResponse(
            success=True,
            result_image=result_b64,
            silhouette_image=silhouette_b64,
            garment_warped=warped_b64,
            fit_analysis=fit_analysis,
            execution_time_ms=elapsed_ms,
        )

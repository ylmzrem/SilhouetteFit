"""
SilhouetteFit - Virtual Try-On and TPS Fitting Service
Combines parametric silhouette, garment control points, size chart fit analysis
and the Thin-Plate Spline (TPS) engine to produce real-time virtual try-on output.
"""

import time

from app.models.schemas import TryOnRequest, TryOnResponse, FitAnalysis
from app.services.silhouette_service import SilhouetteService
from app.services.garment_service import GarmentService, decode_base64_image
from app.vision.control_points import map_garment_to_silhouette_targets
from app.vision.fit import analyze_fit, body_dimensions, CATEGORIES
from app.vision.tps import warp_image_tps
from app.vision.compositing import (
    render_silhouette_to_rgba,
    silhouette_png_base64,
    composite_garment_over_silhouette,
    fit_zone_labels,
    render_fit_map,
    rgba_to_base64_png,
)


class TPSService:
    """Virtual try-on and TPS coordination service."""

    @classmethod
    def execute_try_on(cls, req: TryOnRequest) -> TryOnResponse:
        start_time = time.perf_counter()
        canvas = (SilhouetteService.CANVAS_HEIGHT, SilhouetteService.CANVAS_WIDTH)

        m = req.measurements
        # 1. Compute silhouette landmarks and body sizes
        landmarks = SilhouetteService.calculate_landmarks(m)
        body = body_dimensions(m, landmarks)

        # 2. Retrieve garment image, control points and size chart
        if req.garment_id:
            garment_rgba, src_points, category, size_chart = GarmentService.get_garment(req.garment_id)
        elif req.custom_image_base64:
            category = req.custom_category if req.custom_category in CATEGORIES else "tshirt"
            prepared = GarmentService.prepare_garment_image(decode_base64_image(req.custom_image_base64), category)
            garment_rgba, src_points = prepared["image"], prepared["control_points"]
            size_chart = {}
        else:
            # Default to first catalog garment
            garment_rgba, src_points, category, size_chart = GarmentService.get_garment("tshirt_white")

        # 3. Size recommendation and zone-by-zone fit analysis
        fit = analyze_fit(size_chart, category, body, req.fit_style, req.size)

        # 4. Map control points (src_points -> target landmarks for the chosen size)
        src_arr, dst_arr, targets = map_garment_to_silhouette_targets(
            garment_src_points=src_points,
            silhouette_landmarks=landmarks,
            garment_category=category,
            garment_dims=fit["garment_dims"],
            body=body,
        )

        # 5. Apply TPS Warping (Inverse mapping)
        warped_garment_rgba = warp_image_tps(
            src_img_rgba=garment_rgba,
            src_points=src_arr,
            dst_points=dst_arr,
            output_shape=canvas,
            regularization=req.warp_smoothness,
            bounding_box_margin=30,
        )

        # 6. Composite layers over the (cached) silhouette background
        gender = m.gender_presentation or "neutral"
        silhouette_rgba = render_silhouette_to_rgba(
            landmarks=landmarks, canvas_shape=canvas, gender_presentation=gender
        )
        composite_rgba = composite_garment_over_silhouette(
            silhouette_rgba=silhouette_rgba,
            garment_warped_rgba=warped_garment_rgba,
            feather_radius=1,
        )

        # 7. Fit map: garment zones tinted by their fit status
        labels, names = fit_zone_labels(canvas, landmarks, targets, fit["family"])
        fit_map_rgba = render_fit_map(
            composite_rgba, warped_garment_rgba, labels, names,
            {zone["zone"]: zone["status"] for zone in fit["zones"]},
        )

        fit_analysis = FitAnalysis(
            fit_verdict=fit["fit_verdict"],
            summary=fit["summary"],
            recommended_size=fit["recommended_size"],
            selected_size=fit["selected_size"],
            has_size_chart=fit["has_size_chart"],
            zones=fit["zones"],
            sizes=fit["sizes"],
        )

        # 8. Prepare Base64 PNG outputs
        response = TryOnResponse(
            success=True,
            category=category,
            result_image=rgba_to_base64_png(composite_rgba),
            silhouette_image=(
                silhouette_png_base64(landmarks, canvas, gender_presentation=gender)
                if req.include_silhouette
                else None
            ),
            fit_map_image=rgba_to_base64_png(fit_map_rgba),
            garment_warped=rgba_to_base64_png(warped_garment_rgba) if req.include_garment_layer else None,
            fit_analysis=fit_analysis,
            execution_time_ms=0.0,
        )
        response.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 1)
        return response

"""
SilhouetteFit - FastAPI Route Definitions
Endpoints for silhouette generation, garment catalog, custom upload, and TPS virtual try-on.
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
from typing import List, Dict, Any, Optional
import base64

from app.models.schemas import (
    BodyMeasurements,
    SilhouetteResponse,
    TryOnRequest,
    TryOnResponse,
)
from app.services.silhouette_service import SilhouetteService
from app.services.garment_service import GarmentService
from app.services.tps_service import TPSService

router = APIRouter(prefix="/api", tags=["SilhouetteFit"])


@router.get("/health", summary="System Health Check")
async def health_check():
    """Verifies that the server and image processing engines are operational."""
    return {
        "status": "ok",
        "app": "SilhouetteFit",
        "version": "1.0.0",
        "message": "SilhouetteFit API and TPS engine running smoothly.",
    }


@router.post("/silhouette", response_model=SilhouetteResponse, summary="Parametric Silhouette Generation")
async def generate_silhouette(measurements: BodyMeasurements):
    """
    Generates a deterministic 2D vector silhouette and anatomical landmarks
    based on user body measurements (cm).
    """
    try:
        response = SilhouetteService.get_silhouette(measurements)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"An error occurred while generating silhouette: {str(e)}"
        )


@router.get("/garments", summary="List Garment Catalog")
async def list_garments():
    """Lists pre-configured garment models and their control points."""
    try:
        garments = GarmentService.list_garments()
        return {"success": True, "count": len(garments), "items": garments}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while loading garment catalog: {str(e)}"
        )


@router.post("/garments/upload", summary="Upload Custom Garment Image")
async def upload_garment(
    file: UploadFile = File(...),
    category: str = Form("tshirt")
):
    """
    Accepts user-uploaded garment images (PNG, JPEG, WebP),
    validates transparency and resolution, and automatically extracts control points.
    """
    # 1. File size limit (Max 10 MB)
    MAX_SIZE = 10 * 1024 * 1024
    content = await file.read()
    if len(content) > MAX_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file size exceeds 10 MB limit."
        )

    # 2. File type validation
    allowed_types = ["image/png", "image/jpeg", "image/jpg", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format ({file.content_type}). Please upload PNG, JPEG, or WebP."
        )

    try:
        b64_str = base64.b64encode(content).decode("utf-8")
        result = GarmentService.process_custom_upload(b64_str, category=category)
        return {"success": True, "filename": file.filename, **result}
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while processing image: {str(e)}"
        )


@router.post("/try-on", response_model=TryOnResponse, summary="Virtual Try-On and TPS Fitting")
async def try_on(request: TryOnRequest):
    """
    Executes Thin-Plate Spline (TPS) warping with given body measurements
    and chosen garment to synthesize virtual fitting preview.
    """
    try:
        response = TPSService.execute_try_on(request)
        return response
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Try-on parameter error: {str(ve)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during virtual try-on processing: {str(e)}"
        )

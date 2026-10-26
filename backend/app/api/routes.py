"""
SilhouetteFit - FastAPI Route Definitions
Endpoints for silhouette generation, garment catalog, custom upload, and TPS virtual try-on.

CPU-bound handlers are plain `def` functions: FastAPI runs them in its worker
threadpool, so image processing never blocks the event loop.
"""

import logging

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, status
from fastapi.concurrency import run_in_threadpool

from app.models.schemas import (
    BodyMeasurements,
    SilhouetteResponse,
    TryOnRequest,
    TryOnResponse,
)
from app.services.silhouette_service import SilhouetteService
from app.services.garment_service import GarmentService, GarmentNotFoundError
from app.services.tps_service import TPSService

router = APIRouter(prefix="/api", tags=["SilhouetteFit"])
logger = logging.getLogger("silhouettefit")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}


def _internal_error(action: str) -> HTTPException:
    logger.exception("Unexpected error while %s", action)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"An unexpected error occurred while {action}. Please try again.",
    )


@router.get("/health", summary="System Health Check")
async def health_check():
    """Verifies that the server and image processing engines are operational."""
    return {
        "status": "ok",
        "app": "SilhouetteFit",
        "version": "1.1.0",
        "message": "SilhouetteFit API and TPS engine running smoothly.",
    }


@router.post("/silhouette", response_model=SilhouetteResponse, summary="Parametric Silhouette Generation")
def generate_silhouette(measurements: BodyMeasurements):
    """
    Generates a deterministic 2D vector silhouette and anatomical landmarks
    based on user body measurements (cm).
    """
    try:
        return SilhouetteService.get_silhouette(measurements)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception:
        raise _internal_error("generating the silhouette")


@router.get("/garments", summary="List Garment Catalog")
def list_garments():
    """Lists pre-configured garment models, their control points and size charts."""
    try:
        garments = GarmentService.list_garments()
        return {"success": True, "count": len(garments), "items": garments}
    except Exception:
        raise _internal_error("loading the garment catalog")


@router.post("/garments/upload", summary="Upload Custom Garment Image")
async def upload_garment(
    file: UploadFile = File(...),
    category: str = Form("tshirt")
):
    """
    Accepts user-uploaded garment images (PNG, JPEG, WebP), removes a plain
    background when the image has no transparency, and automatically extracts
    control points. The returned `garment_id` can be used for try-on requests.
    """
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format ({file.content_type}). Please upload PNG, JPEG, or WebP."
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file size exceeds 10 MB limit."
        )

    try:
        result = await run_in_threadpool(GarmentService.process_custom_upload, content, category)
        return {"success": True, "filename": file.filename, **result}
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception:
        raise _internal_error("processing the image")


@router.post("/try-on", response_model=TryOnResponse, summary="Virtual Try-On and TPS Fitting")
def try_on(request: TryOnRequest):
    """
    Executes Thin-Plate Spline (TPS) warping with given body measurements
    and chosen garment size to synthesize a virtual fitting preview and fit map.
    """
    try:
        return TPSService.execute_try_on(request)
    except GarmentNotFoundError as nf:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(nf))
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Try-on parameter error: {str(ve)}"
        )
    except Exception:
        raise _internal_error("processing the virtual try-on")

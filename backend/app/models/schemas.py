"""
SilhouetteFit - Data Models and Schemas (Pydantic)
Parametric Virtual Fitting Room Data Structures
"""

from typing import Dict, List, Optional, Tuple, Any
from pydantic import BaseModel, Field, field_validator


class BodyMeasurements(BaseModel):
    """
    User body measurements model (in centimeters).
    Used for precise and proportional 2D parametric silhouette generation.
    """
    height: float = Field(
        default=175.0,
        ge=140.0,
        le=220.0,
        description="Height (cm)"
    )
    chest_circ: float = Field(
        default=98.0,
        ge=60.0,
        le=160.0,
        description="Chest circumference (cm)"
    )
    waist_circ: float = Field(
        default=80.0,
        ge=50.0,
        le=150.0,
        description="Waist circumference (cm)"
    )
    hip_circ: float = Field(
        default=96.0,
        ge=60.0,
        le=160.0,
        description="Hip circumference (cm)"
    )
    shoulder_width: float = Field(
        default=44.0,
        ge=30.0,
        le=65.0,
        description="Shoulder width (cm)"
    )
    arm_length: Optional[float] = Field(
        default=62.0,
        ge=40.0,
        le=90.0,
        description="Arm length (cm, optional)"
    )
    torso_length: Optional[float] = Field(
        default=56.0,
        ge=35.0,
        le=80.0,
        description="Torso length (cm, optional)"
    )
    gender_presentation: Optional[str] = Field(
        default="neutral",
        description="Silhouette proportion style (neutral, masculine, feminine)"
    )

    @field_validator("gender_presentation")
    @classmethod
    def validate_gender(cls, v: Optional[str]) -> str:
        allowed = {"neutral", "masculine", "feminine"}
        if v and v.lower() not in allowed:
            raise ValueError(
                f"Invalid silhouette style: '{v}'. Allowed values: {', '.join(allowed)}"
            )
        return (v or "neutral").lower()


class SilhouetteLandmarks(BaseModel):
    """
    Critical anatomical landmarks and garment alignment points on the silhouette.
    All coordinates are in [x, y] pixel format (800x1000 reference canvas).
    """
    head_top: Tuple[float, float]
    neck_center: Tuple[float, float]
    neck_left: Tuple[float, float]
    neck_right: Tuple[float, float]
    shoulder_left: Tuple[float, float]
    shoulder_right: Tuple[float, float]
    armpit_left: Tuple[float, float]
    armpit_right: Tuple[float, float]
    chest_center: Tuple[float, float]
    waist_left: Tuple[float, float]
    waist_right: Tuple[float, float]
    waist_center: Tuple[float, float]
    hip_left: Tuple[float, float]
    hip_right: Tuple[float, float]
    hip_center: Tuple[float, float]
    crotch: Tuple[float, float]
    elbow_left: Tuple[float, float]
    elbow_right: Tuple[float, float]
    wrist_left: Tuple[float, float]
    wrist_right: Tuple[float, float]
    knee_left: Tuple[float, float]
    knee_right: Tuple[float, float]
    ankle_left: Tuple[float, float]
    ankle_right: Tuple[float, float]


class SilhouetteResponse(BaseModel):
    """
    Parametric silhouette generation response model.
    """
    success: bool = True
    svg: str = Field(description="Generated vector SVG markup for preview")
    canvas_width: int = 800
    canvas_height: int = 1000
    landmarks: Dict[str, List[float]] = Field(description="Key anatomical reference landmarks")
    proportions: Dict[str, float] = Field(description="Computed geometric proportions")
    disclaimer: str = (
        "This silhouette is a parametric 2D approximation based on entered measurements; "
        "it is not a medical or 3D scan body model."
    )


class GarmentControlPoints(BaseModel):
    """
    Source control points [x, y] on garment template or uploaded image.
    Normalized [0, 1] or pixel coordinates.
    """
    points: Dict[str, List[float]]


class GarmentInfo(BaseModel):
    """
    Garment catalog item model.
    """
    id: str
    name: str
    category: str  # tshirt, sweater, shirt
    category_label: str = Field(default="", description="Category display label")
    category_tr: Optional[str] = Field(default="", description="Category display label alias")
    description: str
    image_path: str
    control_points: Dict[str, List[float]]
    color_hex: Optional[str] = "#3b82f6"


class TryOnRequest(BaseModel):
    """
    Virtual try-on request model.
    """
    measurements: BodyMeasurements
    garment_id: Optional[str] = None
    custom_image_base64: Optional[str] = None
    warp_smoothness: float = Field(default=0.001, ge=0.00001, le=0.1, description="TPS smoothness coefficient (lambda)")
    fit_style: str = Field(default="regular", description="Fit preference: slim, regular, relaxed")


class FitAnalysis(BaseModel):
    """
    Proportion analysis between body measurements and garment pattern.
    """
    chest_fit_ratio: float
    waist_fit_ratio: float
    fit_verdict: str  # "Slim Fit", "Regular Fit", "Relaxed Fit"
    summary: str = Field(default="", description="Textual summary of the fit analysis")
    summary_tr: Optional[str] = Field(default="", description="Textual summary alias")


class TryOnResponse(BaseModel):
    """
    Virtual try-on result response model.
    """
    success: bool
    result_image: str = Field(description="Result try-on composite image (Base64 PNG)")
    silhouette_image: str = Field(description="Body silhouette image only (Base64 PNG)")
    garment_warped: str = Field(description="Warped garment image only (Base64 PNG)")
    fit_analysis: FitAnalysis
    disclaimer: str = (
        "The SilhouetteFit visualization is a geometric approximation obtained using "
        "2D Thin-Plate Spline (TPS). It does not guarantee physical fabric drape, stretch, or exact tailoring fit."
    )
    execution_time_ms: float

"""
SilhouetteFit - Data Models and Schemas (Pydantic)
Parametric Virtual Fitting Room Data Structures
"""

from math import hypot
from typing import Dict, List, Optional, Tuple, Any
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from app.vision.torso import ellipse_perimeter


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
    chest_width: Optional[float] = Field(None, ge=10, description="Chest width from the front (cm)")
    waist_width: Optional[float] = Field(None, ge=10, description="Waist width from the front (cm)")
    hip_width: Optional[float] = Field(None, ge=10, description="Hip width from the front (cm)")
    chest_depth: Optional[float] = Field(None, gt=0, description="Front-to-back chest depth (cm)")
    waist_depth: Optional[float] = Field(None, gt=0, description="Front-to-back waist depth (cm)")
    hip_depth: Optional[float] = Field(None, gt=0, description="Front-to-back hip depth (cm)")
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

    @model_validator(mode="after")
    def validate_torso_sections(self) -> "BodyMeasurements":
        for region, girth, width, depth in (
            ("Chest", self.chest_circ, self.chest_width, self.chest_depth),
            ("Waist", self.waist_circ, self.waist_width, self.waist_depth),
            ("Hip", self.hip_circ, self.hip_width, self.hip_depth),
        ):
            # A closed section must travel at least twice its span on each axis.
            if 2 * hypot(width or 0, depth or 0) >= girth or (
                width is None and depth is not None and ellipse_perimeter(10, depth) > girth
            ):
                raise PydanticCustomError(
                    "torso_section",
                    "{region} width or depth is too large for its circumference. Measure at the same level.",
                    {"region": region},
                )
        return self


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
    category: str  # tshirt, sweater, shirt, dress, pants, skirt
    category_label: str = Field(default="", description="Category display label")
    description: str
    image_path: str
    control_points: Dict[str, List[float]]
    color_hex: Optional[str] = "#3b82f6"
    size_chart: Dict[str, Dict[str, float]] = Field(
        default_factory=dict, description="Garment measurements (cm) per size label"
    )


FIT_STYLES = ("slim", "regular", "relaxed")


class TryOnRequest(BaseModel):
    """
    Virtual try-on request model.
    """
    measurements: BodyMeasurements
    garment_id: Optional[str] = Field(default=None, description="Catalog id or the id returned by /garments/upload")
    custom_image_base64: Optional[str] = Field(default=None, description="Ad-hoc garment image (prefer uploading once)")
    custom_category: str = Field(default="tshirt", description="Category of custom_image_base64")
    size: Optional[str] = Field(default=None, description="Size label to try; defaults to the recommended size")
    warp_smoothness: float = Field(default=0.001, ge=0.00001, le=0.1, description="TPS smoothness coefficient (lambda)")
    fit_style: str = Field(default="regular", description="Fit preference: slim, regular, relaxed")
    include_garment_layer: bool = Field(default=False, description="Also return the warped garment layer on its own")
    include_silhouette: bool = Field(
        default=True, description="Return the silhouette image; clients that cached it for these measurements can skip it"
    )

    @field_validator("fit_style")
    @classmethod
    def validate_fit_style(cls, v: str) -> str:
        if v not in FIT_STYLES:
            raise ValueError(f"Invalid fit style: '{v}'. Allowed values: {', '.join(FIT_STYLES)}")
        return v


class ZoneFit(BaseModel):
    """Fit of one garment zone (girth, sleeve or length) against the body."""
    zone: str
    label: str
    status: str = Field(description="tight, snug, good, loose (girth) or short, good, long (lengths)")
    garment_cm: float
    body_cm: float = Field(description="Body measurement, or the ideal length for length zones")
    ease_cm: float = Field(description="Garment minus body (cm); negative means stretched")


class SizeOption(BaseModel):
    size: str
    score: float = Field(description="Weighted squared deviation from the target ease; lower is better")
    verdict: str


class FitAnalysis(BaseModel):
    """
    Zone-by-zone comparison of the garment's size chart with the body measurements.
    """
    fit_verdict: str  # "Slim Fit", "Regular Fit", "Relaxed Fit", "Too Tight", "Oversized"
    summary: str = Field(default="", description="Textual summary of the fit analysis")
    recommended_size: str
    selected_size: str
    has_size_chart: bool
    zones: List[ZoneFit]
    sizes: List[SizeOption]


class TryOnResponse(BaseModel):
    """
    Virtual try-on result response model.
    """
    success: bool
    category: str
    result_image: str = Field(description="Result try-on composite image (Base64 PNG)")
    silhouette_image: Optional[str] = Field(default=None, description="Body silhouette image only (Base64 PNG)")
    fit_map_image: str = Field(description="Garment tinted by per-zone fit status (Base64 PNG)")
    garment_warped: Optional[str] = Field(default=None, description="Warped garment layer, if requested")
    fit_analysis: FitAnalysis
    disclaimer: str = (
        "The SilhouetteFit visualization is a geometric approximation obtained using "
        "2D Thin-Plate Spline (TPS). It does not guarantee physical fabric drape, stretch, or exact tailoring fit."
    )
    execution_time_ms: float

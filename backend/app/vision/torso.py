"""Frontal torso dimensions in cm and reference levels for unmeasured landmarks."""

from dataclasses import dataclass
from math import pi, sqrt


def ellipse_perimeter(width: float, depth: float) -> float:
    """Approximate the perimeter from the two full diameters (Ramanujan II)."""
    h = ((width - depth) / (width + depth)) ** 2
    return pi * (width + depth) / 2 * (1 + 3 * h / (10 + sqrt(4 - 3 * h)))


@dataclass(frozen=True)
class TorsoProfile:
    shoulder_height: float  # acromion height / stature
    deltoid_offset: float  # (bideltoid breadth - biacromial breadth) / (2 * stature)
    axilla: float  # fraction of the shoulder-to-hip span
    chest: float
    waist: float
    chest_depth_ratio: float  # chest depth / chest breadth
    waist_width_ratio: float  # waist breadth / waist girth
    hip_width_ratio: float  # hip breadth / buttock girth


# Medians of paired ANSUR II measurements, rounded. Chest, waist and axilla levels
# use trochanterion height as the lower reference. Neutral averages the two groups.
# https://www.openlab.psu.edu/datasets/ansur2/
PROFILES = {
    "masculine": TorsoProfile(0.819, 0.018, 0.206, 0.277, 0.655, 0.876, 0.348, 0.339),
    "feminine": TorsoProfile(0.816, 0.014, 0.196, 0.332, 0.620, 0.916, 0.349, 0.347),
    "neutral": TorsoProfile(0.8175, 0.016, 0.201, 0.3045, 0.6375, 0.896, 0.3485, 0.343),
}


def frontal_width(girth: float, width: float | None, depth: float | None, width_ratio: float) -> float:
    """Use a supplied width, solve for it from depth, or apply the reference ratio."""
    if width is not None:
        return width
    if depth is None:
        return girth * width_ratio

    # Perimeter grows monotonically with width when depth is held fixed.
    lo, hi = 0.0, girth / 2
    for _ in range(24):
        mid = (lo + hi) / 2
        if ellipse_perimeter(mid, depth) < girth:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

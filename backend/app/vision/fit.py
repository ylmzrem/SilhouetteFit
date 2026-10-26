"""
SilhouetteFit - Size Chart Fit Evaluation
Compares body measurements with a garment's size chart (cm) zone by zone and
recommends the size whose ease is closest to the requested fit preference.
"""

from typing import Dict, List, Optional, Tuple

# Garment categories grouped by how they sit on the body.
FAMILIES = {
    "tshirt": "top", "sweater": "top", "shirt": "top", "hoodie": "top",
    "dress": "dress", "pants": "pants", "skirt": "skirt",
}
CATEGORIES = tuple(FAMILIES)
LONG_SLEEVE_RATIO = 0.6  # sleeves shorter than this fraction of the arm are short sleeves
INSEAM_RATIO = 0.46  # typical crotch-to-ankle length as a fraction of height

# Target ease (garment minus body, cm) per fit style, and the tolerance either side.
EASE: Dict[str, Dict[str, Tuple[float, float, float, float]]] = {
    "top": {"shoulder": (0, 1, 3, 1.5), "chest": (4, 10, 18, 4), "waist": (8, 18, 28, 8), "hip": (4, 10, 18, 6)},
    "dress": {"shoulder": (0, 1, 2.5, 1.5), "chest": (3, 8, 14, 4), "waist": (3, 8, 16, 5), "hip": (4, 10, 18, 6)},
    "pants": {"waist": (0, 1, 3, 2.5), "hip": (4, 8, 14, 4)},
    "skirt": {"waist": (0, 1, 3, 2.5), "hip": (4, 7, 14, 4)},
}
STYLE_INDEX = {"slim": 0, "regular": 1, "relaxed": 2}
WEIGHTS = {"shoulder": 2.0, "chest": 3.0, "waist": 2.0, "hip": 2.0, "sleeve": 1.0, "length": 0.5}
LENGTH_TOLERANCE = {"top": 5.0, "dress": 10.0, "pants": 3.0, "skirt": 10.0}
ZONE_LABELS = {
    "shoulder": "Shoulders", "chest": "Chest", "waist": "Waist", "hip": "Hips",
    "sleeve": "Sleeves", "length": "Length",
}


def garment_family(category: str) -> str:
    return FAMILIES.get(category, "top")


def body_dimensions(m, landmarks: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    """Body sizes in cm, including lengths read back from the proportioned silhouette."""
    scale = (landmarks["foot_right"][1] - landmarks["head_top"][1]) / m.height
    neck_y = landmarks["neck_left"][1]
    return {
        "scale": scale,
        "shoulder": m.shoulder_width, "chest": m.chest_circ,
        "waist": m.waist_circ, "hip": m.hip_circ,
        "arm": m.arm_length or m.height * 0.35,
        # Anthropometric inseam; the stylised leg is drawn slightly shorter, so trouser
        # lengths are placed on the canvas relative to this value rather than in raw cm.
        "inseam": m.height * INSEAM_RATIO,
        "neck_to_hip": (landmarks["hip_center"][1] - neck_y) / scale,
        "neck_to_knee": (landmarks["knee_right"][1] - neck_y) / scale,
        "waist_to_knee": (landmarks["knee_right"][1] - landmarks["waist_center"][1]) / scale,
    }


def length_target(family: str, category: str, body: Dict[str, float]) -> float:
    """Length (cm) at which a garment of this kind looks proportionate on this body."""
    if family == "pants":
        return body["inseam"]
    if family == "skirt":
        return body["waist_to_knee"]
    if family == "dress":
        return body["neck_to_knee"]
    # Garment lengths are measured from the high shoulder point and end below the hip line.
    return body["neck_to_hip"] + {"shirt": 16.0}.get(category, 12.0)


def zone_keys(family: str, dims: Dict[str, float], body: Dict[str, float]) -> List[str]:
    keys = list(EASE[family])
    if family == "top" and dims.get("sleeve", 0) >= body["arm"] * LONG_SLEEVE_RATIO:
        keys.append("sleeve")
    return keys + ["length"]


def evaluate_zone(zone: str, family: str, category: str, garment: float,
                  body: Dict[str, float], fit_style: str) -> Dict[str, object]:
    """Classify one zone as tight / snug / good / loose (girth) or short / good / long."""
    if zone in ("sleeve", "length"):
        target = body["arm"] if zone == "sleeve" else length_target(family, category, body)
        tolerance = 3.0 if zone == "sleeve" else LENGTH_TOLERANCE[family]
        delta = garment - target
        status = "short" if delta < -tolerance else "long" if delta > tolerance else "good"
        return {"zone": zone, "label": ZONE_LABELS[zone], "status": status,
                "garment_cm": round(garment, 1), "body_cm": round(target, 1),
                "ease_cm": round(delta, 1), "score": (delta / tolerance) ** 2}

    targets = EASE[family][zone]
    target, tolerance = targets[STYLE_INDEX.get(fit_style, 1)], targets[3]
    ease = garment - body[zone]
    delta = ease - target
    if ease < (-1.5 if zone == "shoulder" else -1.0):
        status = "tight"
    elif delta < -tolerance:
        status = "snug"
    elif delta > tolerance:
        status = "loose"
    else:
        status = "good"
    score = (delta / tolerance) ** 2 + (25.0 if status == "tight" else 0.0)
    return {"zone": zone, "label": ZONE_LABELS[zone], "status": status,
            "garment_cm": round(garment, 1), "body_cm": round(body[zone], 1),
            "ease_cm": round(ease, 1), "score": score}


def evaluate_size(size: str, dims: Dict[str, float], family: str, category: str,
                  body: Dict[str, float], fit_style: str) -> Dict[str, object]:
    zones = [
        evaluate_zone(zone, family, category, dims[zone], body, fit_style)
        for zone in zone_keys(family, dims, body) if zone in dims
    ]
    score = sum(WEIGHTS[z["zone"]] * (0.6 if family in ("dress", "skirt") and z["zone"] == "length" else 1.0)
                * z["score"] for z in zones)
    for z in zones:
        del z["score"]
    return {"size": size, "score": round(score, 2), "zones": zones}


def synthesize_size_chart(family: str, category: str, body: Dict[str, float],
                          fit_style: str) -> Dict[str, Dict[str, float]]:
    """Garments without a chart (custom uploads) are assumed to follow the fit preference."""
    index = STYLE_INDEX.get(fit_style, 1)
    dims = {zone: body[zone] + eases[index] for zone, eases in EASE[family].items()}
    dims["length"] = length_target(family, category, body)
    if family == "top":
        dims["sleeve"] = body["arm"] if category in ("sweater", "shirt", "hoodie") else body["arm"] * 0.33
    return {"One Size": dims}


def verdict_for(zones: List[Dict[str, object]], family: str, fit_style: str) -> str:
    primary = {"top": "chest", "dress": "chest", "pants": "hip", "skirt": "hip"}[family]
    girth = [z for z in zones if z["zone"] not in ("sleeve", "length")]
    if any(z["status"] == "tight" for z in girth):
        return "Too Tight"
    zone = next(z for z in girth if z["zone"] == primary)
    eases = EASE[family][primary]
    if zone["ease_cm"] > eases[2] + 2 * eases[3]:
        return "Oversized"
    nearest = min(range(3), key=lambda i: abs(zone["ease_cm"] - eases[i]))
    return ("Slim Fit", "Regular Fit", "Relaxed Fit")[nearest]


def describe(size: str, recommended: str, zones: List[Dict[str, object]],
             fit_style: str, has_chart: bool) -> str:
    if not has_chart:
        return ("This garment has no size chart, so it is drawn with standard "
                f"{fit_style} ease around your measurements.")
    lead = (f"Size {size} is the best match for a {fit_style} fit." if size == recommended
            else f"Size {size} selected; size {recommended} matches a {fit_style} fit more closely.")
    words = {"tight": "too tight", "snug": "snug", "loose": "loose", "short": "short", "long": "long"}
    notes = [
        f"{z['label']} {words[z['status']]} ({z['ease_cm']:+.0f} cm)"
        for z in zones if z["status"] != "good"
    ]
    return lead + (" " + "; ".join(notes) + "." if notes else " All zones are within the target ease.")


def analyze_fit(size_chart: Optional[Dict[str, Dict[str, float]]], category: str,
                body: Dict[str, float], fit_style: str,
                selected_size: Optional[str] = None) -> Dict[str, object]:
    """Score every size, pick the recommended one and report the selected size's zones."""
    family = garment_family(category)
    has_chart = bool(size_chart)
    chart = size_chart or synthesize_size_chart(family, category, body, fit_style)
    sizes = [evaluate_size(s, d, family, category, body, fit_style) for s, d in chart.items()]
    recommended = min(sizes, key=lambda s: s["score"])["size"]
    size = selected_size if selected_size in chart else recommended
    chosen = next(s for s in sizes if s["size"] == size)
    return {
        "family": family,
        "has_size_chart": has_chart,
        "recommended_size": recommended,
        "selected_size": size,
        "garment_dims": chart[size],
        "fit_verdict": verdict_for(chosen["zones"], family, fit_style),
        "summary": describe(size, recommended, chosen["zones"], fit_style, has_chart),
        "zones": chosen["zones"],
        "sizes": [{"size": s["size"], "score": s["score"],
                   "verdict": verdict_for(s["zones"], family, fit_style)} for s in sizes],
    }

"""
SilhouetteFit - Parametric 2D Body Silhouette Generation Service
Fashion Croquis and anatomical human figure standard vector silhouette engine,
featuring curved, aesthetic contours instead of rigid box shapes.
"""

import math
from typing import Dict, List, Tuple, Any
from app.models.schemas import BodyMeasurements, SilhouetteResponse


class SilhouetteService:
    """
    Transforms user body measurements into a deterministic, proportional,
    and aesthetic 2D human silhouette drawing adhering to Fashion Croquis standards.
    """

    CANVAS_WIDTH = 800
    CANVAS_HEIGHT = 1000

    @classmethod
    def calculate_landmarks(cls, m: BodyMeasurements) -> Dict[str, Tuple[float, float]]:
        """
        Produces anatomical reference landmarks on the 800x1000 canvas from centimeter measurements.
        """
        target_height_px = 860.0
        scale = target_height_px / m.height
        cx = cls.CANVAS_WIDTH / 2.0  # 400.0

        y_floor = 950.0
        total_h_px = m.height * scale
        y_head_top = y_floor - total_h_px

        is_male = m.gender_presentation != "feminine"

        # Head ratio: 1/7.8 for male, 1/8.2 for female fashion figure proportion
        head_h = total_h_px * (0.125 if is_male else 0.118)
        head_w = head_h * (0.70 if is_male else 0.65)

        # Chin and neck levels
        y_chin = y_head_top + head_h
        y_neck = y_chin + (head_h * 0.16)
        neck_w = head_w * (0.46 if is_male else 0.36)

        # Torso and arm lengths
        torso_len_cm = m.torso_length if m.torso_length else (m.height * 0.31)
        arm_len_cm = m.arm_length if m.arm_length else (m.height * 0.34)
        torso_len_px = torso_len_cm * scale
        arm_len_px = arm_len_cm * scale

        # Shoulder vertical position and trapezius origin
        y_shoulder = y_chin + (head_h * 0.32)
        shoulder_w_px = (m.shoulder_width * scale) / 2.0

        # 2D frontal projection widths derived from 3D circumferences
        if is_male:
            # Male: Broad shoulders, prominent V-taper torso, trimmed waist, and proportional hips
            chest_w_px = ((m.chest_circ / 2.80) * scale) / 2.0
            waist_w_px = ((m.waist_circ / 3.16) * scale) / 2.0
            hip_w_px = ((m.hip_circ / 2.92) * scale) / 2.0
        else:
            # Female: Curved bust, defined waist taper, and sculpted hip curvature
            chest_w_px = ((m.chest_circ / 2.76) * scale) / 2.0
            waist_w_px = ((m.waist_circ / 3.24) * scale) / 2.0
            hip_w_px = (((m.hip_circ * 1.08) / 2.72) * scale) / 2.0

        # Vertical landmark levels
        y_chest = y_shoulder + (torso_len_px * 0.32)
        y_waist = y_shoulder + (torso_len_px * 0.66)
        y_hip = y_shoulder + torso_len_px
        y_crotch = y_hip + (torso_len_px * 0.18)

        # Arms (shoulder -> elbow -> wrist)
        y_elbow = y_shoulder + (arm_len_px * 0.52)
        y_wrist = y_shoulder + arm_len_px
        arm_spread = 28.0 if is_male else 22.0

        # Legs (hip -> knee -> ankle -> floor)
        leg_len_px = y_floor - y_crotch
        y_knee = y_crotch + (leg_len_px * 0.47)
        y_ankle = y_floor - 22.0

        landmarks = {
            "head_top": (round(cx, 1), round(y_head_top, 1)),
            "head_center": (round(cx, 1), round(y_head_top + head_h * 0.45, 1)),
            "chin": (round(cx, 1), round(y_chin, 1)),
            "neck_center": (round(cx, 1), round(y_neck, 1)),
            "neck_left": (round(cx - neck_w / 2.0, 1), round(y_neck, 1)),
            "neck_right": (round(cx + neck_w / 2.0, 1), round(y_neck, 1)),

            "shoulder_left": (round(cx - shoulder_w_px, 1), round(y_shoulder, 1)),
            "shoulder_right": (round(cx + shoulder_w_px, 1), round(y_shoulder, 1)),

            "armpit_left": (round(cx - (chest_w_px * 0.94), 1), round(y_chest, 1)),
            "armpit_right": (round(cx + (chest_w_px * 0.94), 1), round(y_chest, 1)),

            "chest_center": (round(cx, 1), round(y_chest, 1)),
            "chest_left": (round(cx - chest_w_px, 1), round(y_chest + 8, 1)),
            "chest_right": (round(cx + chest_w_px, 1), round(y_chest + 8, 1)),

            "waist_center": (round(cx, 1), round(y_waist, 1)),
            "waist_left": (round(cx - waist_w_px, 1), round(y_waist, 1)),
            "waist_right": (round(cx + waist_w_px, 1), round(y_waist, 1)),

            "hip_center": (round(cx, 1), round(y_hip, 1)),
            "hip_left": (round(cx - hip_w_px, 1), round(y_hip, 1)),
            "hip_right": (round(cx + hip_w_px, 1), round(y_hip, 1)),

            "crotch": (round(cx, 1), round(y_crotch, 1)),

            "elbow_left": (round(cx - shoulder_w_px - arm_spread * 0.45, 1), round(y_elbow, 1)),
            "elbow_right": (round(cx + shoulder_w_px + arm_spread * 0.45, 1), round(y_elbow, 1)),

            "wrist_left": (round(cx - shoulder_w_px - arm_spread * 0.9, 1), round(y_wrist, 1)),
            "wrist_right": (round(cx + shoulder_w_px + arm_spread * 0.9, 1), round(y_wrist, 1)),

            "knee_left": (round(cx - (hip_w_px * 0.50), 1), round(y_knee, 1)),
            "knee_right": (round(cx + (hip_w_px * 0.50), 1), round(y_knee, 1)),

            "ankle_left": (round(cx - (hip_w_px * 0.38), 1), round(y_ankle, 1)),
            "ankle_right": (round(cx + (hip_w_px * 0.38), 1), round(y_ankle, 1)),

            "foot_left": (round(cx - (hip_w_px * 0.38), 1), round(y_floor, 1)),
            "foot_right": (round(cx + (hip_w_px * 0.38), 1), round(y_floor, 1)),
        }
        return landmarks

    @classmethod
    def generate_svg(cls, m: BodyMeasurements, landmarks: Dict[str, Tuple[float, float]]) -> str:
        """
        Generates an anatomical, curved Fashion Croquis SVG vector drawing.
        """
        cx = cls.CANVAS_WIDTH / 2.0
        is_male = m.gender_presentation != "feminine"

        # Key points
        h_top = landmarks["head_top"]
        chin = landmarks["chin"]
        head_h = chin[1] - h_top[1]
        head_w = head_h * (0.70 if is_male else 0.65)

        neck_l = landmarks["neck_left"]
        neck_r = landmarks["neck_right"]
        sh_l = landmarks["shoulder_left"]
        sh_r = landmarks["shoulder_right"]
        armpit_l = landmarks["armpit_left"]
        armpit_r = landmarks["armpit_right"]
        ch_l = landmarks["chest_left"]
        ch_r = landmarks["chest_right"]

        waist_l = landmarks["waist_left"]
        waist_r = landmarks["waist_right"]
        hip_l = landmarks["hip_left"]
        hip_r = landmarks["hip_right"]
        crotch = landmarks["crotch"]

        elb_l = landmarks["elbow_left"]
        elb_r = landmarks["elbow_right"]
        wri_l = landmarks["wrist_left"]
        wri_r = landmarks["wrist_right"]

        knee_l = landmarks["knee_left"]
        knee_r = landmarks["knee_right"]
        ank_l = landmarks["ankle_left"]
        ank_r = landmarks["ankle_right"]
        foot_l = landmarks["foot_left"]
        foot_r = landmarks["foot_right"]

        # 1. Head and jaw contour (Male: masculine jawline, Female: delicate oval)
        chin_w = 14.0 if is_male else 8.0
        jaw_w = head_w * (0.80 if is_male else 0.68)
        jaw_y = chin[1] - (head_h * 0.22)

        head_path = f"""
            M {cx} {h_top[1]}
            C {cx + head_w * 0.55} {h_top[1]} {cx + head_w * 0.52} {h_top[1] + head_h * 0.40} {cx + jaw_w * 0.5} {jaw_y}
            Q {cx + jaw_w * 0.45} {chin[1] - 4} {cx + chin_w} {chin[1]}
            L {cx - chin_w} {chin[1]}
            Q {cx - jaw_w * 0.45} {chin[1] - 4} {cx - jaw_w * 0.5} {jaw_y}
            C {cx - head_w * 0.52} {h_top[1] + head_h * 0.40} {cx - head_w * 0.55} {h_top[1]} {cx} {h_top[1]}
            Z
        """.strip()

        # 2. Smooth anatomical exterior contours (Bézier Splines)
        trap_slope_l = (neck_l[0] - 12, sh_l[1] - 8)
        trap_slope_r = (neck_r[0] + 12, sh_r[1] - 8)

        # Deltoid shoulder curve
        delt_out_l = (sh_l[0] - 6, sh_l[1] + 14)
        delt_out_r = (sh_r[0] + 6, sh_r[1] + 14)

        # Arm muscle lines (biceps & triceps)
        bicep_w = 22.0 if is_male else 16.0
        forearm_w = 18.0 if is_male else 13.0

        # Waist and hip curves
        lat_bulge_l = (ch_l[0] - 3, ch_l[1] + 10)
        lat_bulge_r = (ch_r[0] + 3, ch_r[1] + 10)

        thigh_bulge_l = (hip_l[0] - (8 if is_male else 14), hip_l[1] + 45)
        thigh_bulge_r = (hip_r[0] + (8 if is_male else 14), hip_r[1] + 45)

        calf_bulge_l = (knee_l[0] - (12 if is_male else 9), knee_l[1] + 55)
        calf_bulge_r = (knee_r[0] + (12 if is_male else 9), knee_r[1] + 55)

        # Hand details
        hand_len = 32.0
        hand_tip_l = (wri_l[0] - 6, wri_l[1] + hand_len)
        hand_tip_r = (wri_r[0] + 6, wri_r[1] + hand_len)

        body_contour = f"""
            M {neck_l[0]} {chin[1] + 4}
            Q {trap_slope_l[0]} {trap_slope_l[1]} {sh_l[0]} {sh_l[1]}
            Q {delt_out_l[0]} {delt_out_l[1]} {elb_l[0] - 8} {elb_l[1]}
            Q {elb_l[0] - 6} {elb_l[1] + 25} {wri_l[0] - 4} {wri_l[1]}
            Q {wri_l[0] - 8} {wri_l[1] + 14} {hand_tip_l[0]} {hand_tip_l[1]}
            Q {wri_l[0] + 8} {wri_l[1] + 18} {wri_l[0] + forearm_w} {wri_l[1]}
            Q {elb_l[0] + bicep_w * 0.7} {elb_l[1]} {armpit_l[0]} {armpit_l[1]}
            C {lat_bulge_l[0]} {lat_bulge_l[1]} {waist_l[0] - 5} {waist_l[1] - 12} {waist_l[0]} {waist_l[1]}
            C {waist_l[0] + 2} {waist_l[1] + 25} {hip_l[0] - 2} {hip_l[1] - 12} {hip_l[0]} {hip_l[1]}
            Q {thigh_bulge_l[0]} {thigh_bulge_l[1]} {knee_l[0] - 7} {knee_l[1]}
            Q {knee_l[0] - 4} {knee_l[1] + 20} {calf_bulge_l[0]} {calf_bulge_l[1]}
            Q {ank_l[0] - 9} {ank_l[1] - 35} {ank_l[0] - 5} {ank_l[1]}
            Q {ank_l[0] - 12} {foot_l[1] - 6} {foot_l[0] - 10} {foot_l[1]}
            L {foot_l[0] + 12} {foot_l[1]}
            Q {ank_l[0] + 8} {ank_l[1] + 6} {ank_l[0] + 6} {ank_l[1]}
            Q {knee_l[0] + 7} {knee_l[1] + 35} {knee_l[0] + 6} {knee_l[1]}
            Q {knee_l[0] + 8} {crotch[1] + 25} {crotch[0]} {crotch[1]}
            Q {knee_r[0] - 8} {crotch[1] + 25} {knee_r[0] - 6} {knee_r[1]}
            Q {knee_r[0] - 7} {knee_r[1] + 35} {ank_r[0] - 6} {ank_r[1]}
            Q {ank_r[0] - 8} {ank_r[1] + 6} {foot_r[0] - 12} {foot_r[1]}
            L {foot_r[0] + 10} {foot_r[1]}
            Q {ank_r[0] + 12} {foot_r[1] - 6} {ank_r[0] + 5} {ank_r[1]}
            Q {ank_r[0] + 9} {ank_r[1] - 35} {calf_bulge_r[0]} {calf_bulge_r[1]}
            Q {knee_r[0] + 4} {knee_r[1] + 20} {knee_r[0] + 7} {knee_r[1]}
            Q {thigh_bulge_r[0]} {thigh_bulge_r[1]} {hip_r[0]} {hip_r[1]}
            C {hip_r[0] + 2} {hip_r[1] - 12} {waist_r[0] - 2} {waist_r[1] + 25} {waist_r[0]} {waist_r[1]}
            C {waist_r[0] + 5} {waist_r[1] - 12} {lat_bulge_r[0]} {lat_bulge_r[1]} {armpit_r[0]} {armpit_r[1]}
            Q {elb_r[0] - bicep_w * 0.7} {elb_r[1]} {wri_r[0] - forearm_w} {wri_r[1]}
            Q {wri_r[0] - 8} {wri_r[1] + 18} {hand_tip_r[0]} {hand_tip_r[1]}
            Q {wri_r[0] + 8} {wri_r[1] + 14} {wri_r[0] + 4} {wri_r[1]}
            Q {elb_r[0] + 6} {elb_r[1] + 25} {elb_r[0] + 8} {elb_r[1]}
            Q {delt_out_r[0]} {delt_out_r[1]} {sh_r[0]} {sh_r[1]}
            Q {trap_slope_r[0]} {trap_slope_r[1]} {neck_r[0]} {chin[1] + 4}
            Z
        """.strip()

        # 3. Fashion Sketch Interior Anatomical Lines
        # Clavicle lines
        clavicle_y = sh_l[1] + 6
        clavicle_lines = f"""
            <path d="M {cx - 4} {clavicle_y + 4} Q {cx - (sh_l[0] - cx) * 0.35} {clavicle_y + 2} {sh_l[0] + 18} {clavicle_y - 2}" 
                  stroke="#475569" stroke-width="1.3" stroke-linecap="round" fill="none" opacity="0.65" />
            <path d="M {cx + 4} {clavicle_y + 4} Q {cx + (cx - sh_l[0]) * 0.35} {clavicle_y + 2} {sh_r[0] - 18} {clavicle_y - 2}" 
                  stroke="#475569" stroke-width="1.3" stroke-linecap="round" fill="none" opacity="0.65" />
        """

        # Chest anatomy lines (Male: Pectoral plates, Female: Bust curves)
        pec_y = landmarks["chest_center"][1]
        pec_w = abs(ch_r[0] - ch_l[0]) / 2.0
        if is_male:
            chest_lines = f"""
                <!-- Male Pectoral Chest Lines -->
                <path d="M {cx - 3} {pec_y + 8} Q {cx - pec_w * 0.50} {pec_y + 16} {armpit_l[0] + 14} {pec_y + 4}" 
                      stroke="#475569" stroke-width="1.4" stroke-linecap="round" fill="none" opacity="0.60" />
                <path d="M {cx + 3} {pec_y + 8} Q {cx + pec_w * 0.50} {pec_y + 16} {armpit_r[0] - 14} {pec_y + 4}" 
                      stroke="#475569" stroke-width="1.4" stroke-linecap="round" fill="none" opacity="0.60" />
                <!-- Chest Midline (Sternum) -->
                <line x1="{cx}" y1="{clavicle_y + 6}" x2="{cx}" y2="{pec_y + 14}" stroke="#475569" stroke-width="1.2" stroke-dasharray="3,2" opacity="0.45" />
                <!-- Abdominal Midline (Linea Alba) -->
                <line x1="{cx}" y1="{pec_y + 18}" x2="{cx}" y2="{waist_l[1] + 16}" stroke="#475569" stroke-width="1.1" stroke-dasharray="2,3" opacity="0.35" />
            """
        else:
            chest_lines = f"""
                <!-- Female Bust Contours -->
                <path d="M {cx - 10} {pec_y + 16} C {cx - pec_w * 0.55} {pec_y + 24} {cx - pec_w * 0.85} {pec_y - 4} {armpit_l[0] + 10} {pec_y - 10}" 
                      stroke="#475569" stroke-width="1.3" stroke-linecap="round" fill="none" opacity="0.55" />
                <path d="M {cx + 10} {pec_y + 16} C {cx + pec_w * 0.55} {pec_y + 24} {cx + pec_w * 0.85} {pec_y - 4} {armpit_r[0] - 10} {pec_y - 10}" 
                      stroke="#475569" stroke-width="1.3" stroke-linecap="round" fill="none" opacity="0.55" />
            """

        # Underwear / Boxer contours
        underwear_top_y = waist_l[1] + (hip_l[1] - waist_l[1]) * 0.42
        underwear_leg_l = (knee_l[0] - 6, crotch[1] + 26)
        underwear_leg_r = (knee_r[0] + 6, crotch[1] + 26)

        underwear_path = f"""
            M {hip_l[0] - 1} {underwear_top_y}
            Q {cx} {underwear_top_y + 6} {hip_r[0] + 1} {underwear_top_y}
            L {underwear_leg_r[0]} {underwear_leg_r[1]}
            Q {cx} {crotch[1] + 6} {crotch[0]} {crotch[1]}
            Q {cx} {crotch[1] + 6} {underwear_leg_l[0]} {underwear_leg_l[1]}
            Z
        """

        # Kneecap details (Patella ellipses)
        knees_svg = f"""
            <ellipse cx="{knee_l[0]}" cy="{knee_l[1]}" rx="8.5" ry="9.5" fill="none" stroke="#64748b" stroke-width="1.2" opacity="0.5" />
            <ellipse cx="{knee_r[0]}" cy="{knee_r[1]}" rx="8.5" ry="9.5" fill="none" stroke="#64748b" stroke-width="1.2" opacity="0.5" />
        """

        # Measurement Guides
        measurement_guides = f"""
            <!-- Shoulder Width Guide -->
            <g class="guide-line shoulder-guide" opacity="0.9">
                <line x1="{sh_l[0]}" y1="{sh_l[1]}" x2="{sh_r[0]}" y2="{sh_r[1]}" 
                      stroke="#6366f1" stroke-width="1.8" stroke-dasharray="4,4" />
                <circle cx="{sh_l[0]}" cy="{sh_l[1]}" r="4" fill="#6366f1" />
                <circle cx="{sh_r[0]}" cy="{sh_r[1]}" r="4" fill="#6366f1" />
                <rect x="{cx - 65}" y="{sh_l[1] - 22}" width="130" height="20" rx="4" fill="#1e1b4b" opacity="0.85" />
                <text x="{cx}" y="{sh_l[1] - 8}" text-anchor="middle" fill="#f5f3ff" font-size="11" font-weight="600" font-family="sans-serif">
                    Shoulder: {m.shoulder_width:.1f} cm
                </text>
            </g>

            <!-- Chest Circumference Guide -->
            <g class="guide-line chest-guide" opacity="0.9">
                <line x1="{armpit_l[0]}" y1="{pec_y}" x2="{armpit_r[0]}" y2="{pec_y}" 
                      stroke="#4f46e5" stroke-width="1.8" stroke-dasharray="4,4" />
                <circle cx="{armpit_l[0]}" cy="{pec_y}" r="4" fill="#4f46e5" />
                <circle cx="{armpit_r[0]}" cy="{pec_y}" r="4" fill="#4f46e5" />
                <rect x="{cx - 60}" y="{pec_y - 22}" width="120" height="20" rx="4" fill="#1e1b4b" opacity="0.85" />
                <text x="{cx}" y="{pec_y - 8}" text-anchor="middle" fill="#e0e7ff" font-size="11" font-weight="600" font-family="sans-serif">
                    Chest: {m.chest_circ:.1f} cm
                </text>
            </g>

            <!-- Waist Circumference Guide -->
            <g class="guide-line waist-guide" opacity="0.9">
                <line x1="{waist_l[0]}" y1="{waist_l[1]}" x2="{waist_r[0]}" y2="{waist_r[1]}" 
                      stroke="#8b5cf6" stroke-width="1.8" stroke-dasharray="4,4" />
                <circle cx="{waist_l[0]}" cy="{waist_l[1]}" r="4" fill="#8b5cf6" />
                <circle cx="{waist_r[0]}" cy="{waist_r[1]}" r="4" fill="#8b5cf6" />
                <rect x="{cx - 55}" y="{waist_l[1] - 22}" width="110" height="20" rx="4" fill="#1e1b4b" opacity="0.85" />
                <text x="{cx}" y="{waist_l[1] - 8}" text-anchor="middle" fill="#f3e8ff" font-size="11" font-weight="600" font-family="sans-serif">
                    Waist: {m.waist_circ:.1f} cm
                </text>
            </g>

            <!-- Hip Circumference Guide -->
            <g class="guide-line hip-guide" opacity="0.9">
                <line x1="{hip_l[0]}" y1="{hip_l[1]}" x2="{hip_r[0]}" y2="{hip_r[1]}" 
                      stroke="#d946ef" stroke-width="1.8" stroke-dasharray="4,4" />
                <circle cx="{hip_l[0]}" cy="{hip_l[1]}" r="4" fill="#d946ef" />
                <circle cx="{hip_r[0]}" cy="{hip_r[1]}" r="4" fill="#d946ef" />
                <rect x="{cx - 55}" y="{hip_l[1] - 22}" width="110" height="20" rx="4" fill="#1e1b4b" opacity="0.85" />
                <text x="{cx}" y="{hip_l[1] - 8}" text-anchor="middle" fill="#fdf2f8" font-size="11" font-weight="600" font-family="sans-serif">
                    Hip: {m.hip_circ:.1f} cm
                </text>
            </g>
        """

        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cls.CANVAS_WIDTH} {cls.CANVAS_HEIGHT}" width="100%" height="100%" id="silhouette-svg">
            <defs>
                <radialGradient id="stageGlow" cx="50%" cy="40%" r="60%">
                    <stop offset="0%" stop-color="#4f46e5" stop-opacity="0.10" />
                    <stop offset="100%" stop-color="#4f46e5" stop-opacity="0.0" />
                </radialGradient>
                <linearGradient id="mannequinSkin" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="#f8fafc" />
                    <stop offset="50%" stop-color="#f1f5f9" />
                    <stop offset="100%" stop-color="#e2e8f0" />
                </linearGradient>
                <linearGradient id="underwearGradient" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stop-color="#cbd5e1" stop-opacity="0.8" />
                    <stop offset="100%" stop-color="#94a3b8" stop-opacity="0.8" />
                </linearGradient>
                <filter id="croquisShadow" x="-10%" y="-10%" width="120%" height="120%">
                    <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#0f172a" flood-opacity="0.08" />
                </filter>
            </defs>

            <!-- Floor glow and podium ellipse -->
            <ellipse cx="{cx}" cy="{cls.CANVAS_HEIGHT * 0.45}" rx="330" ry="430" fill="url(#stageGlow)" />
            <ellipse cx="{cx}" cy="955" rx="200" ry="18" fill="#e2e8f0" opacity="0.6" />
            <ellipse cx="{cx}" cy="955" rx="140" ry="10" fill="#cbd5e1" opacity="0.4" />

            <!-- Silhouette Body (Fashion Croquis Mannequin) -->
            <g id="body-silhouette" filter="url(#croquisShadow)">
                <!-- Head & Chin -->
                <path d="{head_path}" fill="url(#mannequinSkin)" stroke="#1e293b" stroke-width="1.8" stroke-linejoin="round" />
                <!-- Torso and Limbs -->
                <path d="{body_contour}" fill="url(#mannequinSkin)" stroke="#1e293b" stroke-width="1.8" stroke-linejoin="round" />
                <!-- Boxer / Underwear area -->
                <path d="{underwear_path}" fill="url(#underwearGradient)" stroke="#475569" stroke-width="1.2" opacity="0.5" />
                <!-- Boxer waistband -->
                <path d="M {hip_l[0] - 1} {underwear_top_y} Q {cx} {underwear_top_y + 5} {hip_r[0] + 1} {underwear_top_y}" 
                      fill="none" stroke="#334155" stroke-width="2.5" />

                <!-- Anatomical interior lines -->
                {clavicle_lines}
                {chest_lines}
                {knees_svg}

                <!-- Ankle lines -->
                <line x1="{ank_l[0] - 4}" y1="{ank_l[1]}" x2="{ank_l[0] + 4}" y2="{ank_l[1]}" stroke="#64748b" stroke-width="1.2" opacity="0.4" />
                <line x1="{ank_r[0] - 4}" y1="{ank_r[1]}" x2="{ank_r[0] + 4}" y2="{ank_r[1]}" stroke="#64748b" stroke-width="1.2" opacity="0.4" />
            </g>

            <!-- Measurement Guides Layer -->
            <g id="measurement-guides">
                {measurement_guides}
            </g>

            <!-- Height Indicator (Left Vertical) -->
            <g class="height-indicator" opacity="0.85">
                <line x1="75" y1="{h_top[1]}" x2="75" y2="950" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="3,3" />
                <line x1="68" y1="{h_top[1]}" x2="82" y2="{h_top[1]}" stroke="#94a3b8" stroke-width="2" />
                <line x1="68" y1="950" x2="82" y2="950" stroke="#94a3b8" stroke-width="2" />
                <rect x="20" y="{(h_top[1] + 950) / 2 - 12}" width="110" height="24" rx="4" fill="#0f172a" opacity="0.85" />
                <text x="75" y="{(h_top[1] + 950) / 2 + 4}" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="600" font-family="sans-serif">
                    Height: {m.height:.1f} cm
                </text>
            </g>
        </svg>"""
        return svg

    @classmethod
    def get_silhouette(cls, m: BodyMeasurements) -> SilhouetteResponse:
        """
        Receives body measurements and produces full SilhouetteResponse model.
        """
        landmarks = cls.calculate_landmarks(m)
        svg = cls.generate_svg(m, landmarks)

        sh_w_px = abs(landmarks["shoulder_right"][0] - landmarks["shoulder_left"][0])
        waist_w_px = abs(landmarks["waist_right"][0] - landmarks["waist_left"][0])
        chest_w_px = abs(landmarks["chest_right"][0] - landmarks["chest_left"][0])
        hip_w_px = abs(landmarks["hip_right"][0] - landmarks["hip_left"][0])

        proportions = {
            "shoulder_to_waist_ratio": round(sh_w_px / max(waist_w_px, 1.0), 3),
            "chest_to_waist_ratio": round(chest_w_px / max(waist_w_px, 1.0), 3),
            "waist_to_hip_ratio": round(waist_w_px / max(hip_w_px, 1.0), 3),
            "height_to_shoulder_ratio": round(m.height / max(m.shoulder_width, 1.0), 2),
        }

        serialized_landmarks = {k: [v[0], v[1]] for k, v in landmarks.items()}

        return SilhouetteResponse(
            success=True,
            svg=svg,
            canvas_width=cls.CANVAS_WIDTH,
            canvas_height=cls.CANVAS_HEIGHT,
            landmarks=serialized_landmarks,
            proportions=proportions,
        )

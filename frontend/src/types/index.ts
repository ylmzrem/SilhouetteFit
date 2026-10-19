export interface BodyMeasurements {
  height: number;           // Height (cm)
  chest_circ: number;       // Chest circumference (cm)
  waist_circ: number;       // Waist circumference (cm)
  hip_circ: number;         // Hip circumference (cm)
  shoulder_width: number;   // Shoulder width (cm)
  arm_length?: number;      // Arm length (cm, optional)
  torso_length?: number;    // Torso length (cm, optional)
  gender_presentation?: 'neutral' | 'masculine' | 'feminine';
}

export interface SilhouetteResponse {
  success: boolean;
  svg: string;
  canvas_width: number;
  canvas_height: number;
  landmarks: Record<string, [number, number]>;
  proportions: {
    shoulder_to_waist_ratio: number;
    chest_to_waist_ratio: number;
    waist_to_hip_ratio: number;
    height_to_shoulder_ratio: number;
  };
  disclaimer: string;
}

export interface Garment {
  id: string;
  name: string;
  category: string;
  category_label?: string;
  category_tr?: string;
  description: string;
  image_data: string; // Base64 data URI
  color_hex?: string;
  control_points: Record<string, [number, number]>;
}

export interface FitAnalysis {
  chest_fit_ratio: number;
  waist_fit_ratio: number;
  fit_verdict: string;
  summary: string;
  summary_tr?: string;
}

export interface TryOnRequest {
  measurements: BodyMeasurements;
  garment_id?: string;
  custom_image_base64?: string;
  warp_smoothness?: number;
  fit_style?: 'slim' | 'regular' | 'relaxed';
}

export interface TryOnResponse {
  success: boolean;
  result_image: string;      // Base64 PNG
  silhouette_image: string;  // Base64 PNG
  garment_warped: string;    // Base64 PNG
  fit_analysis: FitAnalysis;
  disclaimer: string;
  execution_time_ms: number;
}

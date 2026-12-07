export interface BodyMeasurements {
  height: number;           // Height (cm)
  chest_circ: number;       // Chest circumference (cm)
  waist_circ: number;       // Waist circumference (cm)
  hip_circ: number;         // Hip circumference (cm)
  chest_width?: number;    // Measured side-to-side (cm)
  waist_width?: number;
  hip_width?: number;
  chest_depth?: number;    // Measured front-to-back (cm)
  waist_depth?: number;
  hip_depth?: number;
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

export type GarmentCategory = 'tshirt' | 'sweater' | 'shirt' | 'hoodie' | 'dress' | 'pants' | 'skirt';

/** Garment measurements (cm) for one size: girths, shoulder width, sleeve and length. */
export type SizeDimensions = Partial<Record<'shoulder' | 'chest' | 'waist' | 'hip' | 'sleeve' | 'length', number>>;

export interface Garment {
  id: string;
  name: string;
  category: GarmentCategory | string;
  category_label?: string;
  description: string;
  image_data: string; // Base64 data URI
  color_hex?: string;
  control_points: Record<string, [number, number]>;
  size_chart?: Record<string, SizeDimensions>;
  is_custom?: boolean;
  background_removed?: boolean;
}

export interface UploadResponse {
  success: boolean;
  filename: string;
  garment_id: string;
  image_data: string;
  width: number;
  height: number;
  category: string;
  background_removed: boolean;
  control_points: Record<string, [number, number]>;
}

export type FitStyle = 'slim' | 'regular' | 'relaxed';
export type ZoneStatus = 'tight' | 'snug' | 'good' | 'loose' | 'short' | 'long';

export interface ZoneFit {
  zone: string;
  label: string;
  status: ZoneStatus;
  garment_cm: number;
  body_cm: number;
  ease_cm: number;
}

export interface SizeOption {
  size: string;
  score: number;
  verdict: string;
}

export interface FitAnalysis {
  fit_verdict: string;
  summary: string;
  recommended_size: string;
  selected_size: string;
  has_size_chart: boolean;
  zones: ZoneFit[];
  sizes: SizeOption[];
}

export interface TryOnRequest {
  measurements: BodyMeasurements;
  garment_id?: string;
  size?: string;
  warp_smoothness?: number;
  fit_style?: FitStyle;
  include_silhouette?: boolean;
}

export interface TryOnResponse {
  success: boolean;
  category: string;
  result_image: string;             // Base64 PNG
  silhouette_image: string | null;  // Base64 PNG, omitted when the client already has it
  fit_map_image: string;            // Base64 PNG
  garment_warped?: string | null;
  fit_analysis: FitAnalysis;
  disclaimer: string;
  execution_time_ms: number;
}

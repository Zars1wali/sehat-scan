/**
 * Shared types for Sehat Scan (in-house on-device rPPG facial & rear-camera fingertip PPG engine).
 * Pure TypeScript – zero DOM dependencies so Node 24 test runners and Web Workers import directly.
 */

export type ScanMode = 'face' | 'finger';
export type BpMode = 'calibrated_trend' | 'uncalibrated_screening';
export type BpRiskBand = 'normal_likely' | 'borderline_check_cuff' | 'elevated_verify_with_cuff';

export interface DemographicsInput {
  age_years?: number | null;
  gender?: 'male' | 'female' | 'other' | null;
  height_cm?: number | null;
  weight_kg?: number | null;
  waist_cm?: number | null;
  baseline_bp_sys?: number | null;
  baseline_bp_dia?: number | null;
  baseline_pulse?: number | null;
}

export interface PatchRgb {
  r: number;
  g: number;
  b: number;
  weight: number;
}

export interface FrameRgbSample {
  t_ms: number;
  mode: ScanMode;
  r: number;
  g: number;
  b: number;
  patches?: ReadonlyArray<PatchRgb>;
  /** 0..1 fraction of ROI pixels passing skin or fingertip contact gate */
  skin_ratio: number;
  /** Inter-frame ROI centroid shift normalized by ROI width (0..1) */
  motion_px: number;
  /** Mean luminance Y (0..255) inside the active ROI */
  luma_mean: number;
  /** 0..1 fraction of pixels clipped at shadow (<12) or specular glare (>245) */
  clipped_ratio: number;
}

export interface FaceBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SkinProfile {
  cbMin: number;
  cbMax: number;
  crMin: number;
  crMax: number;
  calibratedFrames: number;
}

export interface RoiTrackerState {
  box: FaceBox | null;
  vx: number;
  vy: number;
  lastTms: number | null;
  skin: SkinProfile;
}

export type QualityIssue =
  | 'low_fps'
  | 'too_dark'
  | 'too_bright'
  | 'face_not_centered'
  | 'finger_not_detected'
  | 'excessive_motion'
  | 'low_snr';

export interface ScanQualityReport {
  score: number;
  fps: number;
  snr_db: number;
  acceptable: boolean;
  recommend_finger_fallback: boolean;
  issues: QualityIssue[];
}

export interface PwaFeatures {
  crest_time_ratio: number;
  diastolic_time_ratio: number;
  width_25_ratio: number;
  width_50_ratio: number;
  width_75_ratio: number;
  systolic_area_ratio: number;
  diastolic_decay_ratio: number;
  upstroke_slope: number;
  downstroke_slope: number;
  inflection_point_area: number;
  max_vpg: number;
  min_vpg: number;
  apg_b_a: number;
  apg_c_a: number;
  apg_d_a: number;
  beat_count: number;
}

export interface SehatScanResult {
  mode: ScanMode;
  duration_sec: number;
  pulse_bpm: number | null;
  resp_rate_bpm: number | null;
  hrv_sdnn_ms: number | null;
  hrv_rmssd_ms: number | null;
  stress_index: number | null;
  bp_mode: BpMode;
  bp_risk_band: BpRiskBand | null;
  bp_sys_est: number | null;
  bp_dia_est: number | null;
  bp_uncertainty_mmhg?: number | null;
  bp_model_version?: string | null;
  cardiac_workload: number | null;
  bmi: number | null;
  whtr: number | null;
  absi: number | null;
  pwa: PwaFeatures | null;
  quality: ScanQualityReport;
  waveform: number[];
}

export interface LiveScanSnapshot {
  mode: ScanMode;
  elapsed_sec: number;
  valid_sec: number;
  target_sec: number;
  progress: number;
  provisional_bpm: number | null;
  quality: ScanQualityReport;
  waveform: number[];
  ready: boolean;
}

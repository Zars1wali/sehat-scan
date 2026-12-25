/**
 * SehatYaar.pk Zero-PII Calibration Flywheel Adapter (Tier 2 Bridge).
 *
 * Collects ONLY consented, anonymized 20-feature vascular morphology vectors paired with
 * a ground-truth cuff blood pressure reading & optional pulse oximeter HR — NEVER video,
 * NEVER face images, NEVER patient names, phone numbers, or CNIC.
 *
 * The exported CSV matches the exact schema consumed by:
 *   python ml/train_bp_models.py --clinic-csv sehatyaar_paired_scans.csv
 */
import type { DemographicsInput, ScanMode, SehatScanResult } from '../src/lib/rppg/types.ts';
import { COLD_BP_FEATURE_NAMES } from '../src/lib/rppg/pwa.ts';

export interface GroundTruthCuffReading {
  cuff_bp_sys: number;
  cuff_bp_dia: number;
  oximeter_pulse?: number | null;
  /** Must be explicitly true from a signed/checked patient consent prompt. */
  consent_granted: boolean;
  /** Optional device/lighting bucket for fairness audits across Fitzpatrick III-VI & budget phones. */
  lighting_bucket?: 'bright_daylight' | 'indoor_led' | 'dim' | 'rear_flash';
  skin_tone_band?: 'I-II' | 'III-IV' | 'V-VI';
}

export interface CalibrationFlywheelRecord {
  recorded_at_iso: string;
  mode: ScanMode;
  snr_db: number;
  quality_score: number;
  cuff_bp_sys: number;
  cuff_bp_dia: number;
  oximeter_pulse: number | null;
  lighting_bucket: string;
  skin_tone_band: string;
  features: Record<(typeof COLD_BP_FEATURE_NAMES)[number], number | null>;
}

/** Validates and builds a zero-PII calibration record ready for SehatYaar.pk backend storage. */
export function buildCalibrationRecord(
  result: SehatScanResult,
  demographics: DemographicsInput,
  truth: GroundTruthCuffReading,
): CalibrationFlywheelRecord | null {
  if (!truth.consent_granted) return null;
  if (!result.quality.acceptable || result.pulse_bpm === null || !result.pwa) return null;
  if (truth.cuff_bp_sys < 70 || truth.cuff_bp_sys > 240) return null;
  if (truth.cuff_bp_dia < 40 || truth.cuff_bp_dia >= truth.cuff_bp_sys - 15) return null;

  const bmi = demographics.height_cm && demographics.weight_kg && demographics.height_cm >= 50
    ? Math.round((demographics.weight_kg / ((demographics.height_cm / 100) ** 2)) * 100) / 100
    : result.bmi;
  const genderFemale = demographics.gender === 'female' ? 1 : demographics.gender === 'male' ? 0 : null;

  const p = result.pwa;
  return {
    recorded_at_iso: new Date().toISOString(),
    mode: result.mode,
    snr_db: result.quality.snr_db,
    quality_score: result.quality.score,
    cuff_bp_sys: Math.round(truth.cuff_bp_sys),
    cuff_bp_dia: Math.round(truth.cuff_bp_dia),
    oximeter_pulse: truth.oximeter_pulse ?? null,
    lighting_bucket: truth.lighting_bucket ?? (result.mode === 'finger' ? 'rear_flash' : 'indoor_led'),
    skin_tone_band: truth.skin_tone_band ?? 'unspecified',
    features: {
      pulse_bpm: result.pulse_bpm,
      hrv_sdnn_ms: result.hrv_sdnn_ms,
      age_years: demographics.age_years ?? null,
      bmi: bmi ?? null,
      gender_female: genderFemale,
      crest_time_ratio: p.crest_time_ratio,
      diastolic_time_ratio: p.diastolic_time_ratio,
      width_25_ratio: p.width_25_ratio,
      width_50_ratio: p.width_50_ratio,
      width_75_ratio: p.width_75_ratio,
      systolic_area_ratio: p.systolic_area_ratio,
      diastolic_decay_ratio: p.diastolic_decay_ratio,
      upstroke_slope: p.upstroke_slope,
      downstroke_slope: p.downstroke_slope,
      inflection_point_area: p.inflection_point_area,
      max_vpg: p.max_vpg,
      min_vpg: p.min_vpg,
      apg_b_a: p.apg_b_a,
      apg_c_a: p.apg_c_a,
      apg_d_a: p.apg_d_a,
    },
  };
}

export const CALIBRATION_CSV_HEADER = [
  'recorded_at_iso',
  'mode',
  'snr_db',
  'quality_score',
  'cuff_bp_sys',
  'cuff_bp_dia',
  'oximeter_pulse',
  'lighting_bucket',
  'skin_tone_band',
  ...COLD_BP_FEATURE_NAMES,
].join(',');

/** Serializes an array of zero-PII records into a CSV string consumable by `ml/train_bp_models.py --clinic-csv`. */
export function serializeCalibrationCsv(records: ReadonlyArray<CalibrationFlywheelRecord>): string {
  const lines = [CALIBRATION_CSV_HEADER];
  for (const r of records) {
    const vals = [
      r.recorded_at_iso,
      r.mode,
      r.snr_db,
      r.quality_score,
      r.cuff_bp_sys,
      r.cuff_bp_dia,
      r.oximeter_pulse ?? '',
      r.lighting_bucket,
      r.skin_tone_band,
      ...COLD_BP_FEATURE_NAMES.map((k) => r.features[k] ?? ''),
    ];
    lines.push(vals.join(','));
  }
  return lines.join('\n') + '\n';
}

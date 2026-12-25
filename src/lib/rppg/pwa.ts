/**
 * Shared 20-feature vascular morphology extractor (PWA / VPG / APG) for Sehat Scan.
 * Kept bit-identical with `ml/features.py` to guarantee zero train/serve skew between
 * VitalDB (CC-BY-4.0) offline training and 100% on-device browser inference.
 */
import type { DemographicsInput, PwaFeatures } from './types.ts';
import { medianOf } from './math.ts';

const round2 = (v: number) => Math.round(v * 100) / 100;
const round4 = (v: number) => Math.round(v * 10000) / 10000;
const clamp = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/** Fixed column ordering for Cold-Start BP GBDT models (20 features). */
export const COLD_BP_FEATURE_NAMES = [
  'pulse_bpm',
  'hrv_sdnn_ms',
  'age_years',
  'bmi',
  'gender_female',
  'crest_time_ratio',
  'diastolic_time_ratio',
  'width_25_ratio',
  'width_50_ratio',
  'width_75_ratio',
  'systolic_area_ratio',
  'diastolic_decay_ratio',
  'upstroke_slope',
  'downstroke_slope',
  'inflection_point_area',
  'max_vpg',
  'min_vpg',
  'apg_b_a',
  'apg_c_a',
  'apg_d_a',
] as const;

/** Fixed column ordering for 1-Cuff Calibrated Delta BP GBDT models (18 features). */
export const CALIBRATED_DELTA_FEATURE_NAMES = [
  'base_sbp',
  'base_dbp',
  'delta_hr',
  'crest_time_ratio',
  'diastolic_time_ratio',
  'width_25_ratio',
  'width_50_ratio',
  'width_75_ratio',
  'systolic_area_ratio',
  'diastolic_decay_ratio',
  'upstroke_slope',
  'downstroke_slope',
  'inflection_point_area',
  'max_vpg',
  'min_vpg',
  'apg_b_a',
  'apg_c_a',
  'apg_d_a',
] as const;

/** Width of normalized 64-point beat template at amplitude threshold `level` (0..1). */
function widthAtLevel(accum: Float64Array, peakIdx: number, level: number): number {
  const n = accum.length;
  let left = 0;
  for (let t = peakIdx; t >= 0; t -= 1) {
    if (accum[t] <= level) {
      left = t;
      break;
    }
  }
  let right = n - 1;
  for (let t = peakIdx; t < n; t += 1) {
    if (accum[t] <= level) {
      right = t;
      break;
    }
  }
  return (right - left) / (n - 1);
}

/** Smooth 5-point Savitzky-Golay 1st derivative (VPG) and 2nd derivative (APG). */
function computeSavGolDerivatives(y: Float64Array): { vpg: Float64Array; apg: Float64Array } {
  const n = y.length;
  const vpg = new Float64Array(n);
  const apg = new Float64Array(n);
  const at = (idx: number) => y[idx < 0 ? 0 : idx >= n ? n - 1 : idx];
  for (let i = 0; i < n; i += 1) {
    const ym2 = at(i - 2);
    const ym1 = at(i - 1);
    const y0 = at(i);
    const yp1 = at(i + 1);
    const yp2 = at(i + 2);
    vpg[i] = (-2 * ym2 - ym1 + yp1 + 2 * yp2) / 10;
    apg[i] = (2 * ym2 - ym1 - 2 * y0 - ym1 + 2 * yp2) / 7;
  }
  return { vpg, apg };
}

/**
 * Builds an ensemble-averaged 64-point cardiac pulse template and extracts 15 morphological
 * PWA / VPG / APG biomarkers (plus `beat_count`). Matches `ml/features.py` identically.
 */
export function extractPwaFeatures(
  bvp: Float64Array,
  peakIndices: ReadonlyArray<number>,
  fsHz = 30,
): PwaFeatures | null {
  if (peakIndices.length < 8) return null;

  const beatLens: number[] = [];
  for (let i = 1; i < peakIndices.length; i += 1) {
    const d = peakIndices[i] - peakIndices[i - 1];
    if (d >= Math.round(fsHz * 0.35) && d <= Math.round(fsHz * 1.45)) beatLens.push(d);
  }
  if (beatLens.length < 6) return null;

  const medLen = Math.round(medianOf(beatLens));
  const templateLen = 64;
  const accum = new Float64Array(templateLen);
  let validBeats = 0;

  for (let i = 1; i < peakIndices.length - 1; i += 1) {
    const prevP = peakIndices[i - 1];
    const currP = peakIndices[i];
    const nextP = peakIndices[i + 1];
    const beatLen = nextP - currP;
    if (Math.abs(beatLen - medLen) > medLen * 0.25) continue;

    // Locate systolic foot (minimum between prevP and currP)
    let foot = Math.max(0, currP - Math.round(medLen * 0.45));
    let footVal = bvp[foot];
    for (let k = foot; k < currP; k += 1) {
      if (bvp[k] < footVal) {
        footVal = bvp[k];
        foot = k;
      }
    }
    const end = Math.min(bvp.length - 1, foot + beatLen);
    if (end - foot < 8) continue;

    let lo = Infinity;
    let hi = -Infinity;
    for (let k = foot; k <= end; k += 1) {
      if (bvp[k] < lo) lo = bvp[k];
      if (bvp[k] > hi) hi = bvp[k];
    }
    const amp = hi - lo;
    if (amp < 1e-8) continue;

    for (let t = 0; t < templateLen; t += 1) {
      const pos = foot + (t / (templateLen - 1)) * (end - foot);
      const i0 = Math.floor(pos);
      const i1 = Math.min(end, i0 + 1);
      const f = pos - i0;
      const v = (bvp[i0] + f * (bvp[i1] - bvp[i0]) - lo) / amp;
      accum[t] += v;
    }
    validBeats += 1;
  }

  if (validBeats < 6) return null;
  for (let t = 0; t < templateLen; t += 1) accum[t] /= validBeats;

  // Re-normalize ensemble template to exact [0, 1] so derivatives are amplitude-invariant
  let tLo = Infinity;
  let tHi = -Infinity;
  for (let t = 0; t < templateLen; t += 1) {
    if (accum[t] < tLo) tLo = accum[t];
    if (accum[t] > tHi) tHi = accum[t];
  }
  const tAmp = tHi - tLo || 1;
  for (let t = 0; t < templateLen; t += 1) accum[t] = (accum[t] - tLo) / tAmp;

  let peakIdx = 0;
  for (let t = 1; t < templateLen; t += 1) {
    if (accum[t] > accum[peakIdx]) peakIdx = t;
  }
  const crestTimeRatio = clamp(peakIdx / (templateLen - 1), 0.08, 0.65);
  const diastolicTimeRatio = 1 - crestTimeRatio;
  const upstrokeSlope = accum[peakIdx] / crestTimeRatio;
  const downstrokeSlope = (accum[peakIdx] - accum[templateLen - 1]) / Math.max(0.1, diastolicTimeRatio);

  const width25 = widthAtLevel(accum, peakIdx, 0.25);
  const width50 = widthAtLevel(accum, peakIdx, 0.50);
  const width75 = widthAtLevel(accum, peakIdx, 0.75);

  let totalArea = 0;
  let sysArea = 0;
  let tailArea = 0;
  for (let t = 0; t < templateLen; t += 1) {
    const v = accum[t];
    totalArea += v;
    if (t <= peakIdx) sysArea += v;
    if (t >= Math.floor(templateLen / 2)) tailArea += v;
  }
  const denomArea = totalArea > 1e-6 ? totalArea : 1;
  const systolicAreaRatio = sysArea / denomArea;
  const diastolicDecayRatio = tailArea / denomArea;
  const inflectionPointArea = (denomArea - sysArea) / Math.max(1e-6, sysArea);

  // VPG (1st derivative) and APG (2nd derivative) landmarks
  const { vpg, apg } = computeSavGolDerivatives(accum);
  let maxVpg = -Infinity;
  let minVpg = Infinity;
  for (let t = 0; t < templateLen; t += 1) {
    if (vpg[t] > maxVpg) maxVpg = vpg[t];
    if (vpg[t] < minVpg) minVpg = vpg[t];
  }

  let aIdx = 1;
  const aEnd = Math.min(templateLen - 2, Math.max(2, peakIdx));
  for (let t = 2; t <= aEnd; t += 1) {
    if (apg[t] > apg[aIdx]) aIdx = t;
  }
  const aVal = apg[aIdx];

  let apgBA = 0;
  let apgCA = 0;
  let apgDA = 0;
  if (aVal > 1e-6) {
    let bIdx = Math.min(templateLen - 2, aIdx + 1);
    const bEnd = Math.min(templateLen - 2, peakIdx + 6);
    for (let t = bIdx + 1; t <= bEnd; t += 1) {
      if (apg[t] < apg[bIdx]) bIdx = t;
    }
    let cIdx = Math.min(templateLen - 2, bIdx + 1);
    const cEnd = Math.min(templateLen - 2, bIdx + 14);
    for (let t = cIdx + 1; t <= cEnd; t += 1) {
      if (apg[t] > apg[cIdx]) cIdx = t;
    }
    let dIdx = Math.min(templateLen - 2, cIdx + 1);
    const dEnd = Math.min(templateLen - 2, cIdx + 14);
    for (let t = dIdx + 1; t <= dEnd; t += 1) {
      if (apg[t] < apg[dIdx]) dIdx = t;
    }
    apgBA = clamp(apg[bIdx] / aVal, -3, 1);
    apgCA = clamp(apg[cIdx] / aVal, -2, 2);
    apgDA = clamp(apg[dIdx] / aVal, -3, 1);
  }

  return {
    crest_time_ratio: round4(crestTimeRatio),
    diastolic_time_ratio: round4(diastolicTimeRatio),
    width_25_ratio: round4(width25),
    width_50_ratio: round4(width50),
    width_75_ratio: round4(width75),
    systolic_area_ratio: round4(systolicAreaRatio),
    diastolic_decay_ratio: round4(diastolicDecayRatio),
    upstroke_slope: round2(upstrokeSlope),
    downstroke_slope: round2(downstrokeSlope),
    inflection_point_area: round4(clamp(inflectionPointArea, 0, 12)),
    max_vpg: round4(maxVpg),
    min_vpg: round4(minVpg),
    apg_b_a: round4(apgBA),
    apg_c_a: round4(apgCA),
    apg_d_a: round4(apgDA),
    beat_count: validBeats,
  };
}

/** Builds the fixed-order 20-element cold-start feature vector (`NaN` for missing fields). */
export function buildColdBpFeatures(
  pulseBpm: number,
  hrvSdnnMs: number | null,
  pwa: PwaFeatures,
  demo?: DemographicsInput,
): Float64Array {
  const age = demo?.age_years && demo.age_years > 0 ? demo.age_years : Number.NaN;
  const bmi = demo?.height_cm && demo?.weight_kg && demo.height_cm >= 50 && demo.weight_kg >= 5
    ? demo.weight_kg / ((demo.height_cm / 100) ** 2)
    : Number.NaN;
  const genderFemale = demo?.gender === 'female' ? 1 : demo?.gender === 'male' ? 0 : Number.NaN;
  const hrv = hrvSdnnMs !== null && Number.isFinite(hrvSdnnMs) ? hrvSdnnMs : Number.NaN;

  return Float64Array.from([
    pulseBpm,
    hrv,
    age,
    bmi,
    genderFemale,
    pwa.crest_time_ratio,
    pwa.diastolic_time_ratio,
    pwa.width_25_ratio,
    pwa.width_50_ratio,
    pwa.width_75_ratio,
    pwa.systolic_area_ratio,
    pwa.diastolic_decay_ratio,
    pwa.upstroke_slope,
    pwa.downstroke_slope,
    pwa.inflection_point_area,
    pwa.max_vpg,
    pwa.min_vpg,
    pwa.apg_b_a,
    pwa.apg_c_a,
    pwa.apg_d_a,
  ]);
}

/** Builds the fixed-order 18-element 1-cuff calibrated delta feature vector. */
export function buildCalibratedDeltaFeatures(
  baseSys: number,
  baseDia: number,
  deltaHr: number,
  pwa: PwaFeatures,
): Float64Array {
  return Float64Array.from([
    baseSys,
    baseDia,
    deltaHr,
    pwa.crest_time_ratio,
    pwa.diastolic_time_ratio,
    pwa.width_25_ratio,
    pwa.width_50_ratio,
    pwa.width_75_ratio,
    pwa.systolic_area_ratio,
    pwa.diastolic_decay_ratio,
    pwa.upstroke_slope,
    pwa.downstroke_slope,
    pwa.inflection_point_area,
    pwa.max_vpg,
    pwa.min_vpg,
    pwa.apg_b_a,
    pwa.apg_c_a,
    pwa.apg_d_a,
  ]);
}

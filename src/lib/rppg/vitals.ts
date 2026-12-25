/**
 * Multi-estimator vital signs & honest optical BP screening module.
 * Estimates Pulse, Breathing Rate, HRV (SDNN/RMSSD), Baevsky Mental Stress Index,
 * Anthropometrics (BMI, WHtR, ABSI), and Calibrated-Trend / Screening-Band BP.
 */
import type {
  BpMode,
  BpRiskBand,
  DemographicsInput,
  FrameRgbSample,
  PwaFeatures,
  SehatScanResult,
} from './types.ts';
import {
  designButterworthBandpass,
  detrendMovingAverage,
  filtfiltBiquad,
  findPeakFrequencyHz,
  meanOf,
  medianOf,
  resampleUniformLinear,
  stdOf,
  welchPsd,
} from './math.ts';
import { detectIbiPeaks, extractBvpChrom, extractBvpFinger, extractBvpGreen, extractBvpPos } from './dsp.ts';
import { computePeakToMedianRatio, computeSpectralSnrDb, evaluateScanQuality } from './quality.ts';

const TARGET_FS = 30;
const round1 = (v: number) => Math.round(v * 10) / 10;
const round2 = (v: number) => Math.round(v * 100) / 100;

/** Computes normalized Baevsky Autonomic Stress Index mapped cleanly onto 0..100. */
function computeBaevskyStress(cleanIbiMs: ReadonlyArray<number>): number | null {
  if (cleanIbiMs.length < 10) return null;
  const minMs = Math.min(...cleanIbiMs);
  const maxMs = Math.max(...cleanIbiMs);
  const mxdmnSec = Math.max(0.03, (maxMs - minMs) / 1000);

  // 50 ms histogram bins to locate mode (Mo) and mode amplitude (AMo %)
  const binCounts = new Map<number, number>();
  let topBin = Math.round(medianOf(cleanIbiMs) / 50) * 50;
  let topCount = 0;
  for (const v of cleanIbiMs) {
    const b = Math.round(v / 50) * 50;
    const c = (binCounts.get(b) || 0) + 1;
    binCounts.set(b, c);
    if (c > topCount) {
      topCount = c;
      topBin = b;
    }
  }
  const amoPct = (topCount / cleanIbiMs.length) * 100;
  const moSec = Math.max(0.3, topBin / 1000);
  const rawSi = amoPct / (2 * moSec * mxdmnSec); // typical adult resting SI ~ 40..450
  // Log-monotonic mapping: SI=50 → ~25 (low), SI=150 → ~50 (moderate), SI=450+ → ~80–95 (elevated)
  const scaled = Math.round(Math.max(5, Math.min(100, (Math.log(Math.max(15, rawSi)) - 2.6) * 24)));
  return scaled;
}

/**
 * Extracts Breathing Rate (9..30 breaths/min) via Karlen/Charlton Smart Fusion (IEEE TBME 2013):
 *  1) Respiratory Induced Amplitude Variation (RIAV) of cardiac pulse peaks
 *  2) Respiratory Sinus Arrhythmia (RSA / RIFV) of beat-to-beat intervals
 *  3) Rolling 1.0 s RMS amplitude envelope of illumination-cancelled BVP
 *  4) Low-frequency baseline modulation (RIIV) of the raw optical trace (finger mode only)
 * Rejects the ~0.10 Hz Mayer vasomotor wave (`>= 0.14 Hz` floor) and suppresses noisy guesses.
 */
function extractRespirationRate(
  rawGreen: Float64Array,
  primaryBvp: Float64Array,
  peakTimesSec: ReadonlyArray<number>,
  peakAmps: ReadonlyArray<number>,
  cleanIbiTimesSec: ReadonlyArray<number>,
  cleanIbiMs: ReadonlyArray<number>,
  durationSec: number,
): number | null {
  if (durationSec < 12) return null;

  const respFs = 4;
  const respFilter = designButterworthBandpass(0.14, 0.52, respFs);
  const candidates: Array<{ bpm: number; prominence: number }> = [];

  const analyzeSeries = (tSec: ReadonlyArray<number>, vals: ReadonlyArray<number>) => {
    if (tSec.length < 10) return;
    const tMs = new Float64Array(tSec.length);
    const vArr = new Float64Array(vals.length);
    for (let i = 0; i < tSec.length; i += 1) {
      tMs[i] = tSec[i] * 1000;
      vArr[i] = vals[i];
    }
    const uniform = resampleUniformLinear(tMs, vArr, respFs);
    if (uniform.length < respFs * 10) return;
    const det = detrendMovingAverage(uniform, respFs * 8);
    const filt = filtfiltBiquad(det, respFilter);
    const psd = welchPsd(filt, respFs, Math.min(filt.length, respFs * 16), 512);
    const peak = findPeakFrequencyHz(psd, 0.14, 0.52, false);
    if (peak.freqHz <= 0) return;

    let totalBand = 0;
    let count = 0;
    for (let k = 0; k < psd.freqs.length; k += 1) {
      if (psd.freqs[k] >= 0.14 && psd.freqs[k] <= 0.52) {
        totalBand += psd.power[k];
        count += 1;
      }
    }
    const meanFloor = count > 0 ? totalBand / count : 1e-12;
    const prominence = peak.peakPower / Math.max(1e-18, meanFloor);
    if (prominence >= 1.55) candidates.push({ bpm: peak.freqHz * 60, prominence });
  };

  // 1) RIAV (peak amplitude modulation of illumination-cancelled BVP)
  analyzeSeries(peakTimesSec, peakAmps);
  // 2) RSA (inter-beat interval modulation — illumination-invariant)
  analyzeSeries(cleanIbiTimesSec, cleanIbiMs);
  // 3) 1.0 s rolling RMS amplitude envelope of illumination-cancelled BVP sampled at 4 Hz
  if (primaryBvp.length >= TARGET_FS * 12) {
    const half = Math.floor(TARGET_FS / 2);
    const step = Math.round(TARGET_FS / respFs);
    const envT: number[] = [];
    const envV: number[] = [];
    for (let i = 0; i < primaryBvp.length; i += step) {
      const lo = Math.max(0, i - half);
      const hi = Math.min(primaryBvp.length, i + half);
      let sq = 0;
      for (let k = lo; k < hi; k += 1) sq += primaryBvp[k] * primaryBvp[k];
      envT.push(i / TARGET_FS);
      envV.push(Math.sqrt(sq / Math.max(1, hi - lo)));
    }
    analyzeSeries(envT, envV);
  }
  // 4) Direct baseline RIIV only in rear-camera finger mode (ambient room flicker is blocked by fingertip)
  if (rawGreen.length >= TARGET_FS * 12) {
    const rawT: number[] = [];
    const rawV: number[] = [];
    const step = Math.round(TARGET_FS / respFs);
    for (let i = 0; i < rawGreen.length; i += step) {
      rawT.push(i / TARGET_FS);
      rawV.push(rawGreen[i]);
    }
    analyzeSeries(rawT, rawV);
  }

  if (candidates.length === 0) return null;
  candidates.sort((a, b) => b.prominence - a.prominence);

  // Smart Fusion agreement check
  let rawResp: number | null = null;
  if (candidates.length >= 3 && stdOf(candidates.map((c) => c.bpm)) <= 3.5) {
    let wSum = 0;
    let num = 0;
    for (const c of candidates) {
      num += c.bpm * c.prominence;
      wSum += c.prominence;
    }
    rawResp = num / wSum;
  } else if (candidates.length >= 2) {
    let bestDiff = Infinity;
    let pair: [number, number] | null = null;
    for (let i = 0; i < candidates.length; i += 1) {
      for (let j = i + 1; j < candidates.length; j += 1) {
        const diff = Math.abs(candidates[i].bpm - candidates[j].bpm);
        if (diff <= 3.5 && diff < bestDiff) {
          bestDiff = diff;
          pair = [i, j];
        }
      }
    }
    if (pair) {
      const a = candidates[pair[0]];
      const b = candidates[pair[1]];
      rawResp = (a.bpm * a.prominence + b.bpm * b.prominence) / (a.prominence + b.prominence);
    } else if (candidates[0].prominence >= 2.35) {
      rawResp = candidates[0].bpm;
    }
  } else if (candidates[0].prominence >= 2.35) {
    rawResp = candidates[0].bpm;
  }

  if (rawResp === null) return null;
  return Math.max(9, Math.min(30, Math.round(rawResp)));
}

/** Builds an ensemble-averaged cardiac pulse beat template to extract Pulse Wave Analysis (PWA) features. */
export function extractPwaFeatures(
  bvp: Float64Array,
  peakIndices: ReadonlyArray<number>,
  fsHz = TARGET_FS,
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

    let lo = Infinity; let hi = -Infinity;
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

  let peakIdx = 0;
  for (let t = 1; t < templateLen; t += 1) {
    if (accum[t] > accum[peakIdx]) peakIdx = t;
  }
  const crestTimeRatio = Math.max(0.08, Math.min(0.65, peakIdx / (templateLen - 1)));
  const upstrokeSlope = peakIdx > 0 ? accum[peakIdx] / crestTimeRatio : 1;

  // Pulse width at 50% amplitude
  let left50 = 0;
  for (let t = peakIdx; t >= 0; t -= 1) {
    if (accum[t] <= 0.5) { left50 = t; break; }
  }
  let right50 = templateLen - 1;
  for (let t = peakIdx; t < templateLen; t += 1) {
    if (accum[t] <= 0.5) { right50 = t; break; }
  }
  const width50Ratio = (right50 - left50) / (templateLen - 1);

  // Diastolic tail area ratio (second half vs full cycle)
  let totalArea = 0; let tailArea = 0;
  for (let t = 0; t < templateLen; t += 1) {
    totalArea += accum[t];
    if (t >= Math.floor(templateLen / 2)) tailArea += accum[t];
  }
  const diastolicDecayRatio = totalArea > 1e-6 ? tailArea / totalArea : 0.4;

  return {
    crest_time_ratio: round2(crestTimeRatio),
    width_50_ratio: round2(width50Ratio),
    diastolic_decay_ratio: round2(diastolicDecayRatio),
    upstroke_slope: round2(upstrokeSlope),
    beat_count: validBeats,
  };
}

/** Deterministic anthropometric indices (BMI, Waist-to-Height Ratio, A Body Shape Index). */
export function computeAnthropometrics(demo?: DemographicsInput): {
  bmi: number | null;
  whtr: number | null;
  absi: number | null;
} {
  if (!demo?.height_cm || !demo?.weight_kg || demo.height_cm < 50 || demo.weight_kg < 5) {
    return { bmi: null, whtr: null, absi: null };
  }
  const hM = demo.height_cm / 100;
  const bmi = round1(demo.weight_kg / (hM * hM));

  // Use measured waist if provided, else validated demographic BMI regression
  const waistCm = demo.waist_cm && demo.waist_cm > 30
    ? demo.waist_cm
    : Math.max(50, Math.min(165,
      (demo.gender === 'female' ? 18.5 : 22.8)
      + 2.25 * bmi
      + 0.16 * (demo.age_years ?? 35),
    ));
  const whtr = round2(waistCm / demo.height_cm);
  const waistM = waistCm / 100;
  const absi = Math.round((waistM / (Math.pow(bmi, 2 / 3) * Math.sqrt(hM))) * 10000) / 10000;
  return { bmi, whtr, absi };
}

/**
 * Cuffless optical BP estimator:
 *  - Calibrated Trend Mode (`baseline_bp_sys` + `baseline_bp_dia` provided): estimates relative
 *    delta using arterial stiffness PWA features (crest time, upstroke slope) + heart-rate coupling.
 *  - Uncalibrated Screening Mode: computes a physiologically bounded AI screening estimate
 *    from demographic norms (age, gender, BMI) + resting HR + PWA stiffness, clearly tagged
 *    `uncalibrated_screening` (always confirm with a medical BP cuff).
 */
function estimateOpticalBp(
  pulseBpm: number | null,
  pwa: PwaFeatures | null,
  snrDb: number,
  demo?: DemographicsInput,
): {
  bp_mode: BpMode;
  bp_risk_band: BpRiskBand | null;
  bp_sys_est: number | null;
  bp_dia_est: number | null;
  cardiac_workload: number | null;
} {
  const hasBaseline = Boolean(
    demo?.baseline_bp_sys && demo?.baseline_bp_dia
    && demo.baseline_bp_sys >= 70 && demo.baseline_bp_sys <= 240
    && demo.baseline_bp_dia >= 40 && demo.baseline_bp_dia < demo.baseline_bp_sys,
  );

  if (pulseBpm === null || snrDb < -1.5) {
    return {
      bp_mode: hasBaseline ? 'calibrated_trend' : 'uncalibrated_screening',
      bp_risk_band: null,
      bp_sys_est: null,
      bp_dia_est: null,
      cardiac_workload: null,
    };
  }

  // Windkessel MAP + Pulse Pressure features from PWA:
  // Faster systolic crest time & steeper upstroke reflect arterial stiffness (PP);
  // diastolic decay & pulse width reflect systemic vascular resistance (MAP).
  const stiffnessScore = pwa
    ? (0.28 - pwa.crest_time_ratio) * 32 + (pwa.upstroke_slope - 3.6) * 2.5
    : 0;
  const resistanceShift = pwa
    ? (pwa.diastolic_decay_ratio - 0.42) * 18 + (pwa.width_50_ratio - 0.34) * 12
    : 0;

  if (hasBaseline) {
    const baseSys = demo!.baseline_bp_sys!;
    const baseDia = demo!.baseline_bp_dia!;
    const basePulse = demo?.baseline_pulse ?? 74;
    const hrDelta = pulseBpm - basePulse;
    const basePP = Math.max(25, baseSys - baseDia);
    const baseMAP = baseDia + basePP / 3;

    const deltaMAP = Math.max(-16, Math.min(22, 0.24 * hrDelta + resistanceShift * 0.45 + stiffnessScore * 0.35));
    const deltaPP = Math.max(-10, Math.min(18, stiffnessScore * 0.65 + 0.12 * hrDelta));

    const sbp = Math.round(Math.max(75, Math.min(220, baseMAP + deltaMAP + (2 / 3) * (basePP + deltaPP))));
    const dbp = Math.round(Math.max(45, Math.min(sbp - 18, baseMAP + deltaMAP - (1 / 3) * (basePP + deltaPP))));
    const band: BpRiskBand = (sbp >= 140 || dbp >= 90)
      ? 'elevated_verify_with_cuff'
      : (sbp >= 130 || dbp >= 85)
        ? 'borderline_check_cuff'
        : 'normal_likely';

    return {
      bp_mode: 'calibrated_trend',
      bp_risk_band: band,
      bp_sys_est: sbp,
      bp_dia_est: dbp,
      cardiac_workload: Math.round((pulseBpm * sbp) / 60),
    };
  }

  // Uncalibrated screening estimate via Windkessel MAP + PP model (bounded demographic norm + HR + PWA)
  const age = demo?.age_years ?? 35;
  const genderOffset = demo?.gender === 'female' ? -2.5 : 0;
  const bmi = demo?.height_cm && demo?.weight_kg
    ? demo.weight_kg / ((demo.height_cm / 100) ** 2)
    : 24;
  const ageDelta = Math.max(-6, (age - 35) * 0.35);
  const bmiDelta = Math.max(-5, (bmi - 23) * 0.9);
  const hrDelta = (pulseBpm - 72) * 0.28;

  const baseMAP = 90 + genderOffset + ageDelta * 0.65 + bmiDelta * 0.75 + hrDelta * 0.45;
  const basePP = 42 + Math.max(-4, (age - 35) * 0.22) + stiffnessScore * 0.55 + hrDelta * 0.10;

  const sbp = Math.round(Math.max(95, Math.min(165, baseMAP + (2 / 3) * basePP)));
  const dbp = Math.round(Math.max(60, Math.min(105, Math.min(sbp - 20, baseMAP - (1 / 3) * basePP))));

  const band: BpRiskBand = (sbp >= 140 || dbp >= 90)
    ? 'elevated_verify_with_cuff'
    : (sbp >= 130 || dbp >= 85)
      ? 'borderline_check_cuff'
      : 'normal_likely';

  return {
    bp_mode: 'uncalibrated_screening',
    bp_risk_band: band,
    bp_sys_est: sbp,
    bp_dia_est: dbp,
    cardiac_workload: Math.round((pulseBpm * sbp) / 60),
  };
}

/** End-to-end vital signs estimation over a sequence of RGB camera samples. */
export function estimateVitals(
  samples: ReadonlyArray<FrameRgbSample>,
  demographics?: DemographicsInput,
): SehatScanResult {
  const mode = samples.length > 0 ? samples[samples.length - 1].mode : 'face';
  const durationSec = samples.length >= 2
    ? round1((samples[samples.length - 1].t_ms - samples[0].t_ms) / 1000)
    : 0;
  const anthro = computeAnthropometrics(demographics);

  if (samples.length < 90 || durationSec < 4) {
    const quality = evaluateScanQuality(samples, -20, 0);
    return {
      mode, duration_sec: durationSec,
      pulse_bpm: null, resp_rate_bpm: null, hrv_sdnn_ms: null, hrv_rmssd_ms: null, stress_index: null,
      bp_mode: demographics?.baseline_bp_sys ? 'calibrated_trend' : 'uncalibrated_screening',
      bp_risk_band: null, bp_sys_est: null, bp_dia_est: null, cardiac_workload: null,
      ...anthro, pwa: null, quality, waveform: [],
    };
  }

  // Trim first 2.0 s of camera auto-exposure warm-up ramp once scan is long enough
  const startTms = samples.length > 0 ? samples[0].t_ms : 0;
  const activeSamples = durationSec >= 12
    ? samples.filter((s) => s.t_ms >= startTms + 2000)
    : samples;
  const effective = activeSamples.length >= 90 ? activeSamples : samples;

  const n = effective.length;
  const tMs = new Float64Array(n);
  const rawR = new Float64Array(n);
  const rawG = new Float64Array(n);
  const rawB = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    tMs[i] = effective[i].t_ms;
    rawR[i] = effective[i].r;
    rawG[i] = effective[i].g;
    rawB[i] = effective[i].b;
  }

  const uR = resampleUniformLinear(tMs, rawR, TARGET_FS);
  const uG = resampleUniformLinear(tMs, rawG, TARGET_FS);
  const uB = resampleUniformLinear(tMs, rawB, TARGET_FS);

  const cardiacFilter = designButterworthBandpass(0.78, 3.50, TARGET_FS);

  let primaryBvp: Float64Array;
  if (mode === 'finger') {
    primaryBvp = filtfiltBiquad(extractBvpFinger(uR, uG, TARGET_FS), cardiacFilter);
  } else {
    const pos = filtfiltBiquad(extractBvpPos(uR, uG, uB, TARGET_FS), cardiacFilter);
    const chrom = filtfiltBiquad(extractBvpChrom(uR, uG, uB, TARGET_FS), cardiacFilter);
    const green = filtfiltBiquad(extractBvpGreen(uG, TARGET_FS), cardiacFilter);

    const scoreCandidate = (sig: Float64Array) => {
      const p = welchPsd(sig, TARGET_FS, Math.min(sig.length, 300), 2048);
      const pk = findPeakFrequencyHz(p, 0.78, 3.50, true);
      const s = computeSpectralSnrDb(p, pk.freqHz, 0.78, 3.50);
      return { sig, bpm: pk.freqHz * 60, snr: s };
    };
    const cPos = scoreCandidate(pos);
    const cChrom = scoreCandidate(chrom);
    const cGreen = scoreCandidate(green);

    // Multi-ROI SNR-weighted POS fusion (DistancePPG / Kumar et al. 2015 + Wang et al. 2017)
    let cMultiPos: { sig: Float64Array; bpm: number; snr: number } | null = null;
    const patchFrames = effective.filter((s) => s.patches && s.patches.length === 3).length;
    if (patchFrames >= effective.length * 0.8) {
      const globalT0 = effective[0].t_ms;
      const globalTEnd = effective[effective.length - 1].t_ms;
      const patchCands: Array<{ sig: Float64Array; bpm: number; snr: number }> = [];
      for (let pIdx = 0; pIdx < 3; pIdx += 1) {
        const pt: number[] = [];
        const pr: number[] = [];
        const pg: number[] = [];
        const pb: number[] = [];
        for (const s of effective) {
          const p = s.patches?.[pIdx];
          if (p && p.weight > 0) {
            pt.push(s.t_ms);
            pr.push(p.r);
            pg.push(p.g);
            pb.push(p.b);
          }
        }
        if (pt.length < 90 || Math.abs(pt[0] - globalT0) > 60 || Math.abs(pt[pt.length - 1] - globalTEnd) > 60) {
          continue;
        }
        const ptArr = Float64Array.from(pt);
        const upR = resampleUniformLinear(ptArr, Float64Array.from(pr), TARGET_FS);
        const upG = resampleUniformLinear(ptArr, Float64Array.from(pg), TARGET_FS);
        const upB = resampleUniformLinear(ptArr, Float64Array.from(pb), TARGET_FS);
        if (upR.length !== uR.length) continue;
        const pBvp = filtfiltBiquad(extractBvpPos(upR, upG, upB, TARGET_FS), cardiacFilter);
        patchCands.push(scoreCandidate(pBvp));
      }

      if (patchCands.length >= 2) {
        const bestPatchSnr = Math.max(...patchCands.map((p) => p.snr));
        const kept = patchCands.filter((p) => p.snr >= -3.5 || bestPatchSnr < -3.5);
        if (kept.length >= 1) {
          const fused = new Float64Array(uR.length);
          let wSum = 0;
          for (const p of kept) {
            const w = Math.pow(Math.max(0.05, p.snr + 3.0), 2);
            const sd = stdOf(p.sig) || 1;
            for (let i = 0; i < uR.length; i += 1) fused[i] += w * (p.sig[i] / sd);
            wSum += w;
          }
          if (wSum > 0) {
            for (let i = 0; i < uR.length; i += 1) fused[i] /= wSum;
            cMultiPos = scoreCandidate(fused);
          }
        }
      }
    }

    // Prefer illumination/motion-safe POS/CHROM/Multi-ROI; only let Green win when very still and clearly stronger
    const avgMotion = meanOf(effective.map((s) => s.motion_px));
    const motionSafe = cMultiPos ? [cPos, cChrom, cMultiPos] : [cPos, cChrom];
    motionSafe.sort((a, b) => b.snr - a.snr);
    const bestMotionSafe = motionSafe[0];
    const useGreen = avgMotion <= 0.02
      && cGreen.bpm >= 54 && cGreen.bpm <= 150
      && cGreen.snr >= bestMotionSafe.snr + 1.5;
    primaryBvp = useGreen ? cGreen.sig : bestMotionSafe.sig;
  }

  const psd = welchPsd(primaryBvp, TARGET_FS, Math.min(primaryBvp.length, 300), 2048);
  const peak = findPeakFrequencyHz(psd, 0.78, 3.50, true);
  const psdBpm = peak.freqHz * 60;
  const snrDb = computeSpectralSnrDb(psd, peak.freqHz, 0.78, 3.50);
  const peakToMedian = computePeakToMedianRatio(psd, peak.peakPower, 0.78, 3.50);

  const ibi = detectIbiPeaks(primaryBvp, TARGET_FS);
  const ibiBpm = ibi.cleanIbiMs.length >= 4 ? 60000 / medianOf(ibi.cleanIbiMs) : null;

  // Score agreement strictly between the winning estimator's own PSD peak and IBI beats
  const estDiff = ibiBpm !== null ? Math.abs(psdBpm - ibiBpm) : 0;
  const quality = evaluateScanQuality(effective, snrDb, estDiff, peakToMedian);

  // Downsample normalized BVP waveform (last ~8s, max 160 points) for UI sparkline
  const tailLen = Math.min(primaryBvp.length, TARGET_FS * 8);
  const tailStart = primaryBvp.length - tailLen;
  const tailStd = stdOf(primaryBvp.subarray(tailStart)) || 1;
  const stride = Math.max(1, Math.floor(tailLen / 160));
  const waveform: number[] = [];
  for (let i = tailStart; i < primaryBvp.length; i += stride) {
    waveform.push(round2(Math.max(-3, Math.min(3, primaryBvp[i] / tailStd))));
  }

  if (!quality.acceptable || psdBpm < 42 || psdBpm > 210) {
    return {
      mode, duration_sec: durationSec,
      pulse_bpm: null, resp_rate_bpm: null, hrv_sdnn_ms: null, hrv_rmssd_ms: null, stress_index: null,
      bp_mode: demographics?.baseline_bp_sys ? 'calibrated_trend' : 'uncalibrated_screening',
      bp_risk_band: null, bp_sys_est: null, bp_dia_est: null, cardiac_workload: null,
      ...anthro, pwa: null, quality, waveform,
    };
  }

  // Fuse PSD peak and median IBI when they agree closely
  let pulseBpm = psdBpm;
  if (ibiBpm !== null && Math.abs(psdBpm - ibiBpm) <= 8) {
    pulseBpm = 0.65 * psdBpm + 0.35 * ibiBpm;
  } else if (ibiBpm !== null && Math.abs(psdBpm - ibiBpm) > 14) {
    // Reject discordant estimate when SNR isn't dominant
    if (snrDb < 2.5) {
      return {
        mode, duration_sec: durationSec,
        pulse_bpm: null, resp_rate_bpm: null, hrv_sdnn_ms: null, hrv_rmssd_ms: null, stress_index: null,
        bp_mode: demographics?.baseline_bp_sys ? 'calibrated_trend' : 'uncalibrated_screening',
        bp_risk_band: null, bp_sys_est: null, bp_dia_est: null, cardiac_workload: null,
        ...anthro, pwa: null, quality: { ...quality, acceptable: false }, waveform,
      };
    }
  }
  const roundedPulse = Math.round(pulseBpm);

  // HRV & Stress (requires clean beat intervals & adequate SNR)
  let hrvSdnn: number | null = null;
  let hrvRmssd: number | null = null;
  let stressIndex: number | null = null;
  if (ibi.cleanIbiMs.length >= 10 && ibi.artifactRatio < 0.38 && snrDb >= -1.2) {
    hrvSdnn = round1(stdOf(ibi.cleanIbiMs));
    let sumDiffSq = 0;
    for (let i = 1; i < ibi.cleanIbiMs.length; i += 1) {
      const d = ibi.cleanIbiMs[i] - ibi.cleanIbiMs[i - 1];
      sumDiffSq += d * d;
    }
    hrvRmssd = round1(Math.sqrt(sumDiffSq / (ibi.cleanIbiMs.length - 1)));
    stressIndex = computeBaevskyStress(ibi.cleanIbiMs);
  }

  // Respiration rate: only pass raw optical baseline in finger mode (face mode rejects ambient light drift)
  const peakAmps = ibi.peakIndices.map((idx) => primaryBvp[idx]);
  const respRate = extractRespirationRate(
    mode === 'finger' ? uG : new Float64Array(0),
    primaryBvp,
    ibi.peakTimesSec,
    peakAmps,
    ibi.cleanIbiTimesSec,
    ibi.cleanIbiMs,
    durationSec,
  );

  // PWA & Honest BP Screening / Calibrated Trend
  const pwa = extractPwaFeatures(primaryBvp, ibi.peakIndices, TARGET_FS);
  const bp = estimateOpticalBp(roundedPulse, pwa, snrDb, demographics);

  return {
    mode,
    duration_sec: durationSec,
    pulse_bpm: roundedPulse,
    resp_rate_bpm: respRate,
    hrv_sdnn_ms: hrvSdnn,
    hrv_rmssd_ms: hrvRmssd,
    stress_index: stressIndex,
    ...bp,
    ...anthro,
    pwa,
    quality,
    waveform,
  };
}

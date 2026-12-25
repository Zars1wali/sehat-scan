/**
 * Five-gate optical Signal Quality Monitor (FPS, Illumination, Framing/Contact, Motion, Spectral SNR).
 * Refuses noisy scans instead of fabricating physiological estimates, and suggests rear-camera
 * fingertip PPG when ambient lighting or melanin attenuation lowers facial SNR.
 */
import type { FrameRgbSample, QualityIssue, ScanQualityReport } from './types.ts';
import { medianOf, type PsdResult } from './math.ts';

/**
 * De Haan spectral Signal-to-Noise Ratio (dB) across the cardiac band [0.70, 3.50] Hz.
 * Uses ±0.18 Hz around f0 (preserving natural adult HRV/RSA sidebands) and ±0.15 Hz around 2*f0.
 */
export function computeSpectralSnrDb(
  psd: PsdResult,
  f0Hz: number,
  minHz = 0.70,
  maxHz = 3.50,
): number {
  if (f0Hz < minHz || f0Hz > maxHz || psd.freqs.length < 4) return -20;
  let sigPower = 0;
  let noisePower = 0;

  for (let k = 0; k < psd.freqs.length; k += 1) {
    const f = psd.freqs[k];
    if (f < minHz || f > maxHz) continue;
    const p = psd.power[k];
    const inFund = Math.abs(f - f0Hz) <= 0.18;
    const inHarm = Math.abs(f - 2 * f0Hz) <= 0.15;
    if (inFund || inHarm) sigPower += p;
    else noisePower += p;
  }

  if (sigPower <= 1e-18) return -20;
  if (noisePower <= 1e-18) return 25;
  return Math.max(-20, Math.min(25, 10 * Math.log10(sigPower / noisePower)));
}

/** Ratio of dominant spectral peak power to the median in-band noise floor. */
export function computePeakToMedianRatio(
  psd: PsdResult,
  peakPower: number,
  minHz = 0.70,
  maxHz = 3.50,
): number {
  if (peakPower <= 1e-18 || psd.freqs.length < 4) return 0;
  const band: number[] = [];
  for (let k = 0; k < psd.freqs.length; k += 1) {
    const f = psd.freqs[k];
    if (f >= minHz && f <= maxHz) band.push(psd.power[k]);
  }
  if (band.length === 0) return 0;
  const med = medianOf(band);
  return med > 1e-18 ? peakPower / med : 0;
}

/** Evaluates all 5 quality gates over the captured frame history. */
export function evaluateScanQuality(
  samples: ReadonlyArray<FrameRgbSample>,
  snrDb: number,
  estimatorDiffBpm = 0,
  peakToMedian = 6,
): ScanQualityReport {
  if (samples.length < 2) {
    return {
      score: 0,
      fps: 0,
      snr_db: -20,
      acceptable: false,
      recommend_finger_fallback: false,
      issues: ['low_fps'],
    };
  }

  const mode = samples[samples.length - 1].mode;
  const spanSec = Math.max(0.001, (samples[samples.length - 1].t_ms - samples[0].t_ms) / 1000);
  const fps = (samples.length - 1) / spanSec;

  let skinSum = 0; let motionSum = 0; let lumaSum = 0; let clipSum = 0;
  for (const s of samples) {
    skinSum += s.skin_ratio;
    motionSum += s.motion_px;
    lumaSum += s.luma_mean;
    clipSum += s.clipped_ratio;
  }
  const n = samples.length;
  const avgSkin = skinSum / n;
  const avgMotion = motionSum / n;
  const avgLuma = lumaSum / n;
  const avgClip = clipSum / n;

  const issues: QualityIssue[] = [];
  if (fps < 22) issues.push('low_fps');

  if (mode === 'face') {
    if (avgLuma < 48) issues.push('too_dark');
    if (avgLuma > 228 || avgClip > 0.12) issues.push('too_bright');
    if (avgSkin < 0.50) issues.push('face_not_centered');
    if (avgMotion > 0.045) issues.push('excessive_motion');
  } else {
    if (avgSkin < 0.65 || avgLuma < 45) issues.push('finger_not_detected');
    if (avgMotion > 0.20) issues.push('excessive_motion');
  }

  const minSnr = mode === 'finger' ? -0.5 : -2.2;
  if (snrDb < minSnr || peakToMedian < 3.6) issues.push('low_snr');

  // Weighted composite confidence score (0..1)
  const fpsScore = Math.max(0, Math.min(1, (fps - 14) / 11));
  const skinScore = Math.max(0, Math.min(1, avgSkin / (mode === 'finger' ? 0.85 : 0.65)));
  const motionLimit = mode === 'finger' ? 0.20 : 0.045;
  const motionScore = Math.max(0, Math.min(1, 1 - avgMotion / (motionLimit * 1.6)));
  const snrScore = Math.max(0, Math.min(1, (snrDb + 4.0) / 8.0));
  const agreementScore = Math.max(0, Math.min(1, 1 - Math.max(0, estimatorDiffBpm - 3) / 14));
  const lumaPenalty = (issues.includes('too_dark') || issues.includes('too_bright')) ? 0.45 : 1;

  const rawScore = (0.15 * fpsScore + 0.20 * skinScore + 0.15 * motionScore + 0.35 * snrScore + 0.15 * agreementScore) * lumaPenalty;
  const score = Math.round(Math.max(0, Math.min(1, rawScore)) * 100) / 100;

  const hasBlocking = issues.some((i) =>
    i === 'low_fps' || i === 'face_not_centered' || i === 'finger_not_detected'
    || i === 'excessive_motion' || i === 'low_snr' || i === 'too_dark' || i === 'too_bright',
  );
  const acceptable = score >= 0.55 && !hasBlocking;
  const recommend_finger_fallback = mode === 'face'
    && spanSec >= 8
    && (issues.includes('too_dark') || snrDb < -2.2 || avgLuma < 55);

  return {
    score,
    fps: Math.round(fps * 10) / 10,
    snr_db: Math.round(snrDb * 10) / 10,
    acceptable,
    recommend_finger_fallback,
    issues,
  };
}

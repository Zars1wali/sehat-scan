/**
 * Core rPPG & Contact Fingertip PPG waveform extraction + Inter-Beat Interval (IBI) detector.
 * Implements POS (Wang et al., IEEE TBME 2017) and CHROM (De Haan & Jeanne, IEEE TBME 2013)
 * with systolic-positive BVP polarity so peaks align with systolic blood volume pulses.
 */
import { detrendMovingAverage, medianOf, meanOf, stdOf } from './math.ts';

export interface IbiDetectionResult {
  peakIndices: number[];
  peakTimesSec: number[];
  rawIbiMs: number[];
  cleanIbiMs: number[];
  cleanIbiTimesSec: number[];
  artifactRatio: number;
}

/**
 * Plane-Orthogonal-to-Skin (POS) algorithm over sliding 1.6-second windows.
 * Cancels specular reflections and translational lighting changes from RGB skin averages.
 */
export function extractBvpPos(
  r: Float64Array,
  g: Float64Array,
  b: Float64Array,
  fsHz = 30,
): Float64Array {
  const n = Math.min(r.length, g.length, b.length);
  if (n === 0) return new Float64Array(0);

  const winLen = Math.max(24, Math.min(n, Math.round(fsHz * 1.6)));
  const out = new Float64Array(n);
  const counts = new Float64Array(n);
  const s1 = new Float64Array(winLen);
  const s2 = new Float64Array(winLen);

  for (let start = 0; start <= n - winLen; start += 1) {
    let mR = 0; let mG = 0; let mB = 0;
    for (let i = 0; i < winLen; i += 1) {
      mR += r[start + i];
      mG += g[start + i];
      mB += b[start + i];
    }
    mR = mR / winLen || 1;
    mG = mG / winLen || 1;
    mB = mB / winLen || 1;

    for (let i = 0; i < winLen; i += 1) {
      const rn = r[start + i] / mR - 1;
      const gn = g[start + i] / mG - 1;
      const bn = b[start + i] / mB - 1;
      s1[i] = gn - bn;
      s2[i] = gn + bn - 2 * rn;
    }

    const sd1 = stdOf(s1);
    const sd2 = stdOf(s2);
    const alpha = sd2 > 1e-8 ? sd1 / sd2 : 0;

    let hMean = 0;
    for (let i = 0; i < winLen; i += 1) hMean += s1[i] + alpha * s2[i];
    hMean /= winLen;

    // Negate so systolic hemoglobin absorption peak is positive
    for (let i = 0; i < winLen; i += 1) {
      out[start + i] -= (s1[i] + alpha * s2[i] - hMean);
      counts[start + i] += 1;
    }
  }

  for (let i = 0; i < n; i += 1) {
    if (counts[i] > 0) out[i] /= counts[i];
  }
  return out;
}

/**
 * Chrominance-based (CHROM) BVP extraction over overlapping 1.6-second Hanning windows.
 * Used as an independent motion-rejection cross-check against POS.
 */
export function extractBvpChrom(
  r: Float64Array,
  g: Float64Array,
  b: Float64Array,
  fsHz = 30,
): Float64Array {
  const n = Math.min(r.length, g.length, b.length);
  if (n === 0) return new Float64Array(0);

  const winLen = Math.max(24, Math.min(n, Math.round(fsHz * 1.6)));
  const step = Math.max(1, Math.floor(winLen / 2));
  const hann = new Float64Array(winLen);
  for (let i = 0; i < winLen; i += 1) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  const out = new Float64Array(n);
  const weight = new Float64Array(n);
  const xs = new Float64Array(winLen);
  const ys = new Float64Array(winLen);

  for (let start = 0; start <= n - winLen; start += step) {
    let mR = 0; let mG = 0; let mB = 0;
    for (let i = 0; i < winLen; i += 1) {
      mR += r[start + i];
      mG += g[start + i];
      mB += b[start + i];
    }
    mR = mR / winLen || 1;
    mG = mG / winLen || 1;
    mB = mB / winLen || 1;

    for (let i = 0; i < winLen; i += 1) {
      const rn = r[start + i] / mR - 1;
      const gn = g[start + i] / mG - 1;
      const bn = b[start + i] / mB - 1;
      xs[i] = 3 * rn - 2 * gn;
      ys[i] = 1.5 * rn + gn - 1.5 * bn;
    }

    const alpha = stdOf(ys) > 1e-8 ? stdOf(xs) / stdOf(ys) : 0;
    let mS = 0;
    for (let i = 0; i < winLen; i += 1) mS += xs[i] - alpha * ys[i];
    mS /= winLen;

    for (let i = 0; i < winLen; i += 1) {
      const sVal = xs[i] - alpha * ys[i] - mS;
      out[start + i] += sVal * hann[i];
      weight[start + i] += hann[i];
    }
  }

  for (let i = 0; i < n; i += 1) {
    if (weight[i] > 1e-6) out[i] /= weight[i];
  }
  return out;
}

/**
 * Blue-flicker-immune Red-Green chrominance BVP extraction (RG).
 * Cool-white 6500K LED bulbs suffer asymmetric 100 Hz flicker between the fast 450 nm blue GaN
 * emitter and slower yellow phosphor afterglow, polluting the Blue channel in POS/CHROM.
 * RG cancels common-mode brightness/motion while ignoring the Blue channel completely.
 */
export function extractBvpRg(
  r: Float64Array,
  g: Float64Array,
  fsHz = 30,
): Float64Array {
  const n = Math.min(r.length, g.length);
  if (n === 0) return new Float64Array(0);

  const winLen = Math.max(24, Math.min(n, Math.round(fsHz * 1.6)));
  const out = new Float64Array(n);
  const counts = new Float64Array(n);
  const rn = new Float64Array(winLen);
  const gn = new Float64Array(winLen);

  for (let start = 0; start <= n - winLen; start += 1) {
    let mR = 0;
    let mG = 0;
    for (let i = 0; i < winLen; i += 1) {
      mR += r[start + i];
      mG += g[start + i];
    }
    mR = mR / winLen || 1;
    mG = mG / winLen || 1;

    for (let i = 0; i < winLen; i += 1) {
      rn[i] = r[start + i] / mR - 1;
      gn[i] = g[start + i] / mG - 1;
    }
    const sdR = stdOf(rn);
    const sdG = stdOf(gn);
    const alphaRaw = sdR > 1e-8 ? sdG / sdR : 1;
    const alpha = Math.max(0.2, Math.min(2.5, alphaRaw));

    let hMean = 0;
    for (let i = 0; i < winLen; i += 1) hMean += -(gn[i] - alpha * rn[i]);
    hMean /= winLen;

    for (let i = 0; i < winLen; i += 1) {
      out[start + i] += -(gn[i] - alpha * rn[i]) - hMean;
      counts[start + i] += 1;
    }
  }

  for (let i = 0; i < n; i += 1) {
    if (counts[i] > 0) out[i] /= counts[i];
  }
  return out;
}

/**
 * Normalized Green-channel BVP extraction (Verkruysse et al. 2008).
 * Under stationary indoor warm-LED lighting, mobile front cameras have noisy blue channels;
 * green hemoglobin absorption alone often yields +2 to +4 dB higher SNR than POS/CHROM.
 */
export function extractBvpGreen(g: Float64Array, fsHz = 30): Float64Array {
  const n = g.length;
  if (n === 0) return new Float64Array(0);
  const mG = meanOf(g) || 1;
  const norm = new Float64Array(n);
  for (let i = 0; i < n; i += 1) norm[i] = -(g[i] / mG - 1);
  return detrendMovingAverage(norm, Math.max(15, Math.round(fsHz * 1.5)));
}

/**
 * Rear-camera + LED torch fingertip contact PPG extraction.
 * Combines normalized inverted absorption from red and green channels, automatically
 * down-weighting red when smartphone LED flash saturates near 255.
 */
export function extractBvpFinger(
  r: Float64Array,
  g: Float64Array,
  fsHz = 30,
): Float64Array {
  const n = Math.min(r.length, g.length);
  if (n === 0) return new Float64Array(0);

  const mR = meanOf(r) || 1;
  const mG = meanOf(g) || 1;
  const rNorm = new Float64Array(n);
  const gNorm = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    // Absorption rises during systole → reflected intensity drops → negate for positive systolic peak
    rNorm[i] = -(r[i] / mR - 1);
    gNorm[i] = -(g[i] / mG - 1);
  }
  const rDet = detrendMovingAverage(rNorm, Math.round(fsHz * 1.5));
  const gDet = detrendMovingAverage(gNorm, Math.round(fsHz * 1.5));

  const redSaturated = mR > 246;
  const gUsable = mG > 14 && stdOf(gDet) > 1e-5;
  const rStd = stdOf(rDet);
  const gStd = stdOf(gDet);

  const out = new Float64Array(n);
  if (redSaturated && gUsable) {
    for (let i = 0; i < n; i += 1) out[i] = gDet[i] / (gStd || 1);
  } else if (!gUsable) {
    for (let i = 0; i < n; i += 1) out[i] = rDet[i] / (rStd || 1);
  } else {
    for (let i = 0; i < n; i += 1) {
      out[i] = 0.6 * (rDet[i] / (rStd || 1)) + 0.4 * (gDet[i] / (gStd || 1));
    }
  }
  return out;
}

/**
 * Adaptive peak detector with parabolic sub-sample interpolation (~2 ms precision at 30 Hz)
 * and 5-beat local-median ectopic / motion artifact rejection.
 */
export function detectIbiPeaks(bvp: Float64Array, fsHz = 30): IbiDetectionResult {
  const n = bvp.length;
  const empty: IbiDetectionResult = {
    peakIndices: [], peakTimesSec: [], rawIbiMs: [], cleanIbiMs: [], cleanIbiTimesSec: [], artifactRatio: 1,
  };
  if (n < Math.round(fsHz * 3)) return empty;

  const globalStd = stdOf(bvp);
  if (globalStd < 1e-9) return empty;

  const minDist = Math.max(4, Math.round(fsHz * 0.285)); // 285 ms refractory (~210 bpm max)
  const localWin = Math.max(12, Math.round(fsHz * 1.5));
  const peakIndices: number[] = [];
  const peakTimesSec: number[] = [];

  for (let i = 2; i < n - 2; i += 1) {
    const v = bvp[i];
    if (v <= bvp[i - 1] || v < bvp[i + 1]) continue;

    // Local adaptive amplitude floor avoids missed beats during gradual amplitude modulation
    const lo = Math.max(0, i - localWin);
    const hi = Math.min(n, i + localWin);
    let lSum = 0; let lSq = 0;
    const count = hi - lo;
    for (let k = lo; k < hi; k += 1) {
      lSum += bvp[k];
      lSq += bvp[k] * bvp[k];
    }
    const lMean = lSum / count;
    const lStd = Math.sqrt(Math.max(0, lSq / count - lMean * lMean));
    if (v < lMean + Math.max(0.22 * lStd, 0.15 * globalStd)) continue;

    // Parabolic sub-sample peak time refinement
    const yL = bvp[i - 1];
    const yC = v;
    const yR = bvp[i + 1];
    const denom = yL - 2 * yC + yR;
    const frac = Math.abs(denom) > 1e-12 ? Math.max(-0.5, Math.min(0.5, (0.5 * (yL - yR)) / denom)) : 0;
    const tSec = (i + frac) / fsHz;

    if (peakIndices.length > 0 && i - peakIndices[peakIndices.length - 1] < minDist) {
      // Keep the taller peak inside the refractory window
      if (v > bvp[peakIndices[peakIndices.length - 1]]) {
        peakIndices[peakIndices.length - 1] = i;
        peakTimesSec[peakTimesSec.length - 1] = tSec;
      }
      continue;
    }

    peakIndices.push(i);
    peakTimesSec.push(tSec);
  }

  if (peakTimesSec.length < 3) return { ...empty, peakIndices, peakTimesSec };

  const rawIbiMs: number[] = [];
  const rawMidSec: number[] = [];
  for (let i = 1; i < peakTimesSec.length; i += 1) {
    rawIbiMs.push((peakTimesSec[i] - peakTimesSec[i - 1]) * 1000);
    rawMidSec.push(0.5 * (peakTimesSec[i] + peakTimesSec[i - 1]));
  }

  // Physiological range + 5-beat sliding median artifact rejection
  const cleanIbiMs: number[] = [];
  const cleanIbiTimesSec: number[] = [];
  let rejected = 0;
  for (let i = 0; i < rawIbiMs.length; i += 1) {
    const ibi = rawIbiMs[i];
    if (ibi < 285 || ibi > 1650) {
      rejected += 1;
      continue;
    }
    const nb: number[] = [];
    for (let k = Math.max(0, i - 2); k <= Math.min(rawIbiMs.length - 1, i + 2); k += 1) {
      if (rawIbiMs[k] >= 285 && rawIbiMs[k] <= 1650) nb.push(rawIbiMs[k]);
    }
    const localMed = nb.length ? medianOf(nb) : ibi;
    if (Math.abs(ibi - localMed) > 0.22 * localMed) {
      rejected += 1;
      continue;
    }
    cleanIbiMs.push(ibi);
    cleanIbiTimesSec.push(rawMidSec[i]);
  }

  return {
    peakIndices,
    peakTimesSec,
    rawIbiMs,
    cleanIbiMs,
    cleanIbiTimesSec,
    artifactRatio: rawIbiMs.length > 0 ? rejected / rawIbiMs.length : 1,
  };
}

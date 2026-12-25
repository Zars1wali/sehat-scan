/**
 * Self-contained numerical DSP primitives (Float64Array) for Sehat Scan.
 * Zero external dependencies, zero dynamic code execution, deterministic across Node 24 and browsers.
 */

export interface BiquadSection {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

export interface PsdResult {
  freqs: Float64Array;
  power: Float64Array;
}

/**
 * Resamples irregularly timestamped camera samples onto a uniform `targetHz` grid via linear interpolation.
 * Non-monotonic timestamps are skipped so duplicate browser callbacks never corrupt the timebase.
 */
export function resampleUniformLinear(
  tMs: Float64Array,
  values: Float64Array,
  targetHz = 30,
): Float64Array {
  const n = Math.min(tMs.length, values.length);
  if (n === 0) return new Float64Array(0);
  if (n === 1) return new Float64Array([values[0]]);

  // Filter strictly increasing timestamps
  const cleanT: number[] = [tMs[0]];
  const cleanV: number[] = [values[0]];
  for (let i = 1; i < n; i += 1) {
    if (tMs[i] > cleanT[cleanT.length - 1] + 0.5) {
      cleanT.push(tMs[i]);
      cleanV.push(values[i]);
    }
  }
  if (cleanT.length < 2) return new Float64Array([cleanV[0]]);

  const t0 = cleanT[0];
  const tEnd = cleanT[cleanT.length - 1];
  const dt = 1000 / targetHz;
  const outLen = Math.max(2, Math.floor((tEnd - t0) / dt) + 1);
  const out = new Float64Array(outLen);

  let j = 0;
  for (let k = 0; k < outLen; k += 1) {
    const t = t0 + k * dt;
    while (j < cleanT.length - 2 && cleanT[j + 1] < t) j += 1;
    const tA = cleanT[j];
    const tB = cleanT[j + 1];
    const alpha = tB > tA ? (t - tA) / (tB - tA) : 0;
    const clamped = alpha < 0 ? 0 : alpha > 1 ? 1 : alpha;
    out[k] = cleanV[j] + clamped * (cleanV[j + 1] - cleanV[j]);
  }
  return out;
}

/** O(N) prefix-sum symmetric moving-average detrending to remove slow head-tilt & light drift. */
export function detrendMovingAverage(x: Float64Array, windowSamples: number): Float64Array {
  const n = x.length;
  if (n === 0) return new Float64Array(0);
  const w = Math.max(3, Math.min(n, Math.floor(windowSamples)));
  const half = Math.floor(w / 2);
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i += 1) prefix[i + 1] = prefix[i] + x[i];

  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const lo = Math.max(0, i - half);
    const hi = Math.min(n, i + half + 1);
    out[i] = x[i] - (prefix[hi] - prefix[lo]) / (hi - lo);
  }
  return out;
}

/** 2nd-order Butterworth low-pass biquad (Q = 1 / sqrt(2)). */
function butterworthLowpass(fcHz: number, fsHz: number): BiquadSection {
  const f = Math.max(0.01, Math.min(fcHz, fsHz * 0.45));
  const w0 = (2 * Math.PI * f) / fsHz;
  const c = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const a0 = 1 + alpha;
  return {
    b0: ((1 - c) / 2) / a0,
    b1: (1 - c) / a0,
    b2: ((1 - c) / 2) / a0,
    a1: (-2 * c) / a0,
    a2: (1 - alpha) / a0,
  };
}

/** 2nd-order Butterworth high-pass biquad (Q = 1 / sqrt(2)). */
function butterworthHighpass(fcHz: number, fsHz: number): BiquadSection {
  const f = Math.max(0.01, Math.min(fcHz, fsHz * 0.45));
  const w0 = (2 * Math.PI * f) / fsHz;
  const c = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const a0 = 1 + alpha;
  return {
    b0: ((1 + c) / 2) / a0,
    b1: (-(1 + c)) / a0,
    b2: ((1 + c) / 2) / a0,
    a1: (-2 * c) / a0,
    a2: (1 - alpha) / a0,
  };
}

/**
 * Designs a cascaded Butterworth bandpass pair (2nd-order HP + 2nd-order LP).
 * Applied via `filtfiltBiquad`, this yields a zero-phase 4th-order Butterworth bandpass (-24 dB/oct).
 */
export function designButterworthBandpass(lowHz: number, highHz: number, fsHz: number): BiquadSection[] {
  return [butterworthHighpass(lowHz, fsHz), butterworthLowpass(highHz, fsHz)];
}

/** Single-pass Direct Form II Transposed biquad filter. */
function runBiquad(x: Float64Array, s: BiquadSection): Float64Array {
  const n = x.length;
  const y = new Float64Array(n);
  let z1 = 0;
  let z2 = 0;
  const { b0, b1, b2, a1, a2 } = s;
  for (let i = 0; i < n; i += 1) {
    const xi = x[i];
    const yi = b0 * xi + z1;
    z1 = b1 * xi - a1 * yi + z2;
    z2 = b2 * xi - a2 * yi;
    y[i] = yi;
  }
  return y;
}

/**
 * Zero-phase forward-backward IIR filtering (`filtfilt`) with odd-reflection edge padding.
 * Preserves exact systolic peak times for HRV and Pulse Wave Analysis.
 */
export function filtfiltBiquad(x: Float64Array, sections: ReadonlyArray<BiquadSection>): Float64Array {
  const n = x.length;
  if (n < 6 || sections.length === 0) return new Float64Array(x);

  const pad = Math.min(n - 1, Math.max(18, sections.length * 24));
  const extLen = n + 2 * pad;
  let buf: Float64Array = new Float64Array(extLen);

  // Odd reflection at boundaries (matches SciPy filtfilt)
  const x0 = x[0];
  const xEnd = x[n - 1];
  for (let i = 0; i < pad; i += 1) buf[i] = 2 * x0 - x[pad - i];
  for (let i = 0; i < n; i += 1) buf[pad + i] = x[i];
  for (let i = 0; i < pad; i += 1) buf[pad + n + i] = 2 * xEnd - x[n - 2 - i];

  // Forward cascade
  for (const s of sections) buf = runBiquad(buf, s);

  // Reverse in place
  for (let i = 0, j = extLen - 1; i < j; i += 1, j -= 1) {
    const tmp = buf[i];
    buf[i] = buf[j];
    buf[j] = tmp;
  }

  // Backward cascade
  for (const s of sections) buf = runBiquad(buf, s);

  // Reverse back and extract unpadded region
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 1) out[i] = buf[extLen - 1 - (pad + i)];
  return out;
}

/** Next power of two >= n. */
export function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/** In-place iterative Radix-2 Cooley-Tukey FFT (`re.length` must be a power of 2). */
export function fftRadix2(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  if (n <= 1) return;

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }

  // Butterfly passes
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wStepRe = Math.cos(ang);
    const wStepIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j += 1) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextRe;
      }
    }
  }
}

/**
 * Hanning-windowed 50%-overlap Welch Power Spectral Density estimator with zero-padding.
 * At `fsHz = 30`, `fftSize = 2048` gives 0.0146 Hz (~0.88 bpm) bin spacing before parabolic interpolation.
 */
export function welchPsd(
  x: Float64Array,
  fsHz: number,
  winSize = 300,
  fftSize = 2048,
): PsdResult {
  const n = x.length;
  const segLen = Math.max(16, Math.min(n, winSize));
  const nfft = nextPow2(Math.max(fftSize, segLen));
  const bins = (nfft >> 1) + 1;
  const power = new Float64Array(bins);
  const freqs = new Float64Array(bins);
  for (let k = 0; k < bins; k += 1) freqs[k] = (k * fsHz) / nfft;

  if (n < 16) return { freqs, power };

  const hann = new Float64Array(segLen);
  let winPower = 0;
  for (let i = 0; i < segLen; i += 1) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (segLen - 1)));
    hann[i] = w;
    winPower += w * w;
  }

  const step = Math.max(1, Math.floor(segLen / 2));
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  let segCount = 0;

  for (let start = 0; start + segLen <= n; start += step) {
    let mean = 0;
    for (let i = 0; i < segLen; i += 1) mean += x[start + i];
    mean /= segLen;

    re.fill(0);
    im.fill(0);
    for (let i = 0; i < segLen; i += 1) re[i] = (x[start + i] - mean) * hann[i];
    fftRadix2(re, im);

    for (let k = 0; k < bins; k += 1) {
      power[k] += (re[k] * re[k] + im[k] * im[k]) / (winPower * fsHz);
    }
    segCount += 1;
  }

  if (segCount > 0) {
    for (let k = 0; k < bins; k += 1) power[k] /= segCount;
  }
  return { freqs, power };
}

/**
 * Finds the dominant frequency in `[minHz, maxHz]` with parabolic log-power peak interpolation
 * and optional second-harmonic suppression (prevents strong dicrotic notches from doubling HR).
 */
export function findPeakFrequencyHz(
  psd: PsdResult,
  minHz: number,
  maxHz: number,
  suppressSecondHarmonic = false,
): { freqHz: number; peakPower: number; bin: number } {
  const { freqs, power } = psd;
  let loBin = 1;
  let hiBin = freqs.length - 2;
  while (loBin < freqs.length - 1 && freqs[loBin] < minHz) loBin += 1;
  while (hiBin > loBin && freqs[hiBin] > maxHz) hiBin -= 1;

  let bestBin = loBin;
  let bestVal = -1;
  for (let k = loBin; k <= hiBin; k += 1) {
    if (power[k] > bestVal) {
      bestVal = power[k];
      bestBin = k;
    }
  }
  if (bestVal <= 0) return { freqHz: 0, peakPower: 0, bin: bestBin };

  // Check whether the top peak (>= 114 bpm / 1.90 Hz) is actually the 2nd harmonic of a legitimate fundamental
  if (suppressSecondHarmonic && freqs[bestBin] >= 1.90) {
    const halfHz = freqs[bestBin] / 2;
    if (halfHz >= minHz) {
      const df = freqs[1] - freqs[0];
      const halfCenter = Math.round(halfHz / df);
      const searchRad = Math.max(2, Math.round(0.08 / df));
      let subBin = -1;
      let subVal = -1;
      for (let k = Math.max(loBin, halfCenter - searchRad); k <= Math.min(hiBin, halfCenter + searchRad); k += 1) {
        if (power[k] > subVal) {
          subVal = power[k];
          subBin = k;
        }
      }
      if (subBin >= loBin && subVal >= bestVal * 0.42) {
        bestBin = subBin;
        bestVal = subVal;
      }
    }
  }

  // Parabolic interpolation on log power for sub-bin accuracy
  let delta = 0;
  if (bestBin > loBin && bestBin < hiBin) {
    const eps = 1e-18;
    const yL = Math.log(power[bestBin - 1] + eps);
    const yC = Math.log(power[bestBin] + eps);
    const yR = Math.log(power[bestBin + 1] + eps);
    const denom = yL - 2 * yC + yR;
    if (Math.abs(denom) > 1e-12) {
      delta = Math.max(-0.5, Math.min(0.5, (0.5 * (yL - yR)) / denom));
    }
  }
  const df = freqs.length > 1 ? freqs[1] - freqs[0] : 0;
  return { freqHz: freqs[bestBin] + delta * df, peakPower: bestVal, bin: bestBin };
}

export function meanOf(arr: ArrayLike<number>): number {
  if (arr.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) sum += arr[i];
  return sum / arr.length;
}

export function stdOf(arr: ArrayLike<number>, mean?: number): number {
  const n = arr.length;
  if (n < 2) return 0;
  const m = mean ?? meanOf(arr);
  let sumSq = 0;
  for (let i = 0; i < n; i += 1) {
    const d = arr[i] - m;
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / (n - 1));
}

export function medianOf(values: ReadonlyArray<number>): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

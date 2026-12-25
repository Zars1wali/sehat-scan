/**
 * Pixel-level ROI extractor & 2D Kalman tracker for facial rPPG and rear-camera fingertip PPG.
 * Operates purely on RGBA Uint8ClampedArray buffers so Node tests can run without a DOM canvas.
 */
import type { FaceBox, FrameRgbSample, PatchRgb, RoiTrackerState, SkinProfile } from './types.ts';

/** YCbCr skin bounds covering Fitzpatrick I–VI (including cool 6500K LEDs) while rejecting neutral/warm-white walls. */
const DEFAULT_SKIN: SkinProfile = {
  cbMin: 77,
  cbMax: 132,
  crMin: 129,
  crMax: 175,
  calibratedFrames: 0,
};

export function createRoiTrackerState(): RoiTrackerState {
  return {
    box: null,
    vx: 0,
    vy: 0,
    lastTms: null,
    skin: { ...DEFAULT_SKIN },
  };
}

function rgbToYCbCr(r: number, g: number, b: number): [number, number, number] {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return [y, cb, cr];
}

function isSkinPixel(r: number, g: number, b: number, skin: SkinProfile): { ok: boolean; y: number; clipped: boolean } {
  const [y, cb, cr] = rgbToYCbCr(r, g, b);
  // Only flag truly blown-out pixels (minor LED forehead sheen shouldn't trigger too_bright)
  const clipped = y < 12 || y > 246 || (r >= 253 && g >= 253 && b >= 253);
  if (y < 32 || y > 235) return { ok: false, y, clipped };
  // Exclude glossy forehead/cheek specular highlights under harsh overhead white LED bulbs
  if (y > 224 && r - g < 12) return { ok: false, y, clipped };
  // Reject neutral/warm-white walls & gray backgrounds via hemoglobin green-absorption rule
  const chromaSpan = r - Math.min(g, b);
  if (r - g < 8 || r <= b || chromaSpan < 14) return { ok: false, y, clipped };
  const ok = cb >= skin.cbMin && cb <= skin.cbMax && cr >= skin.crMin && cr <= skin.crMax;
  return { ok, y, clipped };
}

/**
 * Calibrates an adaptive 80% Highest-Density Interval (HDI) skin profile on the central face oval
 * (following pyVHR's adaptive skin thresholding) so diverse skin tones stay tightly isolated.
 */
export function calibrateSkinHdi(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  current: SkinProfile = DEFAULT_SKIN,
): SkinProfile {
  const cbHist = new Int32Array(256);
  const crHist = new Int32Array(256);
  let count = 0;

  const x0 = Math.floor(width * 0.30);
  const x1 = Math.ceil(width * 0.70);
  const y0 = Math.floor(height * 0.22);
  const y1 = Math.ceil(height * 0.72);

  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      const [luma, cb, cr] = rgbToYCbCr(r, g, b);
      if (luma < 32 || luma > 235) continue;
      if (cb < DEFAULT_SKIN.cbMin || cb > DEFAULT_SKIN.cbMax || cr < DEFAULT_SKIN.crMin || cr > DEFAULT_SKIN.crMax) continue;
      cbHist[Math.max(0, Math.min(255, Math.round(cb)))] += 1;
      crHist[Math.max(0, Math.min(255, Math.round(cr)))] += 1;
      count += 1;
    }
  }
  if (count < 40) return current;

  const hdi = (hist: Int32Array, minBound: number, maxBound: number): [number, number] => {
    const target = Math.ceil(count * 0.80);
    let bestSpan = 256;
    let bestLo = minBound;
    let bestHi = maxBound;
    let lo = minBound;
    let sum = 0;
    for (let hi = minBound; hi <= maxBound; hi += 1) {
      sum += hist[hi];
      while (sum - hist[lo] >= target && lo < hi) {
        sum -= hist[lo];
        lo += 1;
      }
      if (sum >= target && hi - lo < bestSpan) {
        bestSpan = hi - lo;
        bestLo = lo;
        bestHi = hi;
      }
    }
    return [Math.max(minBound, bestLo - 4), Math.min(maxBound, bestHi + 4)];
  };

  const [cbMin, cbMax] = hdi(cbHist, DEFAULT_SKIN.cbMin, DEFAULT_SKIN.cbMax);
  const [crMin, crMax] = hdi(crHist, DEFAULT_SKIN.crMin, DEFAULT_SKIN.crMax);
  const blend = current.calibratedFrames === 0 ? 1 : 0.25;
  return {
    cbMin: current.cbMin + blend * (cbMin - current.cbMin),
    cbMax: current.cbMax + blend * (cbMax - current.cbMax),
    crMin: current.crMin + blend * (crMin - current.crMin),
    crMax: current.crMax + blend * (crMax - current.crMax),
    calibratedFrames: current.calibratedFrames + 1,
  };
}

/** Smooths bounding-box center & scale with a lightweight alpha-beta (constant-velocity Kalman) tracker. */
function smoothBox(state: RoiTrackerState, measured: FaceBox, tMs: number): { box: FaceBox; motionNorm: number } {
  if (!state.box || state.lastTms === null) {
    state.box = { ...measured };
    state.vx = 0;
    state.vy = 0;
    state.lastTms = tMs;
    return { box: state.box, motionNorm: 0 };
  }
  const dt = Math.max(0.01, Math.min(0.25, (tMs - state.lastTms) / 1000));
  const prevCx = state.box.x + state.box.width / 2;
  const prevCy = state.box.y + state.box.height / 2;
  const measCx = measured.x + measured.width / 2;
  const measCy = measured.y + measured.height / 2;

  const predCx = prevCx + state.vx * dt;
  const predCy = prevCy + state.vy * dt;
  const rx = measCx - predCx;
  const ry = measCy - predCy;

  const motionNorm = Math.hypot(measCx - prevCx, measCy - prevCy) / Math.max(1, state.box.width);

  // Strongly damp ROI jitter when stationary so edge pixels don't inject high-frequency noise
  const stationary = motionNorm < 0.035;
  const alpha = stationary ? 0.14 : 0.45;
  const beta = stationary ? 0.04 : 0.12;
  const sizeAlpha = stationary ? 0.08 : 0.25;

  const nextCx = predCx + alpha * rx;
  const nextCy = predCy + alpha * ry;
  state.vx += (beta * rx) / dt;
  state.vy += (beta * ry) / dt;

  const nextW = state.box.width + sizeAlpha * (measured.width - state.box.width);
  const nextH = state.box.height + sizeAlpha * (measured.height - state.box.height);

  state.box = { x: nextCx - nextW / 2, y: nextCy - nextH / 2, width: nextW, height: nextH };
  state.lastTms = tMs;
  return { box: state.box, motionNorm };
}

/** Estimates a face bounding box from skin pixels inside the central capture guide when FaceDetector is absent. */
function fallbackSkinFaceBox(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  skin: SkinProfile,
): FaceBox | null {
  const gx0 = Math.floor(width * 0.15);
  const gx1 = Math.ceil(width * 0.85);
  const gy0 = Math.floor(height * 0.08);
  const gy1 = Math.ceil(height * 0.92);

  let sumX = 0; let sumY = 0; let sumX2 = 0; let sumY2 = 0; let n = 0;
  for (let y = gy0; y < gy1; y += 2) {
    for (let x = gx0; x < gx1; x += 2) {
      const idx = (y * width + x) * 4;
      if (isSkinPixel(rgba[idx], rgba[idx + 1], rgba[idx + 2], skin).ok) {
        sumX += x; sumY += y;
        sumX2 += x * x; sumY2 += y * y;
        n += 1;
      }
    }
  }
  const sampledArea = ((gx1 - gx0) * (gy1 - gy0)) / 4;
  if (n < sampledArea * 0.08) return null;

  const cx = sumX / n;
  const cy = sumY / n;
  const stdX = Math.sqrt(Math.max(16, sumX2 / n - cx * cx));
  const stdY = Math.sqrt(Math.max(16, sumY2 / n - cy * cy));
  const bw = Math.min(width * 0.72, Math.max(width * 0.24, stdX * 3.4));
  const bh = Math.min(height * 0.82, Math.max(height * 0.30, stdY * 3.4));
  return {
    x: Math.max(0, Math.min(width - bw, cx - bw / 2)),
    y: Math.max(0, Math.min(height - bh, cy - bh / 2)),
    width: bw,
    height: bh,
  };
}

/** Extracts weighted Forehead + Left Malar + Right Malar skin RGB traces from a video frame. */
export function extractFaceRoiSample(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  tMs: number,
  state: RoiTrackerState,
  detectedBox?: FaceBox | null,
): FrameRgbSample {
  if (state.skin.calibratedFrames < 15) {
    state.skin = calibrateSkinHdi(rgba, width, height, state.skin);
  }

  const rawBox = detectedBox ?? fallbackSkinFaceBox(rgba, width, height, state.skin);
  if (!rawBox) {
    return {
      t_ms: tMs, mode: 'face', r: 0, g: 0, b: 0, patches: [],
      skin_ratio: 0, motion_px: 1, luma_mean: 0, clipped_ratio: 0,
    };
  }

  const { box, motionNorm } = smoothBox(state, rawBox, tMs);

  // 3 vascular-rich sub-ROIs (forehead, left cheek, right cheek)
  const subRegions: ReadonlyArray<[number, number, number, number]> = [
    [0.28, 0.10, 0.72, 0.28], // forehead
    [0.15, 0.48, 0.38, 0.68], // left malar
    [0.62, 0.48, 0.85, 0.68], // right malar
  ];

  const patches: PatchRgb[] = [];
  let totalPixels = 0;
  let validSkin = 0;
  let clippedCount = 0;
  let lumaSum = 0;

  for (const [rx0, ry0, rx1, ry1] of subRegions) {
    const px0 = Math.max(0, Math.floor(box.x + box.width * rx0));
    const px1 = Math.min(width, Math.ceil(box.x + box.width * rx1));
    const py0 = Math.max(0, Math.floor(box.y + box.height * ry0));
    const py1 = Math.min(height, Math.ceil(box.y + box.height * ry1));
    let pR = 0; let pG = 0; let pB = 0; let pN = 0;

    for (let y = py0; y < py1; y += 1) {
      for (let x = px0; x < px1; x += 1) {
        const idx = (y * width + x) * 4;
        const r = rgba[idx]; const g = rgba[idx + 1]; const b = rgba[idx + 2];
        const chk = isSkinPixel(r, g, b, state.skin);
        totalPixels += 1;
        lumaSum += chk.y;
        if (chk.clipped) clippedCount += 1;
        if (chk.ok) {
          pR += r; pG += g; pB += b; pN += 1;
          validSkin += 1;
        }
      }
    }
    if (pN > 0) patches.push({ r: pR / pN, g: pG / pN, b: pB / pN, weight: pN });
    else patches.push({ r: 0, g: 0, b: 0, weight: 0 });
  }

  let wSum = 0; let fR = 0; let fG = 0; let fB = 0;
  for (const p of patches) {
    wSum += p.weight;
    fR += p.r * p.weight;
    fG += p.g * p.weight;
    fB += p.b * p.weight;
  }

  return {
    t_ms: tMs,
    mode: 'face',
    r: wSum > 0 ? fR / wSum : 0,
    g: wSum > 0 ? fG / wSum : 0,
    b: wSum > 0 ? fB / wSum : 0,
    patches,
    skin_ratio: totalPixels > 0 ? validSkin / totalPixels : 0,
    motion_px: motionNorm,
    luma_mean: totalPixels > 0 ? lumaSum / totalPixels : 0,
    clipped_ratio: totalPixels > 0 ? clippedCount / totalPixels : 0,
  };
}

/**
 * Extracts contact fingertip PPG sample from the central 60% of a rear-camera frame under LED flash.
 * Validates finger-over-lens placement via red dominance and low spatial variance.
 */
export function extractFingerRoiSample(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  tMs: number,
  prevRedMean?: number | null,
): FrameRgbSample {
  const x0 = Math.floor(width * 0.20);
  const x1 = Math.ceil(width * 0.80);
  const y0 = Math.floor(height * 0.20);
  const y1 = Math.ceil(height * 0.80);

  let sR = 0; let sG = 0; let sB = 0; let sR2 = 0;
  let lumaSum = 0; let n = 0; let redPass = 0;

  for (let y = y0; y < y1; y += 2) {
    for (let x = x0; x < x1; x += 2) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx]; const g = rgba[idx + 1]; const b = rgba[idx + 2];
      sR += r; sG += g; sB += b;
      sR2 += r * r;
      lumaSum += 0.299 * r + 0.587 * g + 0.114 * b;
      if (r >= 135 && r >= g * 1.45) redPass += 1;
      n += 1;
    }
  }
  if (n === 0) {
    return {
      t_ms: tMs, mode: 'finger', r: 0, g: 0, b: 0,
      skin_ratio: 0, motion_px: 1, luma_mean: 0, clipped_ratio: 0,
    };
  }

  const mR = sR / n;
  const mG = sG / n;
  const mB = sB / n;
  const stdR = Math.sqrt(Math.max(0, sR2 / n - mR * mR));
  const uniform = stdR < 34;
  const fingerCoverage = uniform ? redPass / n : (redPass / n) * 0.4;
  const motion = prevRedMean != null ? Math.min(1, Math.abs(mR - prevRedMean) / 40) : 0;

  return {
    t_ms: tMs,
    mode: 'finger',
    r: mR,
    g: mG,
    b: mB,
    skin_ratio: fingerCoverage,
    motion_px: motion,
    luma_mean: lumaSum / n,
    // In finger mode, red saturation is expected under flash; only flag complete blackness
    clipped_ratio: mR < 80 ? 1 : 0,
  };
}

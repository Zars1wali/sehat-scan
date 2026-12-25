/**
 * Phase 1 Signal Quality Gate, Fitzpatrick V Skin Attenuation, Rear-Camera Finger PPG & BP Calibration Suite.
 *   npm test -w @sehatyar/web
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  computeAnthropometrics,
  createRoiTrackerState,
  estimateVitals,
  extractFaceRoiSample,
  extractFingerRoiSample,
  type FrameRgbSample,
} from '../src/lib/rppg/index.ts';

function makeRgbaFrame(width: number, height: number, fill: (x: number, y: number) => [number, number, number]): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b] = fill(x, y);
      const idx = (y * width + x) * 4;
      buf[idx] = Math.max(0, Math.min(255, Math.round(r)));
      buf[idx + 1] = Math.max(0, Math.min(255, Math.round(g)));
      buf[idx + 2] = Math.max(0, Math.min(255, Math.round(b)));
      buf[idx + 3] = 255;
    }
  }
  return buf;
}

function makeGoodFaceSample(tMs: number, bpm = 75, overrides: Partial<FrameRgbSample> = {}): FrameRgbSample {
  const tSec = tMs / 1000;
  const bvp = Math.sin(2 * Math.PI * (bpm / 60) * tSec);
  return {
    t_ms: tMs,
    mode: 'face',
    r: 182 * (1 - 0.004 * bvp),
    g: 136 * (1 - 0.010 * bvp),
    b: 112 * (1 - 0.006 * bvp),
    skin_ratio: 0.85,
    motion_px: 0.005,
    luma_mean: 145,
    clipped_ratio: 0.0,
    ...overrides,
  };
}

test('Quality Gate rejects all 5 failure modes and never fabricates pulse numbers', () => {
  // 1) Low FPS (14 fps)
  const lowFps: FrameRgbSample[] = [];
  for (let t = 0; t <= 20000; t += 1000 / 14) lowFps.push(makeGoodFaceSample(t));
  const r1 = estimateVitals(lowFps);
  assert.equal(r1.quality.acceptable, false);
  assert.equal(r1.pulse_bpm, null);
  assert.ok(r1.quality.issues.includes('low_fps'));

  // 2) Dark room (luma = 32) -> must recommend fingertip torch fallback
  const dark: FrameRgbSample[] = [];
  for (let i = 0; i < 600; i += 1) dark.push(makeGoodFaceSample(i * (1000 / 30), 75, { luma_mean: 32 }));
  const r2 = estimateVitals(dark);
  assert.equal(r2.quality.acceptable, false);
  assert.equal(r2.pulse_bpm, null);
  assert.ok(r2.quality.issues.includes('too_dark'));
  assert.equal(r2.quality.recommend_finger_fallback, true);

  // 3) Severe backlight clipping
  const glare: FrameRgbSample[] = [];
  for (let i = 0; i < 600; i += 1) glare.push(makeGoodFaceSample(i * (1000 / 30), 75, { luma_mean: 235, clipped_ratio: 0.25 }));
  const r3 = estimateVitals(glare);
  assert.equal(r3.quality.acceptable, false);
  assert.equal(r3.pulse_bpm, null);
  assert.ok(r3.quality.issues.includes('too_bright'));

  // 4) Continuous head shake
  const motion: FrameRgbSample[] = [];
  for (let i = 0; i < 600; i += 1) motion.push(makeGoodFaceSample(i * (1000 / 30), 75, { motion_px: 0.09 }));
  const r4 = estimateVitals(motion);
  assert.equal(r4.quality.acceptable, false);
  assert.equal(r4.pulse_bpm, null);
  assert.ok(r4.quality.issues.includes('excessive_motion'));

  // 5) Pure white noise (low SNR)
  let seed = 12345;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const noise: FrameRgbSample[] = [];
  for (let i = 0; i < 600; i += 1) {
    noise.push({
      t_ms: i * (1000 / 30),
      mode: 'face',
      r: 180 + (rand() - 0.5) * 18,
      g: 135 + (rand() - 0.5) * 18,
      b: 110 + (rand() - 0.5) * 18,
      skin_ratio: 0.88,
      motion_px: 0.005,
      luma_mean: 140,
      clipped_ratio: 0,
    });
  }
  const r5 = estimateVitals(noise);
  assert.equal(r5.quality.acceptable, false);
  assert.equal(r5.pulse_bpm, null);
  assert.ok(r5.quality.issues.includes('low_snr'));
});

test('Fitzpatrick V skin tone RGBA pixel extraction recovers pulse accurately via extractFaceRoiSample', () => {
  const W = 80; const H = 60;
  const state = createRoiTrackerState();
  const samples: FrameRgbSample[] = [];
  const trueBpm = 76;

  // Darker brown skin tone (Fitzpatrick V: RGB ~ [118, 78, 56], Y ~ 88, Cb ~ 108, Cr ~ 150)
  for (let i = 0; i < 600; i += 1) {
    const tMs = i * (1000 / 30);
    const bvp = Math.sin(2 * Math.PI * (trueBpm / 60) * (tMs / 1000));
    const skinR = 118 * (1 - 0.0035 * bvp);
    const skinG = 78 * (1 - 0.0095 * bvp);
    const skinB = 56 * (1 - 0.0055 * bvp);
    const rgba = makeRgbaFrame(W, H, (x, y) => {
      // Face oval centered in frame over cool gray hospital wall
      const nx = (x - W / 2) / (W * 0.24);
      const ny = (y - H / 2) / (H * 0.36);
      return nx * nx + ny * ny <= 1 ? [skinR, skinG, skinB] : [60, 75, 92];
    });
    const sample = extractFaceRoiSample(rgba, W, H, tMs, state, {
      x: W * 0.26, y: H * 0.14, width: W * 0.48, height: H * 0.72,
    });
    samples.push(sample);
  }

  assert.ok(samples[100].skin_ratio > 0.7, `expected high Fitzpatrick V skin coverage, got ${samples[100].skin_ratio}`);
  const res = estimateVitals(samples);
  assert.equal(res.quality.acceptable, true, JSON.stringify(res.quality));
  assert.ok(res.pulse_bpm !== null && Math.abs(res.pulse_bpm - trueBpm) <= 2, `expected ~76 bpm, got ${res.pulse_bpm}`);
});

test('Rear-camera + flash fingertip contact PPG recovers pulse with saturated red and rejects uncovered lens', () => {
  const W = 40; const H = 40;
  // Uncovered neutral room wall must fail finger contact check
  const gray = makeRgbaFrame(W, H, () => [120, 122, 118]);
  const bad = extractFingerRoiSample(gray, W, H, 0);
  assert.ok(bad.skin_ratio < 0.2, `uncovered lens should fail finger contact, got ${bad.skin_ratio}`);

  // Covered lens under LED flash: saturated red (~248) + strong green pulse (~46)
  const samples: FrameRgbSample[] = [];
  const trueBpm = 84;
  let prevR: number | null = null;
  for (let i = 0; i < 600; i += 1) {
    const tMs = i * (1000 / 30);
    const bvp = Math.sin(2 * Math.PI * (trueBpm / 60) * (tMs / 1000));
    const rVal = 249 - 1.2 * bvp;
    const gVal = 46 * (1 - 0.045 * bvp);
    const bVal = 18;
    const rgba = makeRgbaFrame(W, H, () => [rVal, gVal, bVal]);
    const s = extractFingerRoiSample(rgba, W, H, tMs, prevR);
    prevR = s.r;
    samples.push(s);
  }

  assert.ok(samples[50].skin_ratio > 0.9);
  const res = estimateVitals(samples);
  assert.equal(res.quality.acceptable, true, JSON.stringify(res.quality));
  assert.ok(res.pulse_bpm !== null && Math.abs(res.pulse_bpm - trueBpm) <= 1.5, `expected ~84 bpm, got ${res.pulse_bpm}`);
});

test('BP estimation withholds numeric mmHg when uncalibrated, and tracks directional delta when baseline-calibrated', () => {
  const makeAsymmetricTrace = (bpm: number, sharpUpstroke: boolean): FrameRgbSample[] => {
    const out: FrameRgbSample[] = [];
    for (let i = 0; i < 750; i += 1) {
      const tMs = i * (1000 / 30);
      const phase = 2 * Math.PI * (bpm / 60) * (tMs / 1000);
      // Stiffer arteries produce a sharper earlier systolic peak (higher 2nd harmonic phase advance)
      const bvp = sharpUpstroke
        ? Math.sin(phase) + 0.35 * Math.sin(2 * phase + 0.5) + 0.15 * Math.sin(3 * phase + 0.8)
        : Math.sin(phase) + 0.25 * Math.sin(2 * phase - 1.1);
      out.push({
        t_ms: tMs, mode: 'face',
        r: 185 * (1 - 0.004 * bvp),
        g: 138 * (1 - 0.012 * bvp),
        b: 115 * (1 - 0.006 * bvp),
        skin_ratio: 0.9, motion_px: 0.004, luma_mean: 150, clipped_ratio: 0,
      });
    }
    return out;
  };

  // Cold-start uncalibrated: bounded AI screening estimate (always labeled to confirm with cuff)
  const calmTrace = makeAsymmetricTrace(70, false);
  const uncal = estimateVitals(calmTrace, { age_years: 32, gender: 'male', height_cm: 175, weight_kg: 72 });
  assert.equal(uncal.bp_mode, 'uncalibrated_screening');
  assert.ok(uncal.bp_sys_est !== null && uncal.bp_sys_est >= 95 && uncal.bp_sys_est <= 165,
    `expected uncalibrated SBP in [95, 165], got ${uncal.bp_sys_est}`);
  assert.ok(uncal.bp_dia_est !== null && uncal.bp_dia_est >= 60 && uncal.bp_dia_est <= 105,
    `expected uncalibrated DBP in [60, 105], got ${uncal.bp_dia_est}`);
  assert.ok(uncal.cardiac_workload !== null, 'expected non-null cardiac workload');
  assert.ok(uncal.bp_risk_band !== null);
  assert.equal(uncal.bmi, 23.5);
  assert.ok(uncal.whtr !== null && uncal.absi !== null);

  // Baseline-calibrated (120/80 at 70 bpm): elevated HR + stiff waveform must estimate higher SBP & cardiac workload
  const baselineDemo = {
    age_years: 45, gender: 'male' as const, height_cm: 175, weight_kg: 78,
    baseline_bp_sys: 120, baseline_bp_dia: 80, baseline_pulse: 70,
  };
  const calRest = estimateVitals(calmTrace, baselineDemo);
  const calStressed = estimateVitals(makeAsymmetricTrace(102, true), baselineDemo);

  assert.equal(calRest.bp_mode, 'calibrated_trend');
  assert.ok(calRest.bp_sys_est !== null && calRest.bp_dia_est !== null && calRest.cardiac_workload !== null);
  assert.ok(calStressed.bp_sys_est !== null && calStressed.bp_sys_est > calRest.bp_sys_est,
    `stressed SBP (${calStressed.bp_sys_est}) should exceed resting SBP (${calRest.bp_sys_est})`);

  // Anthropometrics sanity check
  const a = computeAnthropometrics({ height_cm: 170, weight_kg: 68, waist_cm: 85 });
  assert.equal(a.bmi, 23.5);
  assert.equal(a.whtr, 0.5);
  assert.ok(a.absi !== null && a.absi > 0.07 && a.absi < 0.09);
});

test('warm-white indoor wall (RGB 215, 210, 200) is rejected as non-skin by extractFaceRoiSample', () => {
  const W = 80; const H = 60;
  const state = createRoiTrackerState();
  const wall = makeRgbaFrame(W, H, () => [215, 210, 200]);
  const sample = extractFaceRoiSample(wall, W, H, 0, state);
  assert.equal(sample.skin_ratio, 0, 'warm-white indoor wall must not pass skin mask');
});

test('extractFaceRoiSample emits 3 aligned patches and Multi-ROI SNR-weighted POS recovers HR with noisy forehead', () => {
  const W = 80; const H = 60;
  const state = createRoiTrackerState();
  const skinOnly = makeRgbaFrame(W, H, () => [182, 136, 112]);
  const one = extractFaceRoiSample(skinOnly, W, H, 0, state, { x: 16, y: 6, width: 48, height: 48 });
  assert.equal(one.patches?.length, 3, 'extractFaceRoiSample must always emit 3 aligned sub-ROI slots');

  // Synthesize 25s trace where forehead patch (index 0) is heavily corrupted by shadow/noise
  // while left & right cheek patches carry a clean 78 bpm cardiac pulse
  let seed = 777;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const trueBpm = 78;
  const samples: FrameRgbSample[] = [];
  for (let i = 0; i < 750; i += 1) {
    const tMs = i * (1000 / 30);
    const bvp = Math.sin(2 * Math.PI * (trueBpm / 60) * (tMs / 1000));
    const noise = (rand() - 0.5) * 14;
    const fR = 175 + noise;
    const fG = 130 + noise;
    const fB = 108 + noise;
    const cR = 185 * (1 - 0.004 * bvp);
    const cG = 138 * (1 - 0.012 * bvp);
    const cB = 114 * (1 - 0.007 * bvp);
    // Deliberately weight forehead heavily in the naive global average so single-ROI fails or degrades
    const avgR = 0.72 * fR + 0.14 * cR + 0.14 * cR;
    const avgG = 0.72 * fG + 0.14 * cG + 0.14 * cG;
    const avgB = 0.72 * fB + 0.14 * cB + 0.14 * cB;
    samples.push({
      t_ms: tMs,
      mode: 'face',
      r: avgR, g: avgG, b: avgB,
      patches: [
        { r: fR, g: fG, b: fB, weight: 200 },
        { r: cR, g: cG, b: cB, weight: 40 },
        { r: cR, g: cG, b: cB, weight: 40 },
      ],
      skin_ratio: 0.9,
      motion_px: 0.004,
      luma_mean: 145,
      clipped_ratio: 0,
    });
  }

  const res = estimateVitals(samples);
  assert.equal(res.quality.acceptable, true, JSON.stringify(res.quality));
  assert.ok(res.pulse_bpm !== null && Math.abs(res.pulse_bpm - trueBpm) <= 2,
    `expected Multi-ROI POS to recover ~${trueBpm} bpm despite noisy forehead, got ${res.pulse_bpm}`);
});

test('cool-white 6500K LED lit skin (204, 188, 184) passes mask while warm-white wall (215, 210, 200) is rejected', () => {
  const W = 80; const H = 60;
  const coolFace = makeRgbaFrame(W, H, () => [204, 188, 184]);
  const sCool = extractFaceRoiSample(coolFace, W, H, 0, createRoiTrackerState(), { x: 16, y: 6, width: 48, height: 48 });
  assert.ok(sCool.skin_ratio > 0.9, `expected cool-white 6500K lit skin to pass mask, got ${sCool.skin_ratio}`);

  const warmWall = makeRgbaFrame(W, H, () => [215, 210, 200]);
  const sWall = extractFaceRoiSample(warmWall, W, H, 0, createRoiTrackerState());
  assert.equal(sWall.skin_ratio, 0, 'warm-white wall must remain rejected');
});

test('blue-channel 6500K LED beat flicker (6x pulse depth) does NOT break HR recovery via extractBvpRg', () => {
  const trueBpm = 74;
  const samples: FrameRgbSample[] = [];
  for (let i = 0; i < 750; i += 1) {
    const tMs = i * (1000 / 30);
    const tSec = tMs / 1000;
    const bvp = Math.sin(2 * Math.PI * (trueBpm / 60) * tSec);
    // Simulate severe 450 nm blue emitter beat flicker at 1.5 Hz (90 bpm) — 6x stronger than real pulse!
    const blueFlicker = 0.06 * Math.sin(2 * Math.PI * 1.5 * tSec);
    samples.push({
      t_ms: tMs,
      mode: 'face',
      r: 204 * (1 - 0.003 * bvp),
      g: 188 * (1 - 0.010 * bvp),
      b: 184 * (1 - 0.005 * bvp + blueFlicker),
      skin_ratio: 0.92,
      motion_px: 0.005,
      luma_mean: 192,
      clipped_ratio: 0.0,
    });
  }

  const res = estimateVitals(samples);
  assert.equal(res.quality.acceptable, true, JSON.stringify(res.quality));
  assert.ok(res.pulse_bpm !== null && Math.abs(res.pulse_bpm - trueBpm) <= 2,
    `expected ~${trueBpm} bpm despite 6x blue-channel LED flicker, got ${res.pulse_bpm}`);
});

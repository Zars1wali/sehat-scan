/**
 * Phase 1 DSP Mathematical & Synthetic Physiological Waveform Accuracy Suite.
 * Runs directly on Node 24 (native TypeScript type stripping, zero browser required):
 *   npm test -w @sehatyar/web
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  SehatScanSession,
  designButterworthBandpass,
  estimateVitals,
  filtfiltBiquad,
  resampleUniformLinear,
  type FrameRgbSample,
} from '../src/lib/rppg/index.ts';

/** Deterministic PRNG (Mulberry32) so tests never flake. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates a realistic 30-second facial RGB video trace with:
 *  - exact cardiac pulse (optional dicrotic 2nd harmonic)
 *  - respiratory amplitude modulation (RIAV) & heart-rate variability (RSA / SDNN)
 *  - strong common-mode specular illumination drift (15%) that POS/CHROM must cancel
 *  - realistic non-uniform browser frame-rate jitter (26..33 fps)
 */
function makeSyntheticFaceTrace(opts: {
  bpm: number;
  rrBpm?: number;
  durationSec?: number;
  hrvAmplitudeMs?: number;
  dicroticRatio?: number;
  driftPct?: number;
  jitterFps?: boolean;
  seed?: number;
  baseRgb?: [number, number, number];
  pulseDepth?: number;
}): FrameRgbSample[] {
  const {
    bpm,
    rrBpm = 16,
    durationSec = 30,
    hrvAmplitudeMs = 0,
    dicroticRatio = 0.28,
    driftPct = 0.15,
    jitterFps = true,
    seed = 42,
    baseRgb = [185, 138, 114],
    pulseDepth = 0.012,
  } = opts;

  const rng = mulberry32(seed);
  const samples: FrameRgbSample[] = [];
  let tMs = 0;
  let phase = 0;
  const rrHz = rrBpm / 60;
  const baseIbiMs = 60000 / bpm;

  while (tMs <= durationSec * 1000) {
    const tSec = tMs / 1000;
    // Instantaneous IBI modulated smoothly at the respiratory frequency (RSA)
    const rsaShiftMs = hrvAmplitudeMs > 0 ? hrvAmplitudeMs * Math.SQRT2 * Math.sin(2 * Math.PI * rrHz * tSec) : 0;
    const instFreqHz = 1000 / Math.max(300, baseIbiMs + rsaShiftMs);
    const dtSec = jitterFps ? 1 / (26 + rng() * 7) : 1 / 30;
    phase += 2 * Math.PI * instFreqHz * dtSec;

    // Asymmetric cardiac pulse (fundamental + systolic harmonic / dicrotic notch)
    const riav = 1 + 0.18 * Math.sin(2 * Math.PI * rrHz * tSec);
    const bvp = riav * (Math.sin(phase) + dicroticRatio * Math.sin(2 * phase - 0.9));

    // Common-mode illumination drift + specular flicker (must be rejected by POS/CHROM)
    const illum = 1 + driftPct * Math.sin(2 * Math.PI * 0.22 * tSec) + 0.03 * Math.sin(2 * Math.PI * 2.4 * tSec);

    // Optical hemoglobin absorption vector [R, G, B] = [-0.33, -0.77, -0.53] (Wang et al. 2017)
    const r = baseRgb[0] * illum * (1 - pulseDepth * 0.33 * bvp) + (rng() - 0.5) * 0.08;
    const g = baseRgb[1] * illum * (1 - pulseDepth * 0.77 * bvp) + (rng() - 0.5) * 0.08;
    const b = baseRgb[2] * illum * (1 - pulseDepth * 0.53 * bvp) + (rng() - 0.5) * 0.08;

    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    samples.push({
      t_ms: tMs,
      mode: 'face',
      r, g, b,
      skin_ratio: 0.88,
      motion_px: 0.008,
      luma_mean: luma,
      clipped_ratio: 0.0,
    });
    tMs += dtSec * 1000;
  }
  return samples;
}

test('filtfiltBiquad introduces zero phase lag on a 1.2 Hz cardiac sinusoid', () => {
  const fs = 30;
  const n = fs * 20;
  const sig = new Float64Array(n);
  for (let i = 0; i < n; i += 1) sig[i] = Math.sin(2 * Math.PI * 1.2 * (i / fs));

  const filtered = filtfiltBiquad(sig, designButterworthBandpass(0.7, 3.5, fs));
  // Check peak alignment in steady middle section (t = 5..15 s)
  let maxCorrLag = 0;
  let maxCorr = -Infinity;
  for (let lag = -5; lag <= 5; lag += 1) {
    let dot = 0;
    for (let i = fs * 5; i < fs * 15; i += 1) dot += sig[i] * filtered[i + lag];
    if (dot > maxCorr) {
      maxCorr = dot;
      maxCorrLag = lag;
    }
  }
  assert.equal(maxCorrLag, 0, 'zero-phase filter must preserve exact peak sample timing');
});

test('resampleUniformLinear reconstructs uniform 30 Hz sine from irregular timestamps', () => {
  const rng = mulberry32(99);
  const tList: number[] = [];
  const vList: number[] = [];
  let t = 0;
  while (t <= 10000) {
    tList.push(t);
    vList.push(Math.sin(2 * Math.PI * 1.25 * (t / 1000)));
    t += 1000 / (25 + rng() * 9);
  }
  const u = resampleUniformLinear(Float64Array.from(tList), Float64Array.from(vList), 30);
  assert.ok(u.length >= 295 && u.length <= 305, `expected ~300 samples, got ${u.length}`);
  // Spot-check midpoint value accuracy
  const midIdx = 150;
  const expected = Math.sin(2 * Math.PI * 1.25 * (midIdx / 30));
  assert.ok(Math.abs(u[midIdx] - expected) < 0.03, `interpolation error too large: ${u[midIdx]} vs ${expected}`);
});

test('recovers accurate HR across bradycardia (48), normal (72), febrile (115), and tachycardia (155) under 15% drift + jitter', () => {
  const cases = [
    { bpm: 48, rr: 12 },
    { bpm: 72, rr: 16 },
    { bpm: 115, rr: 22 },
    { bpm: 155, rr: 28 },
  ];
  for (const c of cases) {
    const trace = makeSyntheticFaceTrace({ bpm: c.bpm, rrBpm: c.rr, driftPct: 0.15, jitterFps: true, seed: c.bpm });
    const res = estimateVitals(trace);
    assert.equal(res.quality.acceptable, true, `case ${c.bpm} bpm should pass quality gate: ${JSON.stringify(res.quality)}`);
    assert.ok(res.pulse_bpm !== null, `case ${c.bpm} bpm produced null pulse`);
    assert.ok(
      Math.abs(res.pulse_bpm - c.bpm) <= 1.5,
      `case ${c.bpm} bpm error too high: estimated ${res.pulse_bpm}`,
    );
    assert.ok(res.resp_rate_bpm !== null, `case ${c.bpm} bpm produced null resp rate`);
    assert.ok(
      Math.abs(res.resp_rate_bpm - c.rr) <= 2.5,
      `case ${c.bpm} bpm RR error: estimated ${res.resp_rate_bpm} vs ${c.rr}`,
    );
  }
});

test('computes HRV (SDNN) accurately and maps Baevsky Stress Index on modulated IBI trace', () => {
  // Generate 30s trace with explicit known beat-to-beat SDNN (~45 ms) via slow 0.12 Hz RSA modulation
  const trace = makeSyntheticFaceTrace({
    bpm: 70,
    rrBpm: 8,
    hrvAmplitudeMs: 48,
    dicroticRatio: 0.15,
    driftPct: 0.10,
    jitterFps: true,
    seed: 707,
  });
  const res = estimateVitals(trace);
  assert.equal(res.quality.acceptable, true);
  assert.ok(res.hrv_sdnn_ms !== null, 'SDNN should be computed on clean high-SNR trace');
  assert.ok(
    Math.abs(res.hrv_sdnn_ms - 45) <= 6,
    `expected SDNN near 45 ms, got ${res.hrv_sdnn_ms} ms`,
  );
  assert.ok(res.hrv_rmssd_ms !== null && res.hrv_rmssd_ms > 5);
  assert.ok(res.stress_index !== null && res.stress_index >= 5 && res.stress_index <= 100);
});

test('second-harmonic immunity: strong dicrotic notch at 2*f0 does NOT double-count 72 bpm as 144 bpm', () => {
  const trace = makeSyntheticFaceTrace({
    bpm: 72,
    dicroticRatio: 0.85,
    driftPct: 0.08,
    seed: 144,
  });
  const res = estimateVitals(trace);
  assert.equal(res.quality.acceptable, true);
  assert.ok(res.pulse_bpm !== null && Math.abs(res.pulse_bpm - 72) <= 2, `harmonic double-count detected: ${res.pulse_bpm}`);
});

test('SehatScanSession pauses valid-time progress during bad motion and completes cleanly at 30s', () => {
  const session = new SehatScanSession('face', 15);
  const trace = makeSyntheticFaceTrace({ bpm: 78, durationSec: 22, jitterFps: false, seed: 303 });

  // Inject 3 seconds of severe head motion in the middle (frames 90..180)
  for (let i = 90; i < 180; i += 1) {
    trace[i] = { ...trace[i], motion_px: 0.14 };
  }

  let pausedValid = 0;
  let finalReady = false;
  for (let i = 0; i < trace.length; i += 1) {
    const snap = session.pushSample(trace[i]);
    if (i === 175) pausedValid = session.liveSnapshot().valid_sec;
    if (snap?.ready) {
      finalReady = true;
      break;
    }
  }
  // At frame 175 (~5.8s elapsed), ~3s were invalid motion so valid_sec must remain <= 3.5s
  assert.ok(pausedValid <= 3.6, `expected valid_sec paused during motion, got ${pausedValid}`);
  assert.equal(finalReady, true, 'session should reach ready once 15s of valid frames accumulate');
  const final = session.finalize();
  assert.ok(final.pulse_bpm !== null && Math.abs(final.pulse_bpm - 78) <= 2);
});

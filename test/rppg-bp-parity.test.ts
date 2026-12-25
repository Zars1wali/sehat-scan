/**
 * Python-to-TypeScript numerical parity test for VitalDB (CC-BY-4.0) Histogram-GBDT BP models,
 * 15-feature PWA/VPG/APG morphology verification, and SehatYaar.pk zero-PII calibration flywheel test.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  MODEL_META,
  estimateVitals,
  extractPwaFeatures,
  predictCalibratedDeltaBp,
  predictColdBp,
  type FrameRgbSample,
} from '../src/lib/rppg/index.ts';
import {
  CALIBRATION_CSV_HEADER,
  buildCalibrationRecord,
  serializeCalibrationCsv,
} from '../integrations/sehatyaar-calibration-flywheel.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE_PATH = path.join(HERE, 'fixtures', 'bp-parity.json');

interface ParityFixture {
  version: string;
  cold: Array<{ x: Array<number | null>; sbp: number; dbp: number }>;
  pair: Array<{ x: Array<number | null>; dsbp: number; ddbp: number }>;
}

const toFloatVec = (arr: ReadonlyArray<number | null>): Float64Array =>
  Float64Array.from(arr.map((v) => (v === null ? Number.NaN : v)));

test('TypeScript Histogram-GBDT evaluator matches Python sklearn predictions (<0.01 mmHg) across 100 VitalDB samples', () => {
  const raw = fs.readFileSync(FIXTURE_PATH, 'utf8');
  const fixture = JSON.parse(raw) as ParityFixture;

  assert.equal(MODEL_META.version, fixture.version);
  assert.ok(fixture.cold.length >= 50, 'expected >= 50 cold-start parity vectors');
  assert.ok(fixture.pair.length >= 50, 'expected >= 50 calibrated-pair parity vectors');

  let maxErr = 0;
  for (const row of fixture.cold) {
    const pred = predictColdBp(toFloatVec(row.x));
    const eSbp = Math.abs(pred.sbp - row.sbp);
    const eDbp = Math.abs(pred.dbp - row.dbp);
    maxErr = Math.max(maxErr, eSbp, eDbp);
    assert.ok(eSbp < 0.01, `cold SBP mismatch: ts=${pred.sbp} vs py=${row.sbp}`);
    assert.ok(eDbp < 0.01, `cold DBP mismatch: ts=${pred.dbp} vs py=${row.dbp}`);
  }

  for (const row of fixture.pair) {
    const pred = predictCalibratedDeltaBp(toFloatVec(row.x));
    const eDs = Math.abs(pred.dsbp - row.dsbp);
    const eDd = Math.abs(pred.ddbp - row.ddbp);
    maxErr = Math.max(maxErr, eDs, eDd);
    assert.ok(eDs < 0.01, `delta SBP mismatch: ts=${pred.dsbp} vs py=${row.dsbp}`);
    assert.ok(eDd < 0.01, `delta DBP mismatch: ts=${pred.ddbp} vs py=${row.ddbp}`);
  }

  assert.ok(maxErr < 0.01, `overall max parity error too large: ${maxErr}`);
});

test('extractPwaFeatures computes all 15 finite PWA/VPG/APG biomarkers and SehatYaar.pk flywheel serializes zero-PII CSV', () => {
  const fsHz = 30;
  const n = fsHz * 25;
  const bvp = new Float64Array(n);
  const peaks: number[] = [];
  for (let i = 0; i < n; i += 1) {
    const ph = 2 * Math.PI * (72 / 60) * (i / fsHz);
    bvp[i] = Math.sin(ph) + 0.30 * Math.sin(2 * ph - 0.8);
  }
  for (let i = 2; i < n - 2; i += 1) {
    if (bvp[i] > bvp[i - 1] && bvp[i] >= bvp[i + 1] && bvp[i] > 0.5) {
      if (peaks.length === 0 || i - peaks[peaks.length - 1] > 12) peaks.push(i);
    }
  }

  const pwa = extractPwaFeatures(bvp, peaks, fsHz);
  assert.ok(pwa !== null);
  for (const [k, v] of Object.entries(pwa)) {
    assert.ok(Number.isFinite(v), `PWA feature ${k} must be finite, got ${v}`);
  }
  assert.ok(pwa.crest_time_ratio >= 0.08 && pwa.crest_time_ratio <= 0.65);
  assert.ok(pwa.diastolic_time_ratio > 0 && pwa.diastolic_time_ratio < 1);
  assert.ok(pwa.width_25_ratio >= pwa.width_50_ratio && pwa.width_50_ratio >= pwa.width_75_ratio);

  // Verify end-to-end estimateVitals attaches VitalDB-GBDT version + uncertainty metadata
  const samples: FrameRgbSample[] = [];
  for (let i = 0; i < 750; i += 1) {
    const tMs = i * (1000 / 30);
    const v = Math.sin(2 * Math.PI * (72 / 60) * (tMs / 1000)) + 0.25 * Math.sin(4 * Math.PI * (72 / 60) * (tMs / 1000) - 0.9);
    samples.push({
      t_ms: tMs,
      mode: 'face',
      r: 185 * (1 - 0.004 * v),
      g: 138 * (1 - 0.012 * v),
      b: 115 * (1 - 0.006 * v),
      skin_ratio: 0.9,
      motion_px: 0.004,
      luma_mean: 150,
      clipped_ratio: 0,
    });
  }
  const demo = { age_years: 34, gender: 'male' as const, height_cm: 174, weight_kg: 72 };
  const res = estimateVitals(samples, demo);
  assert.equal(res.bp_model_version, 'vitaldb-gbdt-v1');
  assert.ok(res.bp_uncertainty_mmhg !== null && res.bp_uncertainty_mmhg! > 0);

  // Zero-PII flywheel refuses unconsented recordings
  assert.equal(buildCalibrationRecord(res, demo, { cuff_bp_sys: 120, cuff_bp_dia: 80, consent_granted: false }), null);

  const rec = buildCalibrationRecord(res, demo, {
    cuff_bp_sys: 122,
    cuff_bp_dia: 78,
    oximeter_pulse: 72,
    consent_granted: true,
    skin_tone_band: 'III-IV',
  });
  assert.ok(rec !== null);
  const csv = serializeCalibrationCsv([rec]);
  const lines = csv.trim().split('\n');
  assert.equal(lines.length, 2);
  assert.equal(lines[0], CALIBRATION_CSV_HEADER);
  assert.equal(lines[0].split(',').length, lines[1].split(',').length);
});

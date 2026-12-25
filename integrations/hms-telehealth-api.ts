/**
 * Public pre-consultation Sehat Scan token flow for video appointments.
 * Mounted after `hospitalContext` and BEFORE `requireAuth` in app.ts:
 *   GET  /api/public/sehat-scan/:token   minimal non-PHI appointment context + 90-day cuff baseline
 *   POST /api/public/sehat-scan/:token   single-use optical vitals submission (CSRF + quality gated + audited)
 */
import crypto from 'node:crypto';
import { Router, type Request, type Response, type NextFunction } from 'express';
import { config } from '../config.ts';
import { currentTenant, get, hospitalInfo, insert, run, tx } from '../db.ts';
import { audit } from '../audit.ts';
import { nowIso, today } from '../lib/dates.ts';
import { badRequest, conflict, HttpError, notFound, round2 } from '../lib/http.ts';
import { validate, type Schema } from '../lib/validate.ts';
import { patientVitalBaseline, vitalAlerts } from './clinical.ts';
import type { Row } from '../types/index.ts';

const TOKEN_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
const MIN_OPTICAL_QUALITY = 0.55;
const RATE_WINDOW_MS = 15 * 60 * 1000;
const RATE_MAX_REQUESTS = 25;

const ipHits = new Map<string, number[]>();

export function resetScanRateLimit(): void {
  ipHits.clear();
}

function tokenHash(raw: string): string {
  return crypto.createHash('sha256').update(raw).digest('hex');
}

function rateLimit(req: Request, _res: Response, next: NextFunction): void {
  const ip = req.ip || 'unknown';
  const now = Date.now();
  const recent = (ipHits.get(ip) || []).filter((t) => now - t < RATE_WINDOW_MS);
  if (recent.length >= RATE_MAX_REQUESTS) {
    return next(new HttpError(429, 'Too many scan requests from this connection. Please try again in a few minutes.'));
  }
  recent.push(now);
  ipHits.set(ip, recent);
  next();
}

/**
 * Mints a 32-character crypto-random single-use scan token for a video appointment.
 * Stores only SHA-256(token) in `telehealth_scan_tokens`. Valid through the appointment day + 6h buffer.
 */
export function issueTelehealthScanToken(
  appointmentId: number,
  userId?: number | null,
): { token: string; path: string; expires_at: string } | null {
  const a = get("SELECT id, appt_date, appt_time, status, visit_type FROM appointments WHERE id = ?", appointmentId);
  if (!a || a.visit_type !== 'video' || !['booked', 'arrived'].includes(a.status)) return null;

  let raw = '';
  for (let i = 0; i < 32; i += 1) raw += TOKEN_ALPHABET[crypto.randomInt(TOKEN_ALPHABET.length)];

  // Expires 24 hours after the appointment date (or at least 6 hours from now)
  const apptEndMs = Date.parse(`${a.appt_date}T23:59:59Z`) + 6 * 3600e3;
  const expiresAt = new Date(Math.max(Date.now() + 6 * 3600e3, apptEndMs)).toISOString();

  insert('telehealth_scan_tokens', {
    appointment_id: a.id,
    token_hash: tokenHash(raw),
    expires_at: expiresAt,
    created_by: userId ?? null,
    created_at: nowIso(),
  });

  const code = currentTenant().code;
  const qs = code && code !== config.defaultHospitalCode ? `?hospital=${encodeURIComponent(code)}` : '';
  return { token: raw, path: `/scan/${raw}${qs}`, expires_at: expiresAt };
}

/** Links any unattached pre-call patient scan vitals for an appointment onto its newly registered OPD encounter. */
export function linkPendingScanVitals(appointmentId: number, encounterId: number): number {
  const r = run(
    `UPDATE vitals SET encounter_id = ?
      WHERE encounter_id IS NULL
        AND id IN (SELECT vitals_id FROM telehealth_scan_tokens WHERE appointment_id = ? AND vitals_id IS NOT NULL)`,
    encounterId, appointmentId,
  );
  return Number(r.changes);
}

function loadTokenRow(rawToken: string): Row {
  const clean = String(rawToken || '').trim();
  if (!/^[A-Za-z0-9]{16,64}$/.test(clean)) throw notFound('Scan link');
  const row = get(
    `SELECT t.*, a.patient_id, a.doctor_id, a.department_id, a.appt_date, a.appt_time, a.status AS appt_status,
            a.visit_type, a.encounter_id, p.name AS patient_name, u.full_name AS doctor_name, d.name AS department_name
       FROM telehealth_scan_tokens t
       JOIN appointments a ON a.id = t.appointment_id
       JOIN patients p ON p.id = a.patient_id
       LEFT JOIN users u ON u.id = a.doctor_id
       LEFT JOIN departments d ON d.id = a.department_id
      WHERE t.token_hash = ?`,
    tokenHash(clean),
  );
  if (!row) throw notFound('Scan link');
  if (row.visit_type !== 'video' || !['booked', 'arrived'].includes(row.appt_status)) {
    throw new HttpError(410, 'This video consultation is no longer open for a pre-call vital scan.');
  }
  if (Date.parse(row.expires_at) < Date.now()) {
    throw new HttpError(410, 'This vital scan link has expired. Ask the hospital reception for a fresh link.');
  }
  return row;
}

const firstName = (name: unknown) => String(name || '').trim().split(/\s+/)[0] || 'Patient';

const submitSchema = {
  mode: { type: 'enum', values: ['face', 'finger'], required: true },
  pulse: { type: 'int', min: 30, max: 240, required: true },
  resp_rate: { type: 'int', min: 6, max: 60 },
  hrv_sdnn_ms: { type: 'number', min: 5, max: 400 },
  stress_index: { type: 'int', min: 0, max: 100 },
  bp_sys: { type: 'int', min: 60, max: 250 },
  bp_dia: { type: 'int', min: 35, max: 160 },
  bp_mode: { type: 'enum', values: ['calibrated_trend', 'uncalibrated_screening'] },
  cardiac_workload: { type: 'int', min: 30, max: 600 },
  weight_kg: { type: 'number', min: 5, max: 400 },
  height_cm: { type: 'number', min: 50, max: 250 },
  signal_quality: { type: 'number', min: 0, max: 1, required: true },
  notes: { type: 'string', max: 400 },
} satisfies Schema;

const router = Router();
router.use(rateLimit);

router.get('/:token', (req, res) => {
  const row = loadTokenRow(String(req.params.token || ''));
  const base = patientVitalBaseline(row.patient_id);
  const info = hospitalInfo();
  res.json({
    hospital_name: info.name,
    hospital_code: currentTenant().code,
    patient_first_name: firstName(row.patient_name),
    doctor_name: row.doctor_name || 'Your Doctor',
    department_name: row.department_name || null,
    appt_date: row.appt_date,
    appt_time: row.appt_time,
    is_today: row.appt_date === today(),
    used: !!row.used_at,
    has_cuff_baseline: !!base.baseline_bp,
    demographics: {
      age_years: base.age_years,
      gender: base.gender,
      height_cm: base.height_cm,
      weight_kg: base.weight_kg,
      baseline_bp_sys: base.baseline_bp?.bp_sys ?? null,
      baseline_bp_dia: base.baseline_bp?.bp_dia ?? null,
      baseline_pulse: base.baseline_bp?.pulse ?? null,
    },
  });
});

router.post('/:token', (req, res) => {
  const row = loadTokenRow(String(req.params.token || ''));
  if (row.used_at) throw conflict('A vital scan has already been submitted with this link.');

  const d = validate(req.body, submitSchema);
  if (d.signal_quality < MIN_OPTICAL_QUALITY) {
    throw badRequest('Signal quality is too low (minimum 0.55). Please retry in better lighting or use Fingertip + Flash mode.', {
      signal_quality: 'must be at least 0.55',
    });
  }
  if ((d.bp_sys != null) !== (d.bp_dia != null)) {
    throw badRequest('Both systolic and diastolic blood pressure are required together', { bp_dia: 'required with bp_sys' });
  }
  if (d.bp_sys != null && d.bp_dia >= d.bp_sys) {
    throw badRequest('Diastolic pressure must be lower than systolic', { bp_dia: 'must be below bp_sys' });
  }

  const base = patientVitalBaseline(row.patient_id);
  // Cold-start safety: refuse numeric BP submission unless a 90-day cuff baseline exists on file
  const hasCuff = !!base.baseline_bp;
  const bpSys = hasCuff && d.bp_sys != null ? d.bp_sys : null;
  const bpDia = hasCuff && d.bp_dia != null ? d.bp_dia : null;
  const bpMode = bpSys != null ? 'calibrated_trend' : 'uncalibrated_screening';

  const source = d.mode === 'finger' ? 'ppg_finger' : 'rppg_face';
  const bmi = d.weight_kg != null && d.height_cm != null ? round2(d.weight_kg / ((d.height_cm / 100) ** 2)) : null;

  const saved = tx(() => {
    // Re-check single-use guard inside transaction
    const fresh = get('SELECT used_at FROM telehealth_scan_tokens WHERE id = ?', row.id);
    if (fresh?.used_at) throw conflict('A vital scan has already been submitted with this link.');

    const vitalsId = insert('vitals', {
      patient_id: row.patient_id,
      encounter_id: row.encounter_id ?? null,
      recorded_at: nowIso(),
      recorded_by: null,
      pulse: d.pulse,
      resp_rate: d.resp_rate ?? null,
      bp_sys: bpSys,
      bp_dia: bpDia,
      weight_kg: d.weight_kg != null ? Math.round(d.weight_kg * 10) / 10 : null,
      height_cm: d.height_cm != null ? Math.round(d.height_cm * 10) / 10 : null,
      bmi,
      source,
      signal_quality: round2(d.signal_quality),
      hrv_sdnn_ms: d.hrv_sdnn_ms != null ? Math.round(d.hrv_sdnn_ms * 10) / 10 : null,
      stress_index: d.stress_index ?? null,
      cardiac_workload: bpSys != null ? (d.cardiac_workload ?? Math.round((d.pulse * bpSys) / 60)) : null,
      bp_mode: bpMode,
      notes: d.notes || `Pre-video-consult Sehat Scan (${d.mode === 'finger' ? 'fingertip PPG' : 'facial rPPG'}, confidence ${Math.round(d.signal_quality * 100)}%)`,
    });

    run('UPDATE telehealth_scan_tokens SET used_at = ?, vitals_id = ? WHERE id = ?', nowIso(), vitalsId, row.id);
    return get('SELECT * FROM vitals WHERE id = ?', vitalsId)!;
  });

  audit(req, 'patient_sehat_scan', 'vitals', saved.id, {
    patient_id: row.patient_id,
    username: 'patient_scan',
    detail: { appointment_id: row.appointment_id, source, signal_quality: saved.signal_quality, bp_mode: bpMode },
  });

  res.status(201).json({
    id: saved.id,
    encounter_id: saved.encounter_id,
    source: saved.source,
    signal_quality: saved.signal_quality,
    bp_mode: saved.bp_mode,
    alerts: vitalAlerts(saved),
  });
});

export default router;

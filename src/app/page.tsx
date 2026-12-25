'use client';

import { useState } from 'react';
import { SehatScanPanel } from '@/components/SehatScanPanel';
import type { DemographicsInput, SehatScanResult } from '@/lib/rppg';

export default function HomePage() {
  const [lastResult, setLastResult] = useState<{ res: SehatScanResult; demo: DemographicsInput } | null>(null);
  const [scanKey, setScanKey] = useState(0);

  return (
    <main className="ss-main">
      <header className="ss-header">
        <div>
          <span className="ss-eyebrow">SehatYaar · Sehat Scan</span>
          <h1 className="ss-title">30-Second Vital Scan</h1>
        </div>
        <span className="ss-badge ss-badge-primary">● 100% On-Device Privacy</span>
      </header>

      <section className="ss-card">
        {lastResult ? (
          <div className="ss-stack">
            <div className="ss-alert ss-alert-info">
              <span>
                Scan complete ({lastResult.res.mode === 'finger' ? 'Fingertip PPG' : 'Facial rPPG'} · confidence{' '}
                {Math.round(lastResult.res.quality.score * 100)}% · SNR {lastResult.res.quality.snr_db} dB).
              </span>
            </div>

            <div className="ss-grid-4">
              <div className="ss-metric">
                <span className="ss-metric-label">Heart Rate</span>
                <div className="ss-metric-value">
                  {lastResult.res.pulse_bpm ?? '—'} <span className="ss-metric-unit">bpm</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">BP Upper (Systolic)</span>
                <div className="ss-metric-value">
                  {lastResult.res.bp_sys_est ?? '—'} <span className="ss-metric-unit">mmHg</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">BP Lower (Diastolic)</span>
                <div className="ss-metric-value">
                  {lastResult.res.bp_dia_est ?? '—'} <span className="ss-metric-unit">mmHg</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">Breathing Rate</span>
                <div className="ss-metric-value">
                  {lastResult.res.resp_rate_bpm ?? '—'} <span className="ss-metric-unit">/min</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">HRV (SDNN)</span>
                <div className="ss-metric-value">
                  {lastResult.res.hrv_sdnn_ms ?? '—'} <span className="ss-metric-unit">ms</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">Mental Stress</span>
                <div className="ss-metric-value">
                  {lastResult.res.stress_index ?? '—'} <span className="ss-metric-unit">/100</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">MAP (Mean Arterial)</span>
                <div className="ss-metric-value-sm">
                  {lastResult.res.bp_sys_est !== null && lastResult.res.bp_dia_est !== null
                    ? Math.round(lastResult.res.bp_dia_est + (lastResult.res.bp_sys_est - lastResult.res.bp_dia_est) / 3)
                    : '—'}{' '}
                  <span className="ss-metric-unit">mmHg</span>
                </div>
              </div>
              <div className="ss-metric">
                <span className="ss-metric-label">Cardiac Workload</span>
                <div className="ss-metric-value-sm">
                  {lastResult.res.cardiac_workload ?? '—'} <span className="ss-metric-unit">mmHg/s</span>
                </div>
              </div>
            </div>

            {lastResult.res.bp_risk_band || lastResult.res.bmi !== null ? (
              <div className="ss-meta-strip">
                {lastResult.res.bp_risk_band ? (
                  <span>BP Band: <b>{lastResult.res.bp_risk_band.replace(/_/g, ' ')}</b></span>
                ) : null}
                {lastResult.res.bmi !== null ? <span>BMI: <b>{lastResult.res.bmi}</b></span> : null}
                {lastResult.res.whtr !== null ? <span>Waist-to-Height: <b>{lastResult.res.whtr}</b></span> : null}
                {lastResult.res.absi !== null ? <span>Body Shape Index: <b>{lastResult.res.absi}</b></span> : null}
              </div>
            ) : null}

            <div className="ss-panel ss-panel-text">
              <strong style={{ color: 'var(--ink)' }}>Manual / Device Vitals Needed for Clinic Diagnosis:</strong>{' '}
              Body Temperature (°F/°C) and Oxygen Saturation (SpO₂ %) cannot be read by a phone camera — please measure them with a thermometer and pulse oximeter if needed for your doctor consultation.
            </div>

            <p className="ss-muted">
              Nothing was uploaded or saved to a server. Blood pressure is an AI Screening Estimate
              {lastResult.res.bp_model_version ? ` (${lastResult.res.bp_model_version}` : ''}
              {lastResult.res.bp_uncertainty_mmhg ? ` · ±${lastResult.res.bp_uncertainty_mmhg} mmHg held-out VitalDB MAE)` : lastResult.res.bp_model_version ? ')' : ''} — confirm with a medical BP cuff.
            </p>

            <div className="ss-actions">
              <button
                type="button"
                className="ss-btn ss-btn-primary"
                onClick={() => {
                  setLastResult(null);
                  setScanKey((k) => k + 1);
                }}
              >
                Scan Again
              </button>
            </div>
          </div>
        ) : (
          <SehatScanPanel
            key={scanKey}
            allowBpOptIn={false}
            submitLabel="Show Final Summary"
            onConfirm={(res, { demographics }) => {
              setLastResult({ res, demo: demographics });
            }}
          />
        )}
      </section>
    </main>
  );
}

'use client';
/**
 * Standalone 30-second Sehat Scan camera panel (bilingual English + Roman Urdu).
 * Runs 100% on-device with zero external dependencies, zero ML/WASM downloads,
 * and zero video uploads. Supports Selfie Face rPPG and Rear-Camera + Flash Fingertip PPG.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  BpRiskBand,
  DemographicsInput,
  FaceBox,
  LiveScanSnapshot,
  QualityIssue,
  ScanMode,
  SehatScanResult,
} from '@/lib/rppg';
import type { WorkerInMessage, WorkerOutMessage } from './rppg.worker';

export interface SehatScanPanelProps {
  initialDemographics?: DemographicsInput;
  allowBpOptIn?: boolean;
  submitLabel?: string;
  onConfirm: (result: SehatScanResult, opts: { includeBp: boolean; demographics: DemographicsInput }) => void | Promise<void>;
  onCancel?: () => void;
}

type Lang = 'en' | 'ur';

interface BrowserFaceDetector {
  detect(source: HTMLVideoElement): Promise<Array<{ boundingBox: DOMRectReadOnly }>>;
}

const MAX_FRAME_DIM = 180;
const SCAN_SECONDS = 30;

const ISSUE_TEXT: Record<QualityIssue, { en: string; ur: string }> = {
  low_fps: { en: 'Camera frame rate is slow — close other apps', ur: 'Camera slow hai — doosri apps band karein' },
  too_dark: { en: 'Too dark — face a window or bright lamp', ur: 'Andhera hai — roshni ki taraf chehra karein' },
  too_bright: { en: 'Harsh white light or glare — angle slightly away from overhead bulb', ur: 'Tez safed bulb ki chamak hai — roshni se thora side par hon' },
  face_not_centered: { en: 'Center your face inside the oval', ur: 'Apna chehra gheray ke andar rakhein' },
  finger_not_detected: { en: 'Cover the rear camera and flash gently with your fingertip', ur: 'Peechlay camera aur flash par ungli rakhein' },
  excessive_motion: { en: 'Hold still for accurate readings', ur: 'Bilkul saakit rahein, hilein mat' },
  low_snr: { en: 'Locking onto pulse signal — keep steady', ur: 'Nabz ka signal pakar rahay hain — saakit rahein' },
};

const BP_BAND_META: Record<BpRiskBand, { label: string; className: string }> = {
  normal_likely: { label: 'Normal Screening Band', className: 'ss-badge ss-badge-success' },
  borderline_check_cuff: { label: 'Borderline — Check with BP Cuff', className: 'ss-badge ss-badge-warn' },
  elevated_verify_with_cuff: { label: 'Elevated Risk — Confirm with BP Cuff', className: 'ss-badge ss-badge-danger' },
};

function drawWaveform(canvas: HTMLCanvasElement | null, points: ReadonlyArray<number>): void {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const { width: w, height: h } = canvas;
  ctx.clearRect(0, 0, w, h);
  if (points.length < 2) return;

  ctx.strokeStyle = '#0d9f8f';
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < points.length; i += 1) {
    const x = (i / (points.length - 1)) * w;
    const norm = Math.max(-2.6, Math.min(2.6, points[i])) / 2.6;
    const y = h / 2 - norm * (h * 0.4);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

export function SehatScanPanel({
  initialDemographics,
  allowBpOptIn = true,
  submitLabel = 'Show Final Summary',
  onConfirm,
  onCancel,
}: SehatScanPanelProps) {
  const [lang, setLang] = useState<Lang>('en');
  const [mode, setMode] = useState<ScanMode>('face');
  const [phase, setPhase] = useState<'setup' | 'scanning' | 'result'>('setup');
  const [camError, setCamError] = useState<string | null>(null);
  const [torchOn, setTorchOn] = useState(false);
  const [snapshot, setSnapshot] = useState<LiveScanSnapshot | null>(null);
  const [result, setResult] = useState<SehatScanResult | null>(null);
  const [includeBp, setIncludeBp] = useState(false);
  const [saving, setSaving] = useState(false);

  const [heightCm, setHeightCm] = useState(initialDemographics?.height_cm ? String(initialDemographics.height_cm) : '');
  const [weightKg, setWeightKg] = useState(initialDemographics?.weight_kg ? String(initialDemographics.weight_kg) : '');
  const [ageYears, setAgeYears] = useState(initialDemographics?.age_years ? String(initialDemographics.age_years) : '');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const rafRef = useRef<number | null>(null);
  const rvfcRef = useRef<number | null>(null);
  const lockTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const offCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectorRef = useRef<BrowserFaceDetector | null>(null);
  const lastBoxRef = useRef<FaceBox | null>(null);
  const frameCountRef = useRef(0);
  const activeRef = useRef(false);

  const buildDemographics = useCallback((): DemographicsInput => ({
    ...initialDemographics,
    height_cm: heightCm ? Number(heightCm) : initialDemographics?.height_cm ?? null,
    weight_kg: weightKg ? Number(weightKg) : initialDemographics?.weight_kg ?? null,
    age_years: ageYears ? Number(ageYears) : initialDemographics?.age_years ?? null,
  }), [initialDemographics, heightCm, weightKg, ageYears]);

  const stopCapture = useCallback(() => {
    activeRef.current = false;
    if (lockTimerRef.current !== null) {
      clearTimeout(lockTimerRef.current);
      lockTimerRef.current = null;
    }
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (rvfcRef.current !== null && videoRef.current) {
      const v = videoRef.current as HTMLVideoElement & { cancelVideoFrameCallback?: (id: number) => void };
      v.cancelVideoFrameCallback?.(rvfcRef.current);
      rvfcRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop();
      streamRef.current = null;
    }
    if (workerRef.current) {
      workerRef.current.terminate();
      workerRef.current = null;
    }
    setTorchOn(false);
  }, []);

  useEffect(() => stopCapture, [stopCapture]);

  useEffect(() => {
    const pts = phase === 'result' ? (result?.waveform ?? []) : (snapshot?.waveform ?? []);
    drawWaveform(waveCanvasRef.current, pts);
  }, [phase, snapshot, result]);

  const startScan = useCallback(async (chosenMode: ScanMode) => {
    stopCapture();
    setMode(chosenMode);
    setCamError(null);
    setSnapshot(null);
    setResult(null);
    setIncludeBp(false);
    setPhase('scanning');

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setCamError('Camera access is not available in this browser (HTTPS or localhost is required).');
      setPhase('setup');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: chosenMode === 'finger' ? { ideal: 'environment' } : { ideal: 'user' },
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, min: 24 },
        },
      });
      streamRef.current = stream;

      const track = stream.getVideoTracks()[0];
      if (chosenMode === 'finger' && track?.applyConstraints) {
        try {
          await track.applyConstraints({ advanced: [{ torch: true } as MediaTrackConstraintSet] });
          setTorchOn(true);
        } catch {
          setTorchOn(false);
        }
      }

      const video = videoRef.current;
      if (video) {
        video.srcObject = stream;
        await video.play();
      }

      // Lock AE/AWB/AF after 1.2s warm-up where supported to stop mobile ISP brightness pumping
      if (track?.applyConstraints) {
        lockTimerRef.current = setTimeout(() => {
          lockTimerRef.current = null;
          if (!activeRef.current || track.readyState !== 'live') return;
          try {
            const caps = (track.getCapabilities?.() ?? {}) as Record<string, unknown>;
            const lock: Record<string, string> = {};
            if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('manual')) lock.exposureMode = 'manual';
            if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes('manual')) lock.whiteBalanceMode = 'manual';
            if (Array.isArray(caps.focusMode) && caps.focusMode.includes('manual')) lock.focusMode = 'manual';
            if (Object.keys(lock).length > 0) {
              void track.applyConstraints({ advanced: [lock as MediaTrackConstraintSet] }).catch(() => { /* optional lock */ });
            }
          } catch { /* unsupported browser */ }
        }, 1200);
      }

      const FaceDetCtor = (window as unknown as {
        FaceDetector?: new (opts?: { fastMode?: boolean; maxDetectedFaces?: number }) => BrowserFaceDetector;
      }).FaceDetector;
      detectorRef.current = chosenMode === 'face' && FaceDetCtor ? new FaceDetCtor({ fastMode: true, maxDetectedFaces: 1 }) : null;
      lastBoxRef.current = null;
      frameCountRef.current = 0;

      if (!offCanvasRef.current) offCanvasRef.current = document.createElement('canvas');

      const worker = new Worker(new URL('./rppg.worker.ts', import.meta.url));
      workerRef.current = worker;
      worker.onmessage = (ev: MessageEvent<WorkerOutMessage>) => {
        if (ev.data.type === 'snapshot') {
          setSnapshot(ev.data.snapshot);
        } else if (ev.data.type === 'final') {
          const finalRes = ev.data.result;
          setResult(finalRes);
          setIncludeBp(finalRes.bp_mode === 'calibrated_trend' && finalRes.bp_sys_est !== null);
          stopCapture();
          setPhase('result');
        }
      };

      const initMsg: WorkerInMessage = {
        type: 'init',
        mode: chosenMode,
        targetSec: SCAN_SECONDS,
        demographics: buildDemographics(),
      };
      worker.postMessage(initMsg);
      activeRef.current = true;

      let lastVideoTime = -1;
      const processNewFrame = (tMs: number) => {
        if (!activeRef.current || !videoRef.current || !offCanvasRef.current || !workerRef.current) return;
        const v = videoRef.current;
        if (v.readyState < 2 || v.videoWidth <= 0 || v.videoHeight <= 0) return;
        if (v.currentTime === lastVideoTime) return;
        lastVideoTime = v.currentTime;

        const scale = Math.min(1, MAX_FRAME_DIM / Math.max(v.videoWidth, v.videoHeight));
        const fw = Math.max(80, Math.round(v.videoWidth * scale));
        const fh = Math.max(80, Math.round(v.videoHeight * scale));
        if (offCanvasRef.current.width !== fw || offCanvasRef.current.height !== fh) {
          offCanvasRef.current.width = fw;
          offCanvasRef.current.height = fh;
        }
        const offCtx = offCanvasRef.current.getContext('2d', { willReadFrequently: true });
        if (!offCtx) return;

        offCtx.drawImage(v, 0, 0, fw, fh);
        const img = offCtx.getImageData(0, 0, fw, fh);

        frameCountRef.current += 1;
        if (chosenMode === 'face' && detectorRef.current && frameCountRef.current % 6 === 1) {
          const sx = fw / v.videoWidth;
          const sy = fh / v.videoHeight;
          void detectorRef.current.detect(v).then((faces) => {
            if (faces[0]?.boundingBox) {
              const b = faces[0].boundingBox;
              lastBoxRef.current = { x: b.x * sx, y: b.y * sy, width: b.width * sx, height: b.height * sy };
            }
          }).catch(() => { /* fallback skin ROI takes over seamlessly */ });
        }

        const buf = img.data.buffer;
        const msg: WorkerInMessage = {
          type: 'frame',
          buffer: buf,
          width: fw,
          height: fh,
          tMs,
          detectedBox: lastBoxRef.current,
        };
        workerRef.current.postMessage(msg, [buf]);
      };

      const vEl = videoRef.current as (HTMLVideoElement & {
        requestVideoFrameCallback?: (cb: (now: number) => void) => number;
      }) | null;

      if (vEl?.requestVideoFrameCallback) {
        const onVideoFrame = (now: number) => {
          if (!activeRef.current) return;
          processNewFrame(now);
          rvfcRef.current = vEl.requestVideoFrameCallback!(onVideoFrame);
        };
        rvfcRef.current = vEl.requestVideoFrameCallback(onVideoFrame);
      } else {
        const pumpFrame = (tMs: number) => {
          if (!activeRef.current) return;
          processNewFrame(tMs);
          rafRef.current = requestAnimationFrame(pumpFrame);
        };
        rafRef.current = requestAnimationFrame(pumpFrame);
      }
    } catch (err) {
      stopCapture();
      const msg = err instanceof Error ? err.message : 'Camera permission was denied.';
      setCamError(`Could not start camera: ${msg}`);
      setPhase('setup');
    }
  }, [buildDemographics, stopCapture]);

  const handleConfirm = async () => {
    if (!result || !result.quality.acceptable) return;
    setSaving(true);
    try {
      await onConfirm(result, { includeBp: allowBpOptIn && includeBp, demographics: buildDemographics() });
    } finally {
      setSaving(false);
    }
  };

  const hasBaseline = Boolean(initialDemographics?.baseline_bp_sys && initialDemographics?.baseline_bp_dia);
  const progressPct = Math.round((snapshot?.progress ?? 0) * 100);
  const remainingSec = Math.max(0, Math.ceil(SCAN_SECONDS - (snapshot?.valid_sec ?? 0)));
  const primaryIssue = snapshot?.quality.issues[0];

  return (
    <div className="ss-stack">
      <div className="ss-row-between">
        <div role="group" aria-label="Scan mode" className="ss-seg">
          <button
            type="button"
            className={`ss-seg-btn ${mode === 'face' ? 'active' : ''}`}
            onClick={() => (phase === 'scanning' ? void startScan('face') : setMode('face'))}
          >
            Face Scan (Selfie)
          </button>
          <button
            type="button"
            className={`ss-seg-btn ${mode === 'finger' ? 'active' : ''}`}
            onClick={() => (phase === 'scanning' ? void startScan('finger') : setMode('finger'))}
          >
            Fingertip + Flash
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          {hasBaseline ? (
            <span className="ss-badge ss-badge-info">
              Cuff baseline: {initialDemographics?.baseline_bp_sys}/{initialDemographics?.baseline_bp_dia}
            </span>
          ) : (
            <span className="ss-badge">No 90-day cuff BP baseline</span>
          )}
          <button type="button" className="ss-btn ss-btn-sm" onClick={() => setLang((l) => (l === 'en' ? 'ur' : 'en'))}>
            {lang === 'en' ? 'Roman Urdu' : 'English'}
          </button>
        </div>
      </div>

      {camError ? <div className="ss-alert ss-alert-danger">{camError}</div> : null}

      {phase === 'setup' ? (
        <div className="ss-stack">
          <div className="ss-panel ss-panel-text">
            <strong style={{ color: 'var(--ink)' }}>
              {lang === 'en' ? 'Before starting the 30-second scan:' : '30 second scan shuru karne se pehle:'}
            </strong>
            <ul>
              {mode === 'face' ? (
                <>
                  <li>{lang === 'en' ? 'Sit still facing soft front lighting (avoid bright windows behind you).' : 'Roshni ki taraf munh karke bilkul saakit baithein.'}</li>
                  <li>{lang === 'en' ? 'Remove glasses/hats if possible and look steadily into the camera.' : 'Chashma ya topi utaar dein aur seedha camera ki taraf dekhein.'}</li>
                  <li>{lang === 'en' ? '100% private: video stays on your device and is never uploaded.' : '100% mehfooz: video aapke phone par hi process hoti hai, upload nahi hoti.'}</li>
                </>
              ) : (
                <>
                  <li>{lang === 'en' ? 'Place your index fingertip gently over the rear camera lens and LED flash.' : 'Apni ungli peechlay camera aur flash light par narmi se rakhein.'}</li>
                  <li>{lang === 'en' ? 'Ideal for dim rooms, low-end phones, or higher pulse stability.' : 'Kam roshni aur behtar accuracy ke liye behtareen mode.'}</li>
                </>
              )}
            </ul>
          </div>

          <div className="ss-fields">
            <label className="ss-label">
              Height (cm)
              <input type="number" className="ss-input" value={heightCm} onChange={(e) => setHeightCm(e.target.value)} placeholder="170" min={50} max={250} />
            </label>
            <label className="ss-label">
              Weight (kg)
              <input type="number" className="ss-input" value={weightKg} onChange={(e) => setWeightKg(e.target.value)} placeholder="70" min={5} max={400} step={0.1} />
            </label>
            <label className="ss-label">
              Age (years)
              <input type="number" className="ss-input" value={ageYears} onChange={(e) => setAgeYears(e.target.value)} placeholder="35" min={1} max={120} />
            </label>
          </div>

          <div className="ss-actions">
            {onCancel ? <button type="button" className="ss-btn" onClick={onCancel}>Cancel</button> : null}
            <button type="button" className="ss-btn ss-btn-primary" onClick={() => void startScan(mode)}>
              {lang === 'en' ? 'Start 30s Sehat Scan' : '30s Sehat Scan Shuru Karein'}
            </button>
          </div>
        </div>
      ) : null}

      {phase === 'scanning' ? (
        <div className="ss-stack">
          <div className="ss-video-wrap">
            <video ref={videoRef} playsInline muted className={`ss-video ${mode === 'face' ? 'ss-video-mirror' : ''}`} />
            <svg viewBox="0 0 400 300" className="ss-overlay-svg">
              {mode === 'face' ? (
                <ellipse cx="200" cy="145" rx="88" ry="112" fill="none" stroke={primaryIssue ? '#f59e0b' : '#10b981'} strokeWidth="3.5" strokeDasharray="8 5" />
              ) : (
                <circle cx="200" cy="150" r="68" fill="none" stroke={primaryIssue ? '#f59e0b' : '#ef4444'} strokeWidth="4" />
              )}
            </svg>
            <div className="ss-hud-top">
              <span className="ss-hud-pill">{remainingSec}s remaining · {progressPct}%</span>
              <span className="ss-hud-pill ss-hud-pill-green">
                {snapshot?.provisional_bpm ? `♥ ${snapshot.provisional_bpm} bpm` : (torchOn ? 'Flash ON' : 'Calibrating…')}
              </span>
            </div>
            <div className="ss-hud-bottom">
              <div className="ss-progress-track">
                <div className="ss-progress-fill" style={{ width: `${progressPct}%` }} />
              </div>
              <div className="ss-guidance">
                {primaryIssue
                  ? ISSUE_TEXT[primaryIssue][lang]
                  : (lang === 'en' ? 'Good signal — keep steady' : 'Signal behtareen hai — bilkul saakit rahein')}
              </div>
            </div>
          </div>

          {snapshot?.quality.recommend_finger_fallback ? (
            <div className="ss-alert ss-alert-warn" style={{ alignItems: 'center', justifyContent: 'space-between' }}>
              <span>
                {snapshot.quality.issues.includes('too_dark')
                  ? 'Lighting is too dim for selfie scan. Switch to Fingertip + Flash for higher accuracy.'
                  : 'Pulse signal is weak in selfie mode. Hold steady or switch to Fingertip + Flash.'}
              </span>
              <button type="button" className="ss-btn ss-btn-sm ss-btn-primary" onClick={() => void startScan('finger')}>
                Switch to Fingertip
              </button>
            </div>
          ) : null}

          <div className="ss-wave-box">
            <div className="ss-wave-meta">
              <span>Live Blood Volume Pulse (BVP)</span>
              <span>FPS: {snapshot?.quality.fps ?? 0} · SNR: {snapshot?.quality.snr_db ?? 0} dB</span>
            </div>
            <canvas ref={waveCanvasRef} width={440} height={56} className="ss-wave-canvas" />
          </div>

          <div className="ss-actions">
            <button type="button" className="ss-btn" onClick={() => { stopCapture(); setPhase('setup'); }}>Cancel Scan</button>
          </div>
        </div>
      ) : null}

      {phase === 'result' && result ? (
        <div className="ss-stack">
          {!result.quality.acceptable ? (
            <div className="ss-alert ss-alert-danger">
              <span>
                Signal quality was too low ({Math.round(result.quality.score * 100)}% · SNR {result.quality.snr_db} dB · {result.quality.fps} fps) to report reliable vitals.
                {result.quality.issues.length ? ` (${result.quality.issues.map((i) => ISSUE_TEXT[i].en).join('; ')})` : ''}
              </span>
            </div>
          ) : (
            <div className="ss-alert ss-alert-info">
              <span>
                Scan complete ({result.mode === 'finger' ? 'Fingertip PPG' : 'Facial rPPG'} · confidence {Math.round(result.quality.score * 100)}% · SNR {result.quality.snr_db} dB). Review measurements before saving.
              </span>
            </div>
          )}

          <div className="ss-grid-4">
            <div className="ss-metric">
              <span className="ss-metric-label">Heart Rate</span>
              <div className="ss-metric-value">{result.pulse_bpm ?? '—'} <span className="ss-metric-unit">bpm</span></div>
            </div>
            <div className="ss-metric">
              <span className="ss-metric-label">Breathing Rate</span>
              <div className="ss-metric-value">{result.resp_rate_bpm ?? '—'} <span className="ss-metric-unit">/min</span></div>
            </div>
            <div className="ss-metric">
              <span className="ss-metric-label">HRV (SDNN)</span>
              <div className="ss-metric-value">{result.hrv_sdnn_ms ?? '—'} <span className="ss-metric-unit">ms</span></div>
            </div>
            <div className="ss-metric">
              <span className="ss-metric-label">Mental Stress</span>
              <div className="ss-metric-value">{result.stress_index ?? '—'} <span className="ss-metric-unit">/100</span></div>
            </div>
          </div>

          <div className="ss-panel ss-stack">
            <div className="ss-row-between">
              <strong style={{ fontSize: 13.5 }}>Blood Pressure &amp; Cardiac Workload (Optical Screening)</strong>
              {result.bp_risk_band ? (
                <span className={BP_BAND_META[result.bp_risk_band].className}>{BP_BAND_META[result.bp_risk_band].label}</span>
              ) : null}
            </div>

            {!result.quality.acceptable ? (
              <p className="ss-muted">
                Blood pressure estimation was withheld because signal quality was below the safety threshold. Face softer front light and retake the scan.
              </p>
            ) : result.bp_sys_est !== null && result.bp_dia_est !== null ? (
              <>
                <div className="ss-grid-4">
                  <div className="ss-metric-inner">
                    <span className="ss-metric-label">Upper (Systolic)</span>
                    <div className="ss-metric-value-sm">{result.bp_sys_est} <span className="ss-metric-unit">mmHg</span></div>
                  </div>
                  <div className="ss-metric-inner">
                    <span className="ss-metric-label">Lower (Diastolic)</span>
                    <div className="ss-metric-value-sm">{result.bp_dia_est} <span className="ss-metric-unit">mmHg</span></div>
                  </div>
                  <div className="ss-metric-inner">
                    <span className="ss-metric-label">MAP (Mean)</span>
                    <div className="ss-metric-value-sm">{Math.round(result.bp_dia_est + (result.bp_sys_est - result.bp_dia_est) / 3)} <span className="ss-metric-unit">mmHg</span></div>
                  </div>
                  <div className="ss-metric-inner">
                    <span className="ss-metric-label">Cardiac Workload</span>
                    <div className="ss-metric-value-sm">{result.cardiac_workload ?? '—'} <span className="ss-metric-unit">mmHg/s</span></div>
                  </div>
                </div>
                {result.bp_mode === 'calibrated_trend' ? (
                  <p className="ss-muted">
                    Calibrated to 90-day cuff baseline ({initialDemographics?.baseline_bp_sys}/{initialDemographics?.baseline_bp_dia})
                    {result.bp_model_version ? ` · ${result.bp_model_version}` : ''}
                    {result.bp_uncertainty_mmhg ? ` (±${result.bp_uncertainty_mmhg} mmHg surgical-test MAE)` : ''}. Always confirm abnormal blood pressure with a sphygmomanometer cuff.
                  </p>
                ) : (
                  <p className="ss-muted">
                    AI Screening Estimate
                    {result.bp_uncertainty_mmhg ? ` (±${result.bp_uncertainty_mmhg} mmHg held-out MAE` : ' (±10 mmHg'}
                    {result.bp_model_version ? ` · ${result.bp_model_version}` : ''}
                    {result.bp_uncertainty_mmhg ? ')' : ')'} — Confirm with a BP cuff. Record one hospital cuff reading from the past 90 days to calibrate personal BP trend tracking.
                  </p>
                )}
                {allowBpOptIn && result.bp_mode === 'calibrated_trend' ? (
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 12.5, fontWeight: 600 }}>
                    <input type="checkbox" checked={includeBp} onChange={(e) => setIncludeBp(e.target.checked)} />
                    Include calibrated BP estimate when applying
                  </label>
                ) : null}
              </>
            ) : (
              <p className="ss-muted">
                Blood pressure estimation was unavailable for this scan. Retake the scan while holding still in even front light.
              </p>
            )}

            <p className="ss-divider-note">
              <strong style={{ color: 'var(--ink-2)' }}>Doctor Consultation Note:</strong> Camera screening estimates Heart Rate, BP (Upper/Lower), Breathing Rate, HRV &amp; Stress. Measure Body Temperature (°F/°C) and Oxygen Saturation (SpO₂ %) separately with a thermometer/oximeter.
            </p>
          </div>

          {result.bmi !== null ? (
            <div className="ss-meta-strip">
              <span>BMI: <b>{result.bmi}</b></span>
              {result.whtr !== null ? <span>Waist-to-Height: <b>{result.whtr}</b></span> : null}
              {result.absi !== null ? <span>Body Shape Index: <b>{result.absi}</b></span> : null}
            </div>
          ) : null}

          <div className="ss-wave-box">
            <canvas ref={waveCanvasRef} width={440} height={48} className="ss-wave-canvas" />
          </div>

          <div className="ss-actions">
            <button type="button" className="ss-btn" onClick={() => void startScan(mode)}>Retake Scan</button>
            {mode === 'face' && !result.quality.acceptable ? (
              <button type="button" className="ss-btn ss-btn-primary" onClick={() => void startScan('finger')}>Try Fingertip + Flash</button>
            ) : null}
            {result.quality.acceptable ? (
              <button type="button" className="ss-btn ss-btn-primary" disabled={saving} onClick={() => void handleConfirm()}>
                {saving ? 'Saving…' : submitLabel}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}

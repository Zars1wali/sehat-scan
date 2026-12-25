/**
 * Stateful 30-second Sehat Scan session controller.
 * Accumulates frame samples, tracks valid signal time (pausing progress on bad framing/motion),
 * emits 500 ms live snapshots, and finalizes the full SehatScanResult at 30.0 s.
 */
import type {
  DemographicsInput,
  FrameRgbSample,
  LiveScanSnapshot,
  ScanMode,
  SehatScanResult,
} from './types.ts';
import { estimateVitals } from './vitals.ts';

export class SehatScanSession {
  readonly mode: ScanMode;
  readonly targetSec: number;
  private demographics: DemographicsInput;
  private samples: FrameRgbSample[] = [];
  private validMs = 0;
  private lastTms: number | null = null;
  private lastSnapshotTms = -Infinity;

  constructor(mode: ScanMode = 'face', targetSec = 30, demographics: DemographicsInput = {}) {
    this.mode = mode;
    this.targetSec = Math.max(10, Math.min(60, targetSec));
    this.demographics = { ...demographics };
  }

  setDemographics(demo: DemographicsInput): void {
    this.demographics = { ...this.demographics, ...demo };
  }

  /** Pushes one camera frame sample. Returns a LiveScanSnapshot every ~500 ms (or when scan finishes). */
  pushSample(sample: FrameRgbSample): LiveScanSnapshot | null {
    if (this.lastTms !== null && sample.t_ms <= this.lastTms) return null;
    const dtMs = this.lastTms !== null ? Math.min(120, sample.t_ms - this.lastTms) : 0;
    this.lastTms = sample.t_ms;

    this.samples.push(sample);

    // Count valid acquisition time only when framing & motion pass basic frame gates
    const frameGood = sample.mode === 'finger'
      ? sample.skin_ratio >= 0.60 && sample.luma_mean >= 40
      : sample.skin_ratio >= 0.45 && sample.luma_mean >= 42 && sample.luma_mean <= 232 && sample.motion_px <= 0.06;
    if (frameGood) this.validMs += dtMs;

    // Keep rolling memory bounded to at most targetSec + 10 s (~1200 frames)
    const maxFrames = Math.ceil((this.targetSec + 10) * 35);
    if (this.samples.length > maxFrames) this.samples.shift();

    const ready = this.validMs / 1000 >= this.targetSec;
    if (!ready && sample.t_ms - this.lastSnapshotTms < 500) return null;
    this.lastSnapshotTms = sample.t_ms;
    return this.liveSnapshot();
  }

  liveSnapshot(): LiveScanSnapshot {
    const elapsedSec = this.samples.length >= 2
      ? Math.round(((this.samples[this.samples.length - 1].t_ms - this.samples[0].t_ms) / 1000) * 10) / 10
      : 0;
    const validSec = Math.round((this.validMs / 1000) * 10) / 10;
    const progress = Math.max(0, Math.min(1, validSec / this.targetSec));

    // Compute live provisional metrics on recent window once >= 5 s exist
    const recent = this.samples.slice(-Math.min(this.samples.length, 360));
    const est = estimateVitals(recent, this.demographics);

    return {
      mode: this.mode,
      elapsed_sec: elapsedSec,
      valid_sec: validSec,
      target_sec: this.targetSec,
      progress,
      provisional_bpm: est.pulse_bpm,
      quality: est.quality,
      waveform: est.waveform,
      ready: validSec >= this.targetSec,
    };
  }

  finalize(): SehatScanResult {
    return estimateVitals(this.samples, this.demographics);
  }
}

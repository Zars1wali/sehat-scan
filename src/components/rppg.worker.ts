/**
 * Same-origin Web Worker for Sehat Scan optical ROI extraction and rPPG/PPG DSP.
 * Keeps 30 fps frame processing and Welch FFT / filtfilt completely off the React UI thread.
 */
import {
  SehatScanSession,
  createRoiTrackerState,
  extractFaceRoiSample,
  extractFingerRoiSample,
  type DemographicsInput,
  type FaceBox,
  type LiveScanSnapshot,
  type RoiTrackerState,
  type ScanMode,
  type SehatScanResult,
} from '@/lib/rppg';

export type WorkerInMessage =
  | { type: 'init'; mode: ScanMode; targetSec: number; demographics: DemographicsInput }
  | { type: 'demographics'; demographics: DemographicsInput }
  | { type: 'frame'; buffer: ArrayBuffer; width: number; height: number; tMs: number; detectedBox?: FaceBox | null }
  | { type: 'finalize' };

export type WorkerOutMessage =
  | { type: 'snapshot'; snapshot: LiveScanSnapshot }
  | { type: 'final'; result: SehatScanResult };

let session: SehatScanSession | null = null;
let roiState: RoiTrackerState = createRoiTrackerState();
let lastFingerRed: number | null = null;

self.onmessage = (ev: MessageEvent<WorkerInMessage>) => {
  const msg = ev.data;
  if (!msg) return;

  if (msg.type === 'init') {
    session = new SehatScanSession(msg.mode, msg.targetSec, msg.demographics);
    roiState = createRoiTrackerState();
    lastFingerRed = null;
    return;
  }

  if (msg.type === 'demographics') {
    session?.setDemographics(msg.demographics);
    return;
  }

  if (msg.type === 'frame') {
    if (!session) return;
    const rgba = new Uint8ClampedArray(msg.buffer);
    const sample = session.mode === 'finger'
      ? extractFingerRoiSample(rgba, msg.width, msg.height, msg.tMs, lastFingerRed)
      : extractFaceRoiSample(rgba, msg.width, msg.height, msg.tMs, roiState, msg.detectedBox);

    if (session.mode === 'finger') lastFingerRed = sample.r;

    const snapshot = session.pushSample(sample);
    if (snapshot) {
      const out: WorkerOutMessage = { type: 'snapshot', snapshot };
      self.postMessage(out);
      if (snapshot.ready) {
        const result = session.finalize();
        const done: WorkerOutMessage = { type: 'final', result };
        self.postMessage(done);
      }
    }
    return;
  }

  if (msg.type === 'finalize' && session) {
    const result = session.finalize();
    const done: WorkerOutMessage = { type: 'final', result };
    self.postMessage(done);
  }
};

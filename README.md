<div align="center">

# SehatYaar · Sehat Scan

### *Every Online Video Consultation Deserves a Vital Signs Check First.*

**A 100% on-device, zero-cost (\$0/month), 30-second contactless vital signs scanner built from peer-reviewed rPPG & contact PPG research.**

![100% On-Device](https://img.shields.io/badge/Privacy-100%25%20On--Device-10b981?style=for-the-badge)
![Cost](https://img.shields.io/badge/Cost-%240%2Fmonth-ff6b1a?style=for-the-badge)
![Dependencies](https://img.shields.io/badge/External%20ML%2FWASM-Zero-3b82f6?style=for-the-badge)
![Scan Time](https://img.shields.io/badge/Scan%20Time-30%20Seconds-0d9f8f?style=for-the-badge)
![Language](https://img.shields.io/badge/UI-English%20%2B%20Roman%20Urdu-8b5cf6?style=for-the-badge)
![Tests](https://img.shields.io/badge/DSP%20%2B%20ML%20Tests-16%2F16%20Passing-10b981?style=for-the-badge)
![Dataset](https://img.shields.io/badge/BP%20Pre--Training-VitalDB%20CC--BY--4.0-10b981?style=for-the-badge)

**Live Demo (Try on Your Phone):** [https://sehat-scan-two.vercel.app](https://sehat-scan-two.vercel.app)

</div>

---

## Why Sehat Scan Exists — The SehatYaar Telehealth Problem

In traditional in-person clinics, **a patient never sits in front of a doctor blind**. Before the consultation even begins, a nurse checks the patient's pulse, blood pressure, and breathing rate so the doctor walks in with immediate clinical context.

In **online video consultations**, that first step disappears. Patients dial in from home without a BP cuff or pulse oximeter, and doctors are forced to diagnose from voice and symptoms alone.

**Sehat Scan restores that missing triage step directly inside SehatYaar.**  
Before a patient joins their online video consultation with a doctor, they complete a **mandatory 30-second camera scan** right in their mobile browser:

1. **Patient opens the consultation link** on any smartphone (Android or iOS — no app install required).
2. **Completes a 30-second Selfie Face Scan** (or **Rear Camera + LED Flash Fingertip PPG** in dim rooms).
3. **Doctor immediately receives structured pre-consultation vitals** — **Heart Rate**, **BP Upper (Systolic) & Lower (Diastolic)** screening estimate, **MAP**, **Cardiac Workload**, **Breathing Rate**, **HRV**, and **Mental Stress** — turning a blind video call into an informed, safer clinical consultation.

> **\$0 per scan. Zero third-party SDK fees. Zero video ever leaves the patient's phone.**

---

## Real Mobile Test Screenshots

Captured from a real smartphone browser session running Sehat Scan live on-device *(subject face in the live capture screenshot has been anonymized for privacy)*:

<table>
  <tr>
    <th width="50%" align="center">1. Live 30-Second On-Device Capture</th>
    <th width="50%" align="center">2. Doctor-Ready Pre-Consultation Summary</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/scan-live.jpg" alt="Sehat Scan live 30-second facial rPPG capture with BVP waveform" width="320" />
      <br/><sub>Real-time face oval tracking, quality HUD, and live green Blood Volume Pulse (BVP) waveform at <code>FPS: 22.8 · SNR: -0.1 dB</code>.</sub>
    </td>
    <td align="center">
      <img src="docs/assets/scan-results.jpg" alt="Sehat Scan final results showing Heart Rate, Breathing Rate, BP Upper/Lower, MAP, and Cardiac Workload" width="320" />
      <br/><sub>Final pre-consultation card: <b>Heart Rate 67 bpm</b>, <b>Breathing Rate 10 /min</b>, <b>BP 112/71 mmHg</b> (Upper/Lower), <b>MAP 85 mmHg</b>, <b>Cardiac Workload 125 mmHg/s</b> (78% confidence).</sub>
    </td>
  </tr>
</table>

---

## How the 30-Second Pipeline Works

```mermaid
flowchart LR
    A["Patient Opens<br/>Pre-Consult Link"] --> B["Camera Stream<br/>(30 fps · AE/AWB Lock)"]
    B --> C["Web Worker<br/>(Off Main Thread)"]
    C --> D["3-Patch Face ROI<br/>Forehead · L/R Cheek"]
    C --> E["Fallback: Rear Cam<br/>+ LED Flash Finger"]
    D --> F["Multi-ROI SNR-Weighted<br/>POS + CHROM Fusion"]
    E --> F
    F --> G["Zero-Phase Bandpass<br/>0.78–3.50 Hz (47–210 bpm)"]
    G --> H{"5-Gate Quality<br/>Safety Check"}
    H -- "Noisy / Dark" --> I["Pause Timer or Suggest<br/>Fingertip + Flash"]
    H -- "Clean Signal" --> J["Parabolic IBI · HRV<br/>Smart Fusion RR<br/>Windkessel MAP/PP BP"]
    J --> K["Doctor Enters Video<br/>Call With Patient Vitals"]
```

---

## The Science Behind rPPG (In Plain Words)

**rPPG** stands for **remote Photoplethysmography** — measuring blood flow using light, from a distance.

1. **Every heartbeat pushes a tiny surge of blood into facial capillaries.**
2. **Hemoglobin absorbs green light** much more strongly than red or blue light, causing your skin to look *microscopically darker* (< 1% change) with every pulse.
3. **Human eyes can't see it — a 30 fps camera can.**
4. **Lighting & motion noise cancel out mathematically:** indoor flicker and head sway affect Red, Green, and Blue together, while blood volume shifts primarily affect Green. Comparing RGB ratios isolates the pure **Blood Volume Pulse (BVP)** wave.
5. **Each vital is decoded from that pulse wave:**
   - **Heart Rate (bpm):** Dominant cardiac frequency cross-checked against individual beat spacing (with second-harmonic suppression so dicrotic notches never double-count HR).
   - **HRV (SDNN / RMSSD) & Mental Stress (0–100):** Sub-frame parabolic peak interpolation (`~2 ms` precision at 30 fps) captures millisecond rhythm variation mapped to the **Baevsky Autonomic Stress Index**.
   - **Breathing Rate (/min):** Chest pressure changes modulate pulse peak height (RIAV), beat timing (RSA/RIFV), and pulse envelope. **Smart Fusion** only reports a value when independent clues agree cleanly.
   - **Blood Pressure (Upper & Lower), MAP & Cardiac Workload:** Ensemble-averaged pulse morphology (systolic crest time, upstroke slope, diastolic decay, pulse width) feeds a **Windkessel MAP + Pulse Pressure** model anchored to either a 90-day hospital cuff baseline or bounded demographic screening norms.

---

## Peer-Reviewed Algorithms Implemented In-House

Every line of DSP is pure, zero-dependency TypeScript (`Float64Array`) inside [`src/lib/rppg/`](src/lib/rppg/):

| Component | Paper / Method | File |
| --- | --- | --- |
| Skin-orthogonal pulse extraction | **POS** — Wang et al., *IEEE TBME* (2017) | [`src/lib/rppg/dsp.ts`](src/lib/rppg/dsp.ts) |
| Chrominance motion cross-check | **CHROM** — De Haan & Jeanne, *IEEE TBME* (2013) | [`src/lib/rppg/dsp.ts`](src/lib/rppg/dsp.ts) |
| Multi-patch SNR fusion | **DistancePPG** — Kumar et al., *Biomed. Opt. Express* (2015) | [`src/lib/rppg/roi.ts`](src/lib/rppg/roi.ts), [`src/lib/rppg/vitals.ts`](src/lib/rppg/vitals.ts) |
| Adaptive skin segmentation | **YCbCr HDI** (Fitzpatrick I–VI + neutral-wall rejection) | [`src/lib/rppg/roi.ts`](src/lib/rppg/roi.ts) |
| Zero-phase bandpass & Welch PSD | Forward-backward Butterworth `filtfilt` + Radix-2 FFT | [`src/lib/rppg/math.ts`](src/lib/rppg/math.ts) |
| Sub-frame beat timing & artifact filter | Parabolic peak interpolation + 5-beat median rejection | [`src/lib/rppg/dsp.ts`](src/lib/rppg/dsp.ts) |
| Respiratory rate fusion | **Smart Fusion** (RIAV + RIFV + RMS envelope + RIIV) — Karlen et al., *IEEE TBME* (2013) | [`src/lib/rppg/vitals.ts`](src/lib/rppg/vitals.ts) |
| Optical BP & vascular workload | **Windkessel MAP + Pulse Pressure** (calibrated trend + bounded screening) | [`src/lib/rppg/vitals.ts`](src/lib/rppg/vitals.ts) |
| 5-gate optical safety monitor | FPS, Illumination, Skin/Contact, Motion, Spectral SNR | [`src/lib/rppg/quality.ts`](src/lib/rppg/quality.ts) |

---

## Clinical Honesty: What a Camera Can vs. Cannot Measure

A safe medical platform **never fabricates vitals**. Sehat Scan clearly separates camera-derived screening signals from hardware-required clinical measurements:

| Vital Sign | Mode | Clinical Status |
| --- | --- | --- |
| **Heart Rate (bpm)** | Facial rPPG / Finger PPG | Strong screening accuracy when stationary |
| **HRV (SDNN) & Mental Stress** | Facial rPPG / Finger PPG | Ultra-short-term (30s) autonomic trend |
| **Breathing Rate (/min)** | Smart Fusion (RIAV/RSA/Env) | Reported only when modulators agree cleanly |
| **Blood Pressure (Upper / Lower mmHg)** | **VitalDB-GBDT v1** (`CC-BY-4.0`) | **Trained ML screening estimate** (`64 KB` pure-TS trees, zero WASM); calibrated trend with 90-day cuff baseline. Always confirm abnormal BP with a medical cuff |
| **MAP & Cardiac Workload** | Derived from HR × SBP | Pre-consultation cardiovascular context |
| **Body Temperature (°F / °C)** | Not supported | **Requires infrared/digital thermometer** |
| **Oxygen Saturation (SpO₂ %)** | Not supported | **Requires dual-wavelength pulse oximeter** |

---

## Tier 1 Commercial-Safe ML Benchmark (VitalDB `CC-BY-4.0`)

Sehat Scan replaces hand-tuned BP offsets with a **64.1 KB pure-TypeScript Histogram-GBDT ensemble** (`vitaldb-gbdt-v1`, 45 regularized trees, `max_depth=4`, native `NaN` demographic routing) trained on **150 adult patients** (`105` train / `22` val / `23` strictly unseen held-out test · `5,945` clean 30s PPG/ART windows · `5,795` calibration pairs) from **[VitalDB](https://vitaldb.net/) (`CC-BY-4.0`, commercial use permitted with attribution)**:

### Cold-Start Screening Mode (Unseen Patients, No Prior Cuff)

| Model | Target | MAE (mmHg) | SD (mmHg) | ≤ ±10 mmHg | ≤ ±15 mmHg |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Previous Windkessel Heuristic | SBP (Upper) | 21.36 | 22.86 | 26.2% | 36.5% |
| **Tier 1 GBDT (`vitaldb-gbdt-v1`)** | **SBP (Upper)** | **17.39** *(−3.97)* | 21.27 | **34.0%** | **50.7%** |
| Previous Windkessel Heuristic | DBP (Lower) | 20.49 | 12.61 | 19.7% | 34.7% |
| **Tier 1 GBDT (`vitaldb-gbdt-v1`)** | **DBP (Lower)** | **10.27** *(−10.22)* | 11.91 | **53.3%** | **75.9%** |

### 1-Cuff Calibrated Trend Mode (Unseen Patients, 1 Prior Reading)

| Model | Target | MAE (mmHg) | SD (mmHg) | ≤ ±10 mmHg | ≤ ±15 mmHg |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Naive Baseline Hold | SBP (Upper) | 29.95 | 34.11 | 23.6% | 36.9% |
| Previous Windkessel Calibrated | SBP (Upper) | 27.42 | 32.35 | 26.1% | 39.0% |
| **Tier 1 Delta GBDT (`vitaldb-gbdt-v1`)** | **SBP (Upper)** | **19.43** *(−7.99)* | 23.06 | **32.1%** | **44.6%** |
| Naive Baseline Hold | DBP (Lower) | 15.08 | 18.10 | 47.9% | 61.2% |
| Previous Windkessel Calibrated | DBP (Lower) | 13.28 | 16.53 | 51.2% | 66.4% |
| **Tier 1 Delta GBDT (`vitaldb-gbdt-v1`)** | **DBP (Lower)** | **9.45** *(−3.83)* | 11.69 | **60.5%** | **80.4%** |

> **Python-vs-TypeScript numerical parity:** Max error **`0.000057 mmHg`** across 100 real held-out VitalDB test samples (including `NaN`-masked demographics). Full report: [`ml/reports/benchmark_report.md`](ml/reports/benchmark_report.md).
>
> *Why are intraoperative VitalDB MAEs larger than resting-home claims?* VitalDB records surgical patients undergoing anesthesia, where blood pressure fluctuates rapidly (±30 mmHg swings). Because **SehatYaar.pk** serves resting patients at home, the included zero-PII calibration flywheel lets you fine-tune on real Pakistani paired-cuff scans to close the domain gap:
> ```bash
> python ml/fetch_vitaldb.py
> python ml/train_bp_models.py --clinic-csv sehatyaar_paired_scans.csv
> python ml/export_ts_model.py
> ```

**VitalDB Attribution (`CC-BY-4.0`):** Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. *VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients.* Sci Data. 2022;9(1):279.

---

## Privacy & Security by Design

- **Zero video uploaded:** Frames are drawn into a tiny off-screen canvas (max `180px`), reduced to **3 RGB numbers per skin patch** inside a same-origin Web Worker, and discarded immediately.
- **Immediate cleanup:** The camera stream stops and the Web Worker terminates the instant the 30-second scan finishes.
- **Strict browser permissions:** `Permissions-Policy: camera=(self), microphone=(self), geolocation=()` configured in [`next.config.ts`](next.config.ts).
- **Zero supply-chain bloat:** Zero third-party ML SDKs, zero CDN fetches, zero WASM downloads, zero `eval` / dynamic code.
- **Bilingual UX:** Instant **English / Roman Urdu** toggle built for Pakistani patients and telemedicine accessibility.

---

## Repository Structure

```text
sehat-scan/
├── src/
│   ├── app/
│   │   ├── page.tsx                  # Standalone 30s mobile scan & 8-card doctor summary
│   │   ├── layout.tsx                # Root metadata & dark clinical shell
│   │   └── globals.css               # Self-contained SehatYaar dark theme styles
│   ├── components/
│   │   ├── SehatScanPanel.tsx        # Camera capture, AE/AWB/AF lock, BVP HUD, review UI
│   │   └── rppg.worker.ts            # Off-main-thread Web Worker for 30 fps DSP
│   └── lib/rppg/
│       ├── types.ts                  # Typed scan samples, results, quality reports
│       ├── math.ts                   # Resampling, detrending, filtfilt, FFT, Welch PSD
│       ├── dsp.ts                    # POS, CHROM, Green, Finger PPG, parabolic IBI
│       ├── roi.ts                    # 3-patch face tracker, YCbCr HDI, finger contact
│       ├── quality.ts                # 5-gate optical Signal Quality Monitor
│       ├── pwa.ts                    # Shared 20-feature PWA / VPG / APG morphology extractor
│       ├── bp-model.ts               # Auto-generated 64 KB VitalDB-GBDT v1 pure-TS evaluator
│       ├── vitals.ts                 # Multi-ROI fusion, Smart Fusion RR, GBDT/Windkessel BP
│       ├── session.ts                # 30s valid-time state machine (pauses on motion)
│       └── index.ts                  # Public barrel export
├── ml/
│   ├── features.py                   # Bit-identical Python mirror of PWA/VPG/APG extractor
│   ├── fetch_vitaldb.py              # VitalDB (CC-BY-4.0) 30 Hz PPG/ART ingestion pipeline
│   ├── train_bp_models.py            # Subject-disjoint GBDT training + Windkessel benchmark
│   ├── export_ts_model.py            # Pure-TS tree compiler + parity fixture exporter
│   └── reports/benchmark_report.md   # Reproducible held-out MAE / SD / BHS report
├── integrations/
│   ├── sehatyaar-calibration-flywheel.ts  # Zero-PII paired-cuff CSV collector for sehatyaar.pk
│   ├── hms-telehealth-api.ts         # Express + SQLite telehealth token & cold-start API
│   └── ai-triage-widget.js           # Drop-in JS widget for SehatYaar AI triage
├── test/
│   ├── rppg-dsp.test.ts              # HR 48–155 bpm, HRV, harmonic immunity, pause tests
│   ├── rppg-quality-roi.test.ts      # 5-gate rejection, Fitzpatrick V, multi-ROI, BP tests
│   ├── rppg-bp-parity.test.ts        # 100-sample Python-vs-TS GBDT parity + flywheel tests
│   └── fixtures/bp-parity.json       # Held-out VitalDB parity fixture
└── docs/assets/
    ├── scan-live.jpg                 # Anonymized live mobile scan screenshot
    └── scan-results.jpg              # Final 8-metric doctor-ready vitals screenshot
```

---

## Quick Start

> **Note:** Browsers require **HTTPS** (or `localhost`) for `getUserMedia()` camera access.

```bash
# 1. Install dependencies
npm install

# 2. Run the automated DSP & quality-gate test suite (Node 22/24 native TS)
npm test

# 3. Start development server on http://localhost:3100
npm run dev

# 4. Build & serve production bundle
npm run build
npm start
```

### Testing on a Mobile Phone
Because mobile browsers block camera access over plain HTTP LAN IPs, expose port `3100` over HTTPS using Cloudflare Tunnel (`cloudflared tunnel --url http://127.0.0.1:3100`), Serveo, or deploy directly to Vercel/Render/Railway.

---

## Automated Verification Suite

Run `npm test` to execute all **14 mathematical, ML parity & optical safety tests** directly in Node (no browser required):

- Zero-phase `filtfilt` peak alignment & irregular-FPS linear resampling
- Heart rate accuracy across **48 bpm** (bradycardia), **72 bpm** (normal), **115 bpm** (febrile), and **155 bpm** (tachycardia) under 15% lighting drift + FPS jitter
- **Second-harmonic immunity:** strong dicrotic notch at `2×f₀` never double-counts `72 bpm` as `144 bpm`
- Ultra-short-term **HRV (SDNN/RMSSD)** & **Baevsky Stress Index**
- **5-gate failure rejection:** low FPS, dark room (recommends fingertip fallback), glare clipping, head shake, pure white noise
- **Fitzpatrick V** darker skin tone pulse recovery & **warm-white wall** rejection
- **Multi-ROI noise rejection:** recovers accurate HR even when the forehead patch is heavily corrupted by shadow/noise
- **Rear-camera + LED flash** fingertip contact PPG (saturated red + uncovered lens rejection)
- **Windkessel MAP+PP BP** screening bounds (uncalibrated) & directional delta tracking (baseline-calibrated)
- **Smart session pause:** valid-time progress freezes during excessive motion

---

## Integrating Into SehatYaar Telehealth

This repo also includes two production reference adapters inside [`integrations/`](integrations/):

- **[`integrations/hms-telehealth-api.ts`](integrations/hms-telehealth-api.ts):** Tokenized public scan endpoint (`GET/POST /api/public/sehat-scan/:token`) with rate limiting, audit logging, 90-day hospital cuff baseline lookup, and server-side cold-start safety guards.
- **[`integrations/ai-triage-widget.js`](integrations/ai-triage-widget.js):** Lightweight embeddable widget for injecting patient optical vitals directly into SehatYaar's AI symptom triage flow prior to doctor handoff.

---

## Disclaimer

Sehat Scan is an open-source wellness screening and pre-consultation triage tool — **not a certified medical device** and **not a replacement for clinical diagnostics**. Always confirm abnormal blood pressure, oxygen saturation, temperature, or cardiac symptoms with calibrated medical hardware and a qualified physician.

## License

Released under the [MIT License](LICENSE). Built with care for **SehatYaar**.

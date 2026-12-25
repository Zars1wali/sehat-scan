"""
Bit-identical Python mirror of Sehat Scan's TypeScript rPPG DSP & 20-feature PWA/VPG/APG extractor
(`src/lib/rppg/math.ts`, `dsp.ts`, `pwa.ts`). Guarantees zero train/serve skew.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import butter, filtfilt, welch

TARGET_FS = 30.0

COLD_BP_FEATURE_NAMES: List[str] = [
    "pulse_bpm",
    "hrv_sdnn_ms",
    "age_years",
    "bmi",
    "gender_female",
    "crest_time_ratio",
    "diastolic_time_ratio",
    "width_25_ratio",
    "width_50_ratio",
    "width_75_ratio",
    "systolic_area_ratio",
    "diastolic_decay_ratio",
    "upstroke_slope",
    "downstroke_slope",
    "inflection_point_area",
    "max_vpg",
    "min_vpg",
    "apg_b_a",
    "apg_c_a",
    "apg_d_a",
]

CALIBRATED_DELTA_FEATURE_NAMES: List[str] = [
    "base_sbp",
    "base_dbp",
    "delta_hr",
    *COLD_BP_FEATURE_NAMES[5:],
]

PWA_ONLY_NAMES: List[str] = COLD_BP_FEATURE_NAMES[5:]


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def bandpass_cardiac(sig: np.ndarray, fs: float = TARGET_FS) -> np.ndarray:
    """Zero-phase 4th-order Butterworth bandpass (0.78 - 3.50 Hz), matching `vitals.ts`."""
    b, a = butter(2, [0.78 / (fs / 2.0), 3.50 / (fs / 2.0)], btype="bandpass")
    return filtfilt(b, a, sig)


def spectral_snr_db(sig: np.ndarray, fs: float = TARGET_FS) -> Tuple[float, float]:
    """Returns `(psd_bpm, snr_db)` across `[0.78, 3.50]` Hz using Welch PSD."""
    if len(sig) < 90:
        return 0.0, -20.0
    nperseg = min(len(sig), 300)
    freqs, power = welch(sig, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, nfft=2048)
    mask = (freqs >= 0.78) & (freqs <= 3.50)
    if not np.any(mask):
        return 0.0, -20.0
    band_f = freqs[mask]
    band_p = power[mask]
    peak_i = int(np.argmax(band_p))
    f0 = float(band_f[peak_i])
    if f0 >= 1.90:
        half_mask = np.abs(band_f - f0 / 2.0) <= 0.08
        if np.any(half_mask) and float(np.max(band_p[half_mask])) >= float(band_p[peak_i]) * 0.42:
            sub_indices = np.where(half_mask)[0]
            best_sub = int(sub_indices[np.argmax(band_p[sub_indices])])
            f0 = float(band_f[best_sub])

    in_fund = np.abs(band_f - f0) <= 0.18
    in_harm = np.abs(band_f - 2.0 * f0) <= 0.15
    sig_mask = in_fund | in_harm
    sig_p = float(np.sum(band_p[sig_mask]))
    noise_p = float(np.sum(band_p[~sig_mask]))
    if sig_p <= 1e-18:
        return f0 * 60.0, -20.0
    if noise_p <= 1e-18:
        return f0 * 60.0, 25.0
    snr = float(np.clip(10.0 * math.log10(sig_p / noise_p), -20.0, 25.0))
    return f0 * 60.0, snr


def detect_ibi_peaks(bvp: np.ndarray, fs: float = TARGET_FS) -> Tuple[List[int], List[float], float]:
    """Adaptive parabolic peak detector + 5-beat median artifact rejection matching `dsp.ts`."""
    n = len(bvp)
    if n < int(round(fs * 3)):
        return [], [], 1.0
    global_std = float(np.std(bvp, ddof=1)) if n > 1 else 0.0
    if global_std < 1e-9:
        return [], [], 1.0

    min_dist = max(4, int(round(fs * 0.285)))
    local_win = max(12, int(round(fs * 1.5)))
    peak_indices: List[int] = []
    peak_times: List[float] = []

    for i in range(2, n - 2):
        v = float(bvp[i])
        if v <= float(bvp[i - 1]) or v < float(bvp[i + 1]):
            continue
        lo = max(0, i - local_win)
        hi = min(n, i + local_win)
        seg = bvp[lo:hi]
        l_mean = float(np.mean(seg))
        l_std = float(np.std(seg))
        if v < l_mean + max(0.22 * l_std, 0.15 * global_std):
            continue

        y_l, y_c, y_r = float(bvp[i - 1]), v, float(bvp[i + 1])
        denom = y_l - 2.0 * y_c + y_r
        frac = _clamp((0.5 * (y_l - y_r)) / denom, -0.5, 0.5) if abs(denom) > 1e-12 else 0.0
        t_sec = (i + frac) / fs

        if peak_indices and i - peak_indices[-1] < min_dist:
            if v > float(bvp[peak_indices[-1]]):
                peak_indices[-1] = i
                peak_times[-1] = t_sec
            continue
        peak_indices.append(i)
        peak_times.append(t_sec)

    if len(peak_times) < 3:
        return peak_indices, [], 1.0

    raw_ibi = [(peak_times[i] - peak_times[i - 1]) * 1000.0 for i in range(1, len(peak_times))]
    clean_ibi: List[float] = []
    rejected = 0
    for i, ibi in enumerate(raw_ibi):
        if ibi < 285.0 or ibi > 1650.0:
            rejected += 1
            continue
        nb = [raw_ibi[k] for k in range(max(0, i - 2), min(len(raw_ibi), i + 3)) if 285.0 <= raw_ibi[k] <= 1650.0]
        local_med = float(np.median(nb)) if nb else ibi
        if abs(ibi - local_med) > 0.22 * local_med:
            rejected += 1
            continue
        clean_ibi.append(ibi)

    artifact_ratio = rejected / len(raw_ibi) if raw_ibi else 1.0
    return peak_indices, clean_ibi, artifact_ratio


def _width_at_level(accum: np.ndarray, peak_idx: int, level: float) -> float:
    n = len(accum)
    left = 0
    for t in range(peak_idx, -1, -1):
        if accum[t] <= level:
            left = t
            break
    right = n - 1
    for t in range(peak_idx, n):
        if accum[t] <= level:
            right = t
            break
    return (right - left) / (n - 1)


def extract_pwa_features(bvp: np.ndarray, peak_indices: List[int], fs: float = TARGET_FS) -> Optional[Dict[str, float]]:
    """Exact mirror of `extractPwaFeatures` in `src/lib/rppg/pwa.ts`."""
    if len(peak_indices) < 8:
        return None
    lo_d, hi_d = int(round(fs * 0.35)), int(round(fs * 1.45))
    beat_lens = [peak_indices[i] - peak_indices[i - 1] for i in range(1, len(peak_indices))
                 if lo_d <= (peak_indices[i] - peak_indices[i - 1]) <= hi_d]
    if len(beat_lens) < 6:
        return None

    med_len = int(round(float(np.median(beat_lens))))
    template_len = 64
    accum = np.zeros(template_len, dtype=np.float64)
    valid_beats = 0
    n = len(bvp)

    for i in range(1, len(peak_indices) - 1):
        curr_p = peak_indices[i]
        next_p = peak_indices[i + 1]
        beat_len = next_p - curr_p
        if abs(beat_len - med_len) > med_len * 0.25:
            continue
        foot_start = max(0, curr_p - int(round(med_len * 0.45)))
        if foot_start >= curr_p:
            continue
        foot = foot_start + int(np.argmin(bvp[foot_start:curr_p]))
        end = min(n - 1, foot + beat_len)
        if end - foot < 8:
            continue
        seg = bvp[foot : end + 1]
        lo = float(np.min(seg))
        hi = float(np.max(seg))
        amp = hi - lo
        if amp < 1e-8:
            continue
        grid = np.linspace(0.0, float(end - foot), template_len)
        interp = (np.interp(grid, np.arange(end - foot + 1, dtype=np.float64), seg) - lo) / amp
        accum += interp
        valid_beats += 1

    if valid_beats < 6:
        return None
    accum /= valid_beats
    t_lo, t_hi = float(np.min(accum)), float(np.max(accum))
    accum = (accum - t_lo) / (t_hi - t_lo if (t_hi - t_lo) > 0 else 1.0)

    peak_idx = int(np.argmax(accum))
    crest_time = _clamp(peak_idx / (template_len - 1), 0.08, 0.65)
    diastolic_time = 1.0 - crest_time
    upstroke_slope = float(accum[peak_idx] / crest_time)
    downstroke_slope = float((accum[peak_idx] - accum[-1]) / max(0.1, diastolic_time))

    w25 = _width_at_level(accum, peak_idx, 0.25)
    w50 = _width_at_level(accum, peak_idx, 0.50)
    w75 = _width_at_level(accum, peak_idx, 0.75)

    total_area = float(np.sum(accum))
    sys_area = float(np.sum(accum[: peak_idx + 1]))
    tail_area = float(np.sum(accum[template_len // 2 :]))
    denom_area = total_area if total_area > 1e-6 else 1.0
    sys_area_ratio = sys_area / denom_area
    dia_decay_ratio = tail_area / denom_area
    ipa = _clamp((denom_area - sys_area) / max(1e-6, sys_area), 0.0, 12.0)

    # 5-point Savitzky-Golay 1st (VPG) & 2nd (APG) derivatives with clamped boundary indices
    idx = np.arange(template_len)
    at = lambda offset: accum[np.clip(idx + offset, 0, template_len - 1)]
    ym2, ym1, y0, yp1, yp2 = at(-2), at(-1), at(0), at(1), at(2)
    vpg = (-2.0 * ym2 - ym1 + yp1 + 2.0 * yp2) / 10.0
    apg = (2.0 * ym2 - ym1 - 2.0 * y0 - ym1 + 2.0 * yp2) / 7.0

    a_end = min(template_len - 2, max(2, peak_idx))
    a_idx = 1 + int(np.argmax(apg[1 : a_end + 1]))
    a_val = float(apg[a_idx])
    apg_ba = apg_ca = apg_da = 0.0
    if a_val > 1e-6:
        b_start = min(template_len - 2, a_idx + 1)
        b_end = min(template_len - 2, peak_idx + 6)
        b_idx = b_start if b_end < b_start else b_start + int(np.argmin(apg[b_start : b_end + 1]))

        c_start = min(template_len - 2, b_idx + 1)
        c_end = min(template_len - 2, b_idx + 14)
        c_idx = c_start if c_end < c_start else c_start + int(np.argmax(apg[c_start : c_end + 1]))

        d_start = min(template_len - 2, c_idx + 1)
        d_end = min(template_len - 2, c_idx + 14)
        d_idx = d_start if d_end < d_start else d_start + int(np.argmin(apg[d_start : d_end + 1]))

        apg_ba = _clamp(float(apg[b_idx]) / a_val, -3.0, 1.0)
        apg_ca = _clamp(float(apg[c_idx]) / a_val, -2.0, 2.0)
        apg_da = _clamp(float(apg[d_idx]) / a_val, -3.0, 1.0)

    return {
        "crest_time_ratio": round(crest_time, 4),
        "diastolic_time_ratio": round(diastolic_time, 4),
        "width_25_ratio": round(w25, 4),
        "width_50_ratio": round(w50, 4),
        "width_75_ratio": round(w75, 4),
        "systolic_area_ratio": round(sys_area_ratio, 4),
        "diastolic_decay_ratio": round(dia_decay_ratio, 4),
        "upstroke_slope": round(upstroke_slope, 2),
        "downstroke_slope": round(downstroke_slope, 2),
        "inflection_point_area": round(ipa, 4),
        "max_vpg": round(float(np.max(vpg)), 4),
        "min_vpg": round(float(np.min(vpg)), 4),
        "apg_b_a": round(apg_ba, 4),
        "apg_c_a": round(apg_ca, 4),
        "apg_d_a": round(apg_da, 4),
        "beat_count": float(valid_beats),
    }


def windkessel_predict_cold(row: Dict[str, float]) -> Tuple[float, float]:
    """Current hand-tuned Windkessel MAP+PP heuristic for apples-to-apples baseline benchmarking."""
    pulse = float(row["pulse_bpm"])
    age = float(row["age_years"]) if not np.isnan(row["age_years"]) else 35.0
    gender_female = float(row["gender_female"]) if not np.isnan(row["gender_female"]) else 0.0
    bmi = float(row["bmi"]) if not np.isnan(row["bmi"]) else 24.0

    stiffness = (0.28 - float(row["crest_time_ratio"])) * 32.0 + (float(row["upstroke_slope"]) - 3.6) * 2.5
    age_delta = max(-6.0, (age - 35.0) * 0.35)
    bmi_delta = max(-5.0, (bmi - 23.0) * 0.9)
    hr_delta = (pulse - 72.0) * 0.28
    base_map = 90.0 + (-2.5 if gender_female >= 0.5 else 0.0) + age_delta * 0.65 + bmi_delta * 0.75 + hr_delta * 0.45
    base_pp = 42.0 + max(-4.0, (age - 35.0) * 0.22) + stiffness * 0.55 + hr_delta * 0.10
    sbp = _clamp(base_map + (2.0 / 3.0) * base_pp, 95.0, 165.0)
    dbp = _clamp(base_map - (1.0 / 3.0) * base_pp, 60.0, min(105.0, sbp - 20.0))
    return sbp, dbp


def windkessel_predict_calibrated(row: Dict[str, float]) -> Tuple[float, float]:
    """Current hand-tuned Windkessel calibrated-trend heuristic."""
    base_sbp = float(row["base_sbp"])
    base_dbp = float(row["base_dbp"])
    hr_delta = float(row["delta_hr"])
    stiffness = (0.28 - float(row["crest_time_ratio"])) * 32.0 + (float(row["upstroke_slope"]) - 3.6) * 2.5
    resistance = (float(row["diastolic_decay_ratio"]) - 0.42) * 18.0 + (float(row["width_50_ratio"]) - 0.34) * 12.0
    base_pp = max(25.0, base_sbp - base_dbp)
    base_map = base_dbp + base_pp / 3.0
    delta_map = _clamp(0.24 * hr_delta + resistance * 0.45 + stiffness * 0.35, -16.0, 22.0)
    delta_pp = _clamp(stiffness * 0.65 + 0.12 * hr_delta, -10.0, 18.0)
    sbp = _clamp(base_map + delta_map + (2.0 / 3.0) * (base_pp + delta_pp), 75.0, 220.0)
    dbp = _clamp(base_map + delta_map - (1.0 / 3.0) * (base_pp + delta_pp), 45.0, sbp - 18.0)
    return sbp, dbp

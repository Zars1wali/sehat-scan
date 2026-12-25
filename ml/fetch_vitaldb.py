"""
Fetches commercially permissible VitalDB (CC-BY-4.0) cases with optical PPG (`SNUADC/PLETH`)
and invasive Arterial BP (`SNUADC/ART`) waveforms at 30 Hz (matching mobile camera FPS),
extracts Sehat Scan's exact 20-feature PWA/VPG/APG windows and within-subject calibration pairs.

Attribution: Lee HC, Park Y, Yoon SB, Yang SM, Park D, Jung CW. VitalDB, a high-fidelity
multi-parameter vital signs database in surgical patients. Sci Data. 2022;9(1):279. (CC-BY-4.0)
"""
from __future__ import annotations

import concurrent.futures
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import vitaldb
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (  # noqa: E402
    COLD_BP_FEATURE_NAMES,
    PWA_ONLY_NAMES,
    TARGET_FS,
    bandpass_cardiac,
    detect_ibi_peaks,
    extract_pwa_features,
    spectral_snr_db,
)

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

WIN_SEC = 30
WIN_SAMPLES = int(TARGET_FS * WIN_SEC)  # 900 samples
MAX_WINDOWS_PER_CASE = 40
MAX_CANDIDATE_CASES = int(os.environ.get("VITALDB_MAX_CASES", "260"))
TARGET_VALID_CASES = int(os.environ.get("VITALDB_TARGET_CASES", "150"))
TARGET_WINDOWS = int(os.environ.get("VITALDB_TARGET_WINDOWS", "4000"))
WORKERS = int(os.environ.get("VITALDB_WORKERS", "6"))


def extract_art_bp(art: np.ndarray, fs: float = TARGET_FS) -> Optional[Tuple[float, float]]:
    """Extracts robust median systolic (peaks) and diastolic (troughs) mmHg from 30s ART waveform."""
    if np.any(~np.isfinite(art)) or float(np.std(art)) < 8.0:
        return None
    min_dist = max(8, int(fs * 0.35))
    peaks, _ = find_peaks(art, distance=min_dist, prominence=14.0)
    troughs, _ = find_peaks(-art, distance=min_dist, prominence=14.0)
    if len(peaks) < 12 or len(troughs) < 12:
        return None
    sbp = float(np.median(art[peaks]))
    dbp = float(np.median(art[troughs]))
    if sbp < 75.0 or sbp > 220.0 or dbp < 40.0 or dbp > 135.0:
        return None
    pp = sbp - dbp
    if pp < 18.0 or pp > 115.0:
        return None
    # Reject damped/noisy arterial lines with extreme beat-to-beat variance
    if float(np.std(art[peaks])) > 14.0 or float(np.std(art[troughs])) > 10.0:
        return None
    return round(sbp, 2), round(dbp, 2)


def process_case(args: Tuple[int, float, float, float]) -> List[Dict[str, float]]:
    caseid, age, bmi, gender_female = args
    try:
        vals = vitaldb.load_case(caseid, ["SNUADC/PLETH", "SNUADC/ART"], interval=1.0 / TARGET_FS)
    except Exception:
        return []
    if vals is None or vals.ndim != 2 or vals.shape[1] < 2 or vals.shape[0] < WIN_SAMPLES * 4:
        return []

    pleth = vals[:, 0]
    art = vals[:, 1]
    n_total = len(pleth)

    # Sample evenly across the case to capture natural hemodynamic BP changes
    starts = list(range(0, n_total - WIN_SAMPLES, WIN_SAMPLES))
    if not starts:
        return []
    if len(starts) > MAX_WINDOWS_PER_CASE * 3:
        step = max(1, len(starts) // (MAX_WINDOWS_PER_CASE * 3))
        starts = starts[::step]

    rows: List[Dict[str, float]] = []
    for start in starts:
        if len(rows) >= MAX_WINDOWS_PER_CASE:
            break
        p_win = pleth[start : start + WIN_SAMPLES]
        a_win = art[start : start + WIN_SAMPLES]
        if np.any(~np.isfinite(p_win)) or np.any(~np.isfinite(a_win)):
            continue
        if float(np.std(p_win)) < 1e-4:
            continue

        bp = extract_art_bp(a_win, TARGET_FS)
        if bp is None:
            continue
        art_sbp, art_dbp = bp

        try:
            bvp = bandpass_cardiac(p_win - float(np.mean(p_win)), TARGET_FS)
        except Exception:
            continue

        psd_bpm, snr_db = spectral_snr_db(bvp, TARGET_FS)
        if snr_db < 0.5 or psd_bpm < 45.0 or psd_bpm > 165.0:
            continue

        peak_indices, clean_ibi, artifact_ratio = detect_ibi_peaks(bvp, TARGET_FS)
        if len(clean_ibi) < 10 or artifact_ratio > 0.35:
            continue
        ibi_bpm = 60000.0 / float(np.median(clean_ibi))
        if abs(psd_bpm - ibi_bpm) > 10.0:
            continue
        pulse_bpm = round(0.65 * psd_bpm + 0.35 * ibi_bpm, 2)
        hrv_sdnn = round(float(np.std(clean_ibi, ddof=1)), 2) if len(clean_ibi) >= 10 else float("nan")

        pwa = extract_pwa_features(bvp, peak_indices, TARGET_FS)
        if pwa is None:
            continue

        row: Dict[str, float] = {
            "caseid": float(caseid),
            "win_idx": float(start // WIN_SAMPLES),
            "art_sbp": art_sbp,
            "art_dbp": art_dbp,
            "snr_db": round(snr_db, 2),
            "pulse_bpm": pulse_bpm,
            "hrv_sdnn_ms": hrv_sdnn,
            "age_years": age,
            "bmi": bmi,
            "gender_female": gender_female,
        }
        row.update(pwa)
        rows.append(row)

    return rows


def main() -> None:
    print("Querying VitalDB (CC-BY-4.0) cases with SNUADC/PLETH + SNUADC/ART...")
    caseids = set(vitaldb.find_cases("SNUADC/PLETH,SNUADC/ART"))
    print(f"Found {len(caseids)} raw VitalDB cases with both PLETH and ART tracks.")

    df_clin = vitaldb.load_clinical_data()
    if df_clin is None or df_clin.empty:
        df_clin = pd.read_csv("https://api.vitaldb.net/cases")
    df_clin["caseid"] = pd.to_numeric(df_clin["caseid"], errors="coerce")
    df_clin = df_clin[df_clin["caseid"].isin(caseids)].copy()
    df_clin["age"] = pd.to_numeric(df_clin["age"], errors="coerce")
    df_clin["height"] = pd.to_numeric(df_clin["height"], errors="coerce")
    df_clin["weight"] = pd.to_numeric(df_clin["weight"], errors="coerce")
    df_clin = df_clin[
        (df_clin["age"] >= 18) & (df_clin["age"] <= 95)
        & (df_clin["height"] >= 120) & (df_clin["height"] <= 220)
        & (df_clin["weight"] >= 30) & (df_clin["weight"] <= 180)
        & (df_clin["sex"].isin(["M", "F"]))
    ].copy()
    df_clin["bmi"] = df_clin["weight"] / ((df_clin["height"] / 100.0) ** 2)
    df_clin["gender_female"] = (df_clin["sex"] == "F").astype(float)

    # Deterministic shuffled sample across full surgical cohort for demographic diversity
    df_clin = df_clin.sample(frac=1.0, random_state=42).head(MAX_CANDIDATE_CASES)
    tasks = [
        (int(r.caseid), float(r.age), round(float(r.bmi), 2), float(r.gender_female))
        for r in df_clin.itertuples(index=False)
    ]
    print(f"Streaming up to {len(tasks)} adult cases (target: {TARGET_VALID_CASES} cases / {TARGET_WINDOWS} windows)...")

    all_rows: List[Dict[str, float]] = []
    valid_cases = 0
    done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        future_map = {pool.submit(process_case, t): t[0] for t in tasks}
        for fut in concurrent.futures.as_completed(future_map):
            done += 1
            res = fut.result()
            if len(res) >= 4:
                all_rows.extend(res)
                valid_cases += 1
            if done % 15 == 0 or valid_cases >= TARGET_VALID_CASES:
                print(f"  Progress: {done}/{len(tasks)} checked | {valid_cases} valid cases | {len(all_rows)} clean 30s windows", flush=True)
            if valid_cases >= TARGET_VALID_CASES and len(all_rows) >= TARGET_WINDOWS:
                for pending in future_map:
                    if not pending.done():
                        pending.cancel()
                break

    if not all_rows:
        raise RuntimeError("No valid VitalDB windows extracted.")

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["caseid", "win_idx"]).reset_index(drop=True)
    win_path = DATA_DIR / "vitaldb_windows.csv.gz"
    df.to_csv(win_path, index=False, compression="gzip")

    # Build within-subject 1-cuff calibration pairs (earliest clean baseline -> later windows)
    pair_rows: List[Dict[str, float]] = []
    for caseid, grp in df.groupby("caseid"):
        grp = grp.sort_values("win_idx").reset_index(drop=True)
        if len(grp) < 3:
            continue
        base = grp.iloc[0]
        for i in range(1, len(grp)):
            cur = grp.iloc[i]
            p_row: Dict[str, float] = {
                "caseid": float(caseid),
                "base_sbp": float(base["art_sbp"]),
                "base_dbp": float(base["art_dbp"]),
                "delta_hr": round(float(cur["pulse_bpm"]) - float(base["pulse_bpm"]), 2),
                "art_sbp": float(cur["art_sbp"]),
                "art_dbp": float(cur["art_dbp"]),
                "delta_sbp": round(float(cur["art_sbp"]) - float(base["art_sbp"]), 2),
                "delta_dbp": round(float(cur["art_dbp"]) - float(base["art_dbp"]), 2),
            }
            for col in PWA_ONLY_NAMES:
                p_row[col] = float(cur[col])
            pair_rows.append(p_row)

    df_pairs = pd.DataFrame(pair_rows)
    pair_path = DATA_DIR / "vitaldb_pairs.csv.gz"
    df_pairs.to_csv(pair_path, index=False, compression="gzip")

    print("\n=== VitalDB Ingestion Complete ===")
    print(f"Cases: {df['caseid'].nunique()} | Windows: {len(df)} | Calibration pairs: {len(df_pairs)}")
    print(f"SBP mean={df['art_sbp'].mean():.1f}, std={df['art_sbp'].std():.1f}, min={df['art_sbp'].min():.1f}, max={df['art_sbp'].max():.1f}")
    print(f"DBP mean={df['art_dbp'].mean():.1f}, std={df['art_dbp'].std():.1f}, min={df['art_dbp'].min():.1f}, max={df['art_dbp'].max():.1f}")
    print(f"Saved: {win_path} and {pair_path}")


if __name__ == "__main__":
    main()

"""
Trains regularized Histogram GBDT blood pressure models (`HistGradientBoostingRegressor`,
LightGBM's exact histogram algorithm with native NaN routing) on commercially permissible
VitalDB (CC-BY-4.0) 30-second PPG/ART windows.

Enforces strict subject-disjoint train/val/test splits (`caseid`) so zero patient leakage occurs,
benchmarks directly against the existing Windkessel heuristic on the same held-out test patients,
and supports blending future SehatYaar.pk paired-cuff CSV data via `--clinic-csv`.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (  # noqa: E402
    CALIBRATED_DELTA_FEATURE_NAMES,
    COLD_BP_FEATURE_NAMES,
    windkessel_predict_calibrated,
    windkessel_predict_cold,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    return {
        "n": int(len(y_true)),
        "mae": round(float(np.mean(abs_err)), 2),
        "me": round(float(np.mean(err)), 2),
        "sd": round(float(np.std(err, ddof=1)) if len(err) > 1 else 0.0, 2),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "pct_5": round(float(np.mean(abs_err <= 5.0) * 100.0), 1),
        "pct_10": round(float(np.mean(abs_err <= 10.0) * 100.0), 1),
        "pct_15": round(float(np.mean(abs_err <= 15.0) * 100.0), 1),
    }


def make_gbdt(seed: int = 42, max_iter: int = 45, max_depth: int = 4, l2: float = 2.5) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.06,
        max_iter=max_iter,
        max_depth=max_depth,
        max_leaf_nodes=12,
        min_samples_leaf=35,
        l2_regularization=l2,
        early_stopping=False,
        random_state=seed,
    )


def augment_missing_demographics(X: np.ndarray, y: np.ndarray, w: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Appends a 20% sample with randomly masked optional demographics so trees learn NaN branches."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    sub_n = max(1, int(n * 0.20))
    idx = rng.choice(n, size=sub_n, replace=False)
    X_aug = X[idx].copy()
    # Indices: 1=hrv_sdnn_ms, 2=age_years, 3=bmi, 4=gender_female
    mask = rng.random((sub_n, 4)) < 0.55
    X_aug[:, 1:5] = np.where(mask, np.nan, X_aug[:, 1:5])
    return (
        np.vstack([X, X_aug]),
        np.concatenate([y, y[idx]]),
        np.concatenate([w, w[idx] * 0.6]),
    )


def subject_split(caseids: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict 70% train / 15% val / 15% test split grouped by `caseid`."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss1.split(caseids, groups=caseids))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(gss2.split(temp_idx, groups=caseids[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    s_tr = set(caseids[train_idx].tolist())
    s_va = set(caseids[val_idx].tolist())
    s_te = set(caseids[test_idx].tolist())
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), "Subject leakage detected!"
    return train_idx, val_idx, test_idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinic-csv", type=str, default=None, help="Optional SehatYaar.pk anonymized paired-cuff CSV")
    parser.add_argument("--clinic-weight", type=float, default=5.0, help="Sample weight for clinic calibration rows")
    args = parser.parse_args()

    win_path = DATA_DIR / "vitaldb_windows.csv.gz"
    pair_path = DATA_DIR / "vitaldb_pairs.csv.gz"
    if not win_path.exists() or not pair_path.exists():
        raise FileNotFoundError("Run `ml/fetch_vitaldb.py` first to generate VitalDB feature windows.")

    df_win = pd.read_csv(win_path)
    df_pair = pd.read_csv(pair_path)

    clinic_rows_added = 0
    if args.clinic_csv:
        df_clinic = pd.read_csv(args.clinic_csv)
        req_cols = {"cuff_bp_sys", "cuff_bp_dia", *COLD_BP_FEATURE_NAMES}
        missing = req_cols - set(df_clinic.columns)
        if missing:
            raise ValueError(f"Clinic CSV missing required columns: {sorted(missing)}")
        df_c = df_clinic.copy()
        df_c["art_sbp"] = df_c["cuff_bp_sys"]
        df_c["art_dbp"] = df_c["cuff_bp_dia"]
        df_c["caseid"] = np.arange(900000, 900000 + len(df_c))
        df_c["is_clinic"] = 1.0
        df_win["is_clinic"] = 0.0
        df_win = pd.concat([df_win, df_c[["caseid", "art_sbp", "art_dbp", "is_clinic", *COLD_BP_FEATURE_NAMES]]], ignore_index=True)
        clinic_rows_added = len(df_c)
        print(f"Blended {clinic_rows_added} SehatYaar.pk paired-cuff calibration rows (weight={args.clinic_weight}x).")
    else:
        df_win["is_clinic"] = 0.0

    # --- 1) Cold-Start Screening Models (20 features) ---
    X_cold = df_win[COLD_BP_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_sbp = df_win["art_sbp"].to_numpy(dtype=np.float64)
    y_dbp = df_win["art_dbp"].to_numpy(dtype=np.float64)
    w_all = np.where(df_win["is_clinic"].to_numpy() > 0.5, args.clinic_weight, 1.0)
    groups_cold = df_win["caseid"].to_numpy()

    tr_c, va_c, te_c = subject_split(groups_cold, seed=42)
    X_tr_aug, ys_tr_aug, w_tr_aug = augment_missing_demographics(X_cold[tr_c], y_sbp[tr_c], w_all[tr_c], seed=42)
    _, yd_tr_aug, _ = augment_missing_demographics(X_cold[tr_c], y_dbp[tr_c], w_all[tr_c], seed=42)

    m_sbp_cold = make_gbdt(seed=42, max_iter=45, max_depth=4, l2=2.5).fit(X_tr_aug, ys_tr_aug, sample_weight=w_tr_aug)
    m_dbp_cold = make_gbdt(seed=43, max_iter=45, max_depth=4, l2=2.5).fit(X_tr_aug, yd_tr_aug, sample_weight=w_tr_aug)

    # Evaluate Cold-Start on held-out unseen patients
    pred_sbp_cold = np.clip(m_sbp_cold.predict(X_cold[te_c]), 75.0, 220.0)
    pred_dbp_cold = np.clip(m_dbp_cold.predict(X_cold[te_c]), 40.0, pred_sbp_cold - 15.0)

    # Also evaluate Windkessel heuristic baseline on exact same test windows
    wk_sbp_list: List[float] = []
    wk_dbp_list: List[float] = []
    for idx in te_c:
        s, d = windkessel_predict_cold(df_win.iloc[int(idx)].to_dict())
        wk_sbp_list.append(s)
        wk_dbp_list.append(d)
    wk_sbp = np.array(wk_sbp_list, dtype=np.float64)
    wk_dbp = np.array(wk_dbp_list, dtype=np.float64)

    # Also test Cold-Start when demographics are masked (missing height/weight/age)
    X_te_masked = X_cold[te_c].copy()
    X_te_masked[:, 2:5] = np.nan
    pred_sbp_cold_nodemo = np.clip(m_sbp_cold.predict(X_te_masked), 75.0, 220.0)
    pred_dbp_cold_nodemo = np.clip(m_dbp_cold.predict(X_te_masked), 40.0, pred_sbp_cold_nodemo - 15.0)

    # --- 2) 1-Cuff Calibrated Delta Models (18 features) ---
    X_pair = df_pair[CALIBRATED_DELTA_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_dsbp = df_pair["delta_sbp"].to_numpy(dtype=np.float64)
    y_ddbp = df_pair["delta_dbp"].to_numpy(dtype=np.float64)
    y_psbp = df_pair["art_sbp"].to_numpy(dtype=np.float64)
    y_pdbp = df_pair["art_dbp"].to_numpy(dtype=np.float64)
    base_sbp_p = df_pair["base_sbp"].to_numpy(dtype=np.float64)
    base_dbp_p = df_pair["base_dbp"].to_numpy(dtype=np.float64)

    # Reuse exact same held-out caseid split for pairs so zero cross-task leakage
    tr_cases = set(groups_cold[tr_c].tolist())
    te_cases = set(groups_cold[te_c].tolist())
    p_groups = df_pair["caseid"].to_numpy()
    tr_p = np.array([i for i, g in enumerate(p_groups) if g in tr_cases], dtype=int)
    te_p = np.array([i for i, g in enumerate(p_groups) if g in te_cases], dtype=int)

    m_dsbp = make_gbdt(seed=44, max_iter=45, max_depth=4, l2=3.0).fit(X_pair[tr_p], y_dsbp[tr_p])
    m_ddbp = make_gbdt(seed=45, max_iter=45, max_depth=4, l2=3.0).fit(X_pair[tr_p], y_ddbp[tr_p])

    pred_sbp_cal = np.clip(base_sbp_p[te_p] + m_dsbp.predict(X_pair[te_p]), 75.0, 220.0)
    pred_dbp_cal = np.clip(base_dbp_p[te_p] + m_ddbp.predict(X_pair[te_p]), 45.0, pred_sbp_cal - 15.0)

    # Also evaluate Windkessel calibrated baseline on exact same test pairs
    wk_cal_s: List[float] = []
    wk_cal_d: List[float] = []
    for idx in te_p:
        s, d = windkessel_predict_calibrated(df_pair.iloc[int(idx)].to_dict())
        wk_cal_s.append(s)
        wk_cal_d.append(d)
    wk_cal_sbp = np.array(wk_cal_s, dtype=np.float64)
    wk_cal_dbp = np.array(wk_cal_d, dtype=np.float64)

    # Naive constant baseline predictor (always predict baseline cuff reading unchanged)
    naive_sbp_metrics = compute_metrics(y_psbp[te_p], base_sbp_p[te_p])
    naive_dbp_metrics = compute_metrics(y_pdbp[te_p], base_dbp_p[te_p])

    # Permutation importance on held-out cold-start SBP test set
    perm = permutation_importance(m_sbp_cold, X_cold[te_c], y_sbp[te_c], n_repeats=5, random_state=42, scoring="neg_mean_absolute_error")
    top_feats = sorted(
        [(COLD_BP_FEATURE_NAMES[i], round(float(perm.importances_mean[i]), 3)) for i in range(len(COLD_BP_FEATURE_NAMES))],
        key=lambda kv: kv[1],
        reverse=True,
    )[:8]

    metrics = {
        "dataset": "VitalDB (CC-BY-4.0)",
        "model_version": "vitaldb-gbdt-v1",
        "clinic_rows_added": clinic_rows_added,
        "counts": {
            "total_cases": int(df_win["caseid"].nunique()),
            "train_cases": len(tr_cases),
            "val_cases": int(len(set(groups_cold[va_c].tolist()))),
            "test_cases": len(te_cases),
            "total_windows": int(len(df_win)),
            "test_windows": int(len(te_c)),
            "total_pairs": int(len(df_pair)),
            "test_pairs": int(len(te_p)),
        },
        "cold_start": {
            "windkessel_sbp": compute_metrics(y_sbp[te_c], wk_sbp),
            "windkessel_dbp": compute_metrics(y_dbp[te_c], wk_dbp),
            "gbdt_sbp": compute_metrics(y_sbp[te_c], pred_sbp_cold),
            "gbdt_dbp": compute_metrics(y_dbp[te_c], pred_dbp_cold),
            "gbdt_sbp_no_demo": compute_metrics(y_sbp[te_c], pred_sbp_cold_nodemo),
            "gbdt_dbp_no_demo": compute_metrics(y_dbp[te_c], pred_dbp_cold_nodemo),
        },
        "calibrated_1cuff": {
            "naive_hold_sbp": naive_sbp_metrics,
            "naive_hold_dbp": naive_dbp_metrics,
            "windkessel_sbp": compute_metrics(y_psbp[te_p], wk_cal_sbp),
            "windkessel_dbp": compute_metrics(y_pdbp[te_p], wk_cal_dbp),
            "gbdt_sbp": compute_metrics(y_psbp[te_p], pred_sbp_cal),
            "gbdt_dbp": compute_metrics(y_pdbp[te_p], pred_dbp_cal),
        },
        "top_sbp_features": top_feats,
    }

    bundle = {
        "models": {
            "sbp_cold": m_sbp_cold,
            "dbp_cold": m_dbp_cold,
            "delta_sbp": m_dsbp,
            "delta_dbp": m_ddbp,
        },
        "parity_cold_X": X_cold[te_c],
        "parity_pair_X": X_pair[te_p],
        "metrics": metrics,
    }
    with open(DATA_DIR / "models.pkl", "wb") as f:
        pickle.dump(bundle, f)

    with open(REPORTS_DIR / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cs = metrics["cold_start"]
    ca = metrics["calibrated_1cuff"]
    c = metrics["counts"]

    report_md = f"""# Sehat Scan Tier 1 — VitalDB (`CC-BY-4.0`) Blood Pressure Benchmark Report

- **Model Version:** `{metrics['model_version']}`
- **Algorithm:** Regularized `HistGradientBoostingRegressor` (LightGBM histogram GBDT algorithm with native `NaN` missing-value routing, `45` trees, `max_depth=4`, `max_leaf_nodes=12`)
- **Dataset:** **VitalDB** (`CC-BY-4.0`, commercial use permitted with attribution) — Lee et al., *Sci Data* 2022;9(1):279
- **Split Protocol:** Strict **subject-disjoint** (`caseid`) split — zero patient leakage across train/val/test
- **Cohort Size:** `{c['total_cases']}` adult patients (`{c['train_cases']}` train / `{c['val_cases']}` val / `{c['test_cases']}` held-out test) · `{c['total_windows']}` clean 30s windows · `{c['total_pairs']}` within-subject 1-cuff calibration pairs

## Held-Out Test Set Results (Unseen Patients)

### 1. Cold-Start Screening Mode (No Prior Cuff Reading)

| Model | Target | MAE (mmHg) | SD (mmHg) | RMSE | ≤ ±5 mmHg | ≤ ±10 mmHg | ≤ ±15 mmHg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old Windkessel Heuristic | SBP (Upper) | **{cs['windkessel_sbp']['mae']}** | {cs['windkessel_sbp']['sd']} | {cs['windkessel_sbp']['rmse']} | {cs['windkessel_sbp']['pct_5']}% | {cs['windkessel_sbp']['pct_10']}% | {cs['windkessel_sbp']['pct_15']}% |
| **Tier 1 GBDT (Full Demo)** | **SBP (Upper)** | **{cs['gbdt_sbp']['mae']}** | {cs['gbdt_sbp']['sd']} | {cs['gbdt_sbp']['rmse']} | {cs['gbdt_sbp']['pct_5']}% | {cs['gbdt_sbp']['pct_10']}% | {cs['gbdt_sbp']['pct_15']}% |
| Tier 1 GBDT (Missing Demo) | SBP (Upper) | {cs['gbdt_sbp_no_demo']['mae']} | {cs['gbdt_sbp_no_demo']['sd']} | {cs['gbdt_sbp_no_demo']['rmse']} | {cs['gbdt_sbp_no_demo']['pct_5']}% | {cs['gbdt_sbp_no_demo']['pct_10']}% | {cs['gbdt_sbp_no_demo']['pct_15']}% |
| Old Windkessel Heuristic | DBP (Lower) | **{cs['windkessel_dbp']['mae']}** | {cs['windkessel_dbp']['sd']} | {cs['windkessel_dbp']['rmse']} | {cs['windkessel_dbp']['pct_5']}% | {cs['windkessel_dbp']['pct_10']}% | {cs['windkessel_dbp']['pct_15']}% |
| **Tier 1 GBDT (Full Demo)** | **DBP (Lower)** | **{cs['gbdt_dbp']['mae']}** | {cs['gbdt_dbp']['sd']} | {cs['gbdt_dbp']['rmse']} | {cs['gbdt_dbp']['pct_5']}% | {cs['gbdt_dbp']['pct_10']}% | {cs['gbdt_dbp']['pct_15']}% |
| Tier 1 GBDT (Missing Demo) | DBP (Lower) | {cs['gbdt_dbp_no_demo']['mae']} | {cs['gbdt_dbp_no_demo']['sd']} | {cs['gbdt_dbp_no_demo']['rmse']} | {cs['gbdt_dbp_no_demo']['pct_5']}% | {cs['gbdt_dbp_no_demo']['pct_10']}% | {cs['gbdt_dbp_no_demo']['pct_15']}% |

### 2. 1-Cuff Calibrated Trend Mode (1 Prior Baseline Reading)

| Model | Target | MAE (mmHg) | SD (mmHg) | RMSE | ≤ ±5 mmHg | ≤ ±10 mmHg | ≤ ±15 mmHg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Baseline Hold | SBP (Upper) | {ca['naive_hold_sbp']['mae']} | {ca['naive_hold_sbp']['sd']} | {ca['naive_hold_sbp']['rmse']} | {ca['naive_hold_sbp']['pct_5']}% | {ca['naive_hold_sbp']['pct_10']}% | {ca['naive_hold_sbp']['pct_15']}% |
| Old Windkessel Calibrated | SBP (Upper) | **{ca['windkessel_sbp']['mae']}** | {ca['windkessel_sbp']['sd']} | {ca['windkessel_sbp']['rmse']} | {ca['windkessel_sbp']['pct_5']}% | {ca['windkessel_sbp']['pct_10']}% | {ca['windkessel_sbp']['pct_15']}% |
| **Tier 1 Delta GBDT** | **SBP (Upper)** | **{ca['gbdt_sbp']['mae']}** | {ca['gbdt_sbp']['sd']} | {ca['gbdt_sbp']['rmse']} | {ca['gbdt_sbp']['pct_5']}% | {ca['gbdt_sbp']['pct_10']}% | {ca['gbdt_sbp']['pct_15']}% |
| Naive Baseline Hold | DBP (Lower) | {ca['naive_hold_dbp']['mae']} | {ca['naive_hold_dbp']['sd']} | {ca['naive_hold_dbp']['rmse']} | {ca['naive_hold_dbp']['pct_5']}% | {ca['naive_hold_dbp']['pct_10']}% | {ca['naive_hold_dbp']['pct_15']}% |
| Old Windkessel Calibrated | DBP (Lower) | **{ca['windkessel_dbp']['mae']}** | {ca['windkessel_dbp']['sd']} | {ca['windkessel_dbp']['rmse']} | {ca['windkessel_dbp']['pct_5']}% | {ca['windkessel_dbp']['pct_10']}% | {ca['windkessel_dbp']['pct_15']}% |
| **Tier 1 Delta GBDT** | **DBP (Lower)** | **{ca['gbdt_dbp']['mae']}** | {ca['gbdt_dbp']['sd']} | {ca['gbdt_dbp']['rmse']} | {ca['gbdt_dbp']['pct_5']}% | {ca['gbdt_dbp']['pct_10']}% | {ca['gbdt_dbp']['pct_15']}% |

## Top Cold-Start SBP Features (Permutation Importance, mmHg MAE Impact)

{chr(10).join(f"- `{name}`: `+{imp:.3f} mmHg`" for name, imp in top_feats)}

> **Clinical Scope Note:** VitalDB contains intraoperative contact PPG (`SNUADC/PLETH`) and invasive arterial BP (`SNUADC/ART`). Tier 1 provides real data-trained calibration for pulse morphology → BP mapping, especially benefiting Fingertip + Flash PPG and clean facial rPPG. Always fine-tune on **SehatYaar.pk** paired-cuff consultations (`--clinic-csv`) to close the mobile front-camera domain gap, and always confirm abnormal BP with a medical sphygmomanometer cuff.
"""
    (REPORTS_DIR / "benchmark_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()

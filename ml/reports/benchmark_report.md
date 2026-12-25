# Sehat Scan Tier 1 — VitalDB (`CC-BY-4.0`) Blood Pressure Benchmark Report

- **Model Version:** `vitaldb-gbdt-v1`
- **Algorithm:** Regularized `HistGradientBoostingRegressor` (LightGBM histogram GBDT algorithm with native `NaN` missing-value routing, `45` trees, `max_depth=4`, `max_leaf_nodes=12`)
- **Dataset:** **VitalDB** (`CC-BY-4.0`, commercial use permitted with attribution) — Lee et al., *Sci Data* 2022;9(1):279
- **Split Protocol:** Strict **subject-disjoint** (`caseid`) split — zero patient leakage across train/val/test
- **Cohort Size:** `150` adult patients (`105` train / `22` val / `23` held-out test) · `5945` clean 30s windows · `5795` within-subject 1-cuff calibration pairs

## Held-Out Test Set Results (Unseen Patients)

### 1. Cold-Start Screening Mode (No Prior Cuff Reading)

| Model | Target | MAE (mmHg) | SD (mmHg) | RMSE | ≤ ±5 mmHg | ≤ ±10 mmHg | ≤ ±15 mmHg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old Windkessel Heuristic | SBP (Upper) | **21.36** | 22.86 | 25.56 | 14.2% | 26.2% | 36.5% |
| **Tier 1 GBDT (Full Demo)** | **SBP (Upper)** | **17.39** | 21.27 | 21.58 | 17.5% | 34.0% | 50.7% |
| Tier 1 GBDT (Missing Demo) | SBP (Upper) | 16.56 | 20.58 | 20.75 | 17.0% | 34.8% | 52.7% |
| Old Windkessel Heuristic | DBP (Lower) | **20.49** | 12.61 | 23.14 | 9.7% | 19.7% | 34.7% |
| **Tier 1 GBDT (Full Demo)** | **DBP (Lower)** | **10.27** | 11.91 | 12.59 | 28.4% | 53.3% | 75.9% |
| Tier 1 GBDT (Missing Demo) | DBP (Lower) | 10.19 | 11.62 | 12.39 | 28.4% | 51.8% | 74.6% |

### 2. 1-Cuff Calibrated Trend Mode (1 Prior Baseline Reading)

| Model | Target | MAE (mmHg) | SD (mmHg) | RMSE | ≤ ±5 mmHg | ≤ ±10 mmHg | ≤ ±15 mmHg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Baseline Hold | SBP (Upper) | 29.95 | 34.11 | 40.05 | 11.6% | 23.6% | 36.9% |
| Old Windkessel Calibrated | SBP (Upper) | **27.42** | 32.35 | 36.12 | 12.9% | 26.1% | 39.0% |
| **Tier 1 Delta GBDT** | **SBP (Upper)** | **19.43** | 23.06 | 24.94 | 16.6% | 32.1% | 44.6% |
| Naive Baseline Hold | DBP (Lower) | 15.08 | 18.1 | 20.68 | 27.4% | 47.9% | 61.2% |
| Old Windkessel Calibrated | DBP (Lower) | **13.28** | 16.53 | 17.93 | 29.9% | 51.2% | 66.4% |
| **Tier 1 Delta GBDT** | **DBP (Lower)** | **9.45** | 11.69 | 12.42 | 36.9% | 60.5% | 80.4% |

## Top Cold-Start SBP Features (Permutation Importance, mmHg MAE Impact)

- `apg_c_a`: `+0.401 mmHg`
- `apg_b_a`: `+0.249 mmHg`
- `width_25_ratio`: `+0.237 mmHg`
- `age_years`: `+0.144 mmHg`
- `pulse_bpm`: `+0.111 mmHg`
- `bmi`: `+0.096 mmHg`
- `crest_time_ratio`: `+0.062 mmHg`
- `min_vpg`: `+0.026 mmHg`

> **Clinical Scope Note:** VitalDB contains intraoperative contact PPG (`SNUADC/PLETH`) and invasive arterial BP (`SNUADC/ART`). Tier 1 provides real data-trained calibration for pulse morphology → BP mapping, especially benefiting Fingertip + Flash PPG and clean facial rPPG. Always fine-tune on **SehatYaar.pk** paired-cuff consultations (`--clinic-csv`) to close the mobile front-camera domain gap, and always confirm abnormal BP with a medical sphygmomanometer cuff.

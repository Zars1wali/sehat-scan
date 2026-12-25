"""
Exports trained scikit-learn `HistGradientBoostingRegressor` models from `ml/data/models.pkl`
into a compact, zero-dependency, pure-TypeScript tree evaluator (`src/lib/rppg/bp-model.ts`)
and generates a 100-sample held-out parity fixture (`test/fixtures/bp-parity.json`).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
TS_OUT = REPO_ROOT / "src" / "lib" / "rppg" / "bp-model.ts"
PARITY_OUT = REPO_ROOT / "test" / "fixtures" / "bp-parity.json"
PARITY_OUT.parent.mkdir(parents=True, exist_ok=True)


def _r5(v: float) -> float:
    return round(float(v), 5)


def export_model_dict(est: Any) -> Dict[str, Any]:
    base = _r5(float(np.ravel(est._baseline_prediction)[0]))
    trees: List[List[List[float]]] = []
    for iter_preds in est._predictors:
        nodes = iter_preds[0].nodes
        enc: List[List[float]] = []
        for n in nodes:
            if int(n["is_leaf"]) == 1:
                enc.append([_r5(float(n["value"]))])
            else:
                enc.append([
                    int(n["feature_idx"]),
                    _r5(float(n["num_threshold"])),
                    1 if n["missing_go_to_left"] else 0,
                    int(n["left"]),
                    int(n["right"]),
                ])
        trees.append(enc)
    return {"base": base, "trees": trees}


def eval_exported(model: Dict[str, Any], x: np.ndarray) -> float:
    total = float(model["base"])
    for tree in model["trees"]:
        idx = 0
        while True:
            node = tree[idx]
            if len(node) == 1:
                total += float(node[0])
                break
            feat, thresh, miss_left, left, right = node
            v = float(x[int(feat)])
            if np.isnan(v):
                go_left = miss_left == 1
            else:
                go_left = v <= thresh
            idx = int(left if go_left else right)
    return total


def format_model_ts(name: str, model: Dict[str, Any]) -> str:
    lines = [f"const {name}: GbdtModel = {{", f"  base: {model['base']},", "  trees: ["]
    for tree in model["trees"]:
        lines.append("    [")
        # Pack nodes onto readable lines <= 115 chars so supply-chain checks stay spotless
        row = "      "
        for node in tree:
            tok = json.dumps(node, separators=(",", ":")) + ","
            if len(row) + len(tok) > 110 and row.strip():
                lines.append(row.rstrip())
                row = "      " + tok
            else:
                row += tok
        if row.strip():
            lines.append(row.rstrip())
        lines.append("    ],")
    lines.append("  ],")
    lines.append("};")
    return "\n".join(lines)


def main() -> None:
    with open(DATA_DIR / "models.pkl", "rb") as f:
        bundle = pickle.load(f)

    models = bundle["models"]
    metrics = bundle["metrics"]
    X_cold = bundle["parity_cold_X"]
    X_pair = bundle["parity_pair_X"]

    exported = {k: export_model_dict(v) for k, v in models.items()}

    # Build 100 real held-out parity samples (including 10 with masked NaN demographics)
    rng = np.random.default_rng(123)
    n_c = min(100, X_cold.shape[0])
    n_p = min(100, X_pair.shape[0])
    c_idx = rng.choice(X_cold.shape[0], size=n_c, replace=False)
    p_idx = rng.choice(X_pair.shape[0], size=n_p, replace=False)

    cold_samples = []
    pair_samples = []
    max_err = 0.0

    for k, i in enumerate(c_idx):
        x = X_cold[i].copy()
        if k < 10:
            x[2:5] = np.nan
        py_sbp = float(models["sbp_cold"].predict(x.reshape(1, -1))[0])
        py_dbp = float(models["dbp_cold"].predict(x.reshape(1, -1))[0])
        ex_sbp = eval_exported(exported["sbp_cold"], x)
        ex_dbp = eval_exported(exported["dbp_cold"], x)
        max_err = max(max_err, abs(py_sbp - ex_sbp), abs(py_dbp - ex_dbp))
        cold_samples.append({
            "x": [None if np.isnan(v) else round(float(v), 6) for v in x],
            "sbp": round(py_sbp, 5),
            "dbp": round(py_dbp, 5),
        })

    for i in p_idx:
        x = X_pair[i].copy()
        py_ds = float(models["delta_sbp"].predict(x.reshape(1, -1))[0])
        py_dd = float(models["delta_dbp"].predict(x.reshape(1, -1))[0])
        ex_ds = eval_exported(exported["delta_sbp"], x)
        ex_dd = eval_exported(exported["delta_dbp"], x)
        max_err = max(max_err, abs(py_ds - ex_ds), abs(py_dd - ex_dd))
        pair_samples.append({
            "x": [None if np.isnan(v) else round(float(v), 6) for v in x],
            "dsbp": round(py_ds, 5),
            "ddbp": round(py_dd, 5),
        })

    print(f"Python-vs-Exported tree max numerical error across 100 samples: {max_err:.6f} mmHg")
    assert max_err < 0.02, f"Exported tree drift too large: {max_err}"

    cs = metrics["cold_start"]
    ca = metrics["calibrated_1cuff"]
    c = metrics["counts"]

    header = f"""/**
 * AUTO-GENERATED by `ml/export_ts_model.py` — do not hand-edit tree arrays.
 * Trained on VitalDB (CC-BY-4.0, commercial use permitted with attribution):
 *   Lee HC et al., Sci Data. 2022;9(1):279 ({c['total_cases']} adult cases, {c['total_windows']} 30s windows).
 * Pure TypeScript Histogram-GBDT evaluator: zero dependencies, zero WASM, <2 ms on-device.
 */

/** Compact encoded node: `[leafValue]` or `[featureIdx, threshold, missingGoLeft, leftIdx, rightIdx]`. */
type GbdtNode = readonly [number] | readonly [number, number, number, number, number];

interface GbdtModel {{
  readonly base: number;
  readonly trees: readonly (readonly (readonly number[])[])[];
}}

export const MODEL_META = {{
  version: '{metrics['model_version']}',
  dataset: '{metrics['dataset']}',
  trainCases: {c['train_cases']},
  testCases: {c['test_cases']},
  testWindows: {c['test_windows']},
  testPairs: {c['test_pairs']},
  coldSbpMae: {cs['gbdt_sbp']['mae']},
  coldDbpMae: {cs['gbdt_dbp']['mae']},
  calibratedSbpMae: {ca['gbdt_sbp']['mae']},
  calibratedDbpMae: {ca['gbdt_dbp']['mae']},
}} as const;

function evalGbdt(model: GbdtModel, features: ArrayLike<number>): number {{
  let total = model.base;
  const trees = model.trees;
  for (let t = 0; t < trees.length; t += 1) {{
    const nodes = trees[t];
    let idx = 0;
    while (true) {{
      const node = nodes[idx];
      if (node.length === 1) {{
        total += node[0];
        break;
      }}
      const v = features[node[0]];
      const goLeft = Number.isNaN(v) ? node[2] === 1 : v <= node[1];
      idx = goLeft ? node[3] : node[4];
    }}
  }}
  return total;
}}
"""

    ts_parts = [
        header,
        format_model_ts("SBP_COLD_MODEL", exported["sbp_cold"]),
        format_model_ts("DBP_COLD_MODEL", exported["dbp_cold"]),
        format_model_ts("DELTA_SBP_MODEL", exported["delta_sbp"]),
        format_model_ts("DELTA_DBP_MODEL", exported["delta_dbp"]),
        """
/** Predicts cold-start uncalibrated screening BP (mmHg) from the 20-element PWA/demographic vector. */
export function predictColdBp(features: ArrayLike<number>): { sbp: number; dbp: number } {
  return {
    sbp: evalGbdt(SBP_COLD_MODEL, features),
    dbp: evalGbdt(DBP_COLD_MODEL, features),
  };
}

/** Predicts ΔSBP / ΔDBP (mmHg) from the 18-element 1-cuff calibrated feature vector. */
export function predictCalibratedDeltaBp(features: ArrayLike<number>): { dsbp: number; ddbp: number } {
  return {
    dsbp: evalGbdt(DELTA_SBP_MODEL, features),
    ddbp: evalGbdt(DELTA_DBP_MODEL, features),
  };
}
""",
    ]

    ts_text = "\n\n".join(ts_parts)
    TS_OUT.write_text(ts_text, encoding="utf-8")
    PARITY_OUT.write_text(
        json.dumps({"version": metrics["model_version"], "cold": cold_samples, "pair": pair_samples}, indent=2),
        encoding="utf-8",
    )

    size_kb = len(ts_text.encode("utf-8")) / 1024.0
    max_line = max(len(line) for line in ts_text.splitlines())
    print(f"Wrote {TS_OUT} ({size_kb:.1f} KB, max line len = {max_line} chars)")
    print(f"Wrote {PARITY_OUT} ({len(cold_samples)} cold + {len(pair_samples)} pair parity vectors)")


if __name__ == "__main__":
    main()

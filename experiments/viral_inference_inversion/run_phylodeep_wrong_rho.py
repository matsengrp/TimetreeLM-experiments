#!/usr/bin/env python3
"""Live PhyloDeep (CNN-CBLV & FFNN-SS) evaluation under misspecified sampling probability rho.

Runs locally using the isolated PhyloDeep venv via benchmarks.phylodeep_bridge on all 300
Fig_3 trees under three realistic unknown-rho guesses:
  - midpoint:   rho_hat = 0.50
  - half_rho:   rho_hat = clip(0.5 * rho_true, 0.01, 1.0)
  - double_rho: rho_hat = clip(2.0 * rho_true, 0.01, 1.0)
Also records baseline exact-rho published accuracy/MRE for direct comparison against
TimetreeLM's zero-retraining inference inversion (which requires no rho guess).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
EXP_REPO_ROOT = EXP_DIR.parents[1]
TIMETREELM_ROOT = Path(
    os.environ.get(
        "TIMETREELM_ROOT",
        os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM")),
    )
)
for _p in (str(TIMETREELM_ROOT / "src"), str(TIMETREELM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.phylodeep_bridge import load_fig3_benchmark, run_live_phylodeep_batch
from benchmarks.phylodeep_track_a import confusion_and_accuracy, regression_metrics
from benchmarks.phylodeep_track_b import MODEL_NAMES


def main() -> None:
    t0 = time.perf_counter()
    fig3 = load_fig3_benchmark()
    all_nwks: list[str] = []
    true_labels: list[str] = []
    true_rho: list[float] = []
    for m in MODEL_NAMES:
        all_nwks.extend(fig3[m]["newicks"])
        true_labels.extend([m] * 100)
        true_rho.extend(fig3[m]["target"]["sampling_proba"].to_numpy(dtype=np.float64).tolist())
    true_rho_arr = np.asarray(true_rho, dtype=np.float64)

    guesses = {
        "true_rho": true_rho_arr,
        "midpoint_0p5": np.full_like(true_rho_arr, 0.50),
        "half_rho": np.clip(0.5 * true_rho_arr, 0.01, 1.0),
        "double_rho": np.clip(2.0 * true_rho_arr, 0.01, 1.0),
    }

    out: dict[str, Any] = {"scenarios": {}}
    rep_map = {"CNN_FULL_TREE": "CNN_CBLV", "FFNN_SUMSTATS": "FFNN_SS"}

    for sname, sp_arr in guesses.items():
        print(f"[PhyloDeep wrong-rho] Running scenario={sname} (300 trees)...", flush=True)
        res = run_live_phylodeep_batch(all_nwks, sp_arr.tolist())
        scen: dict[str, Any] = {}
        for rep_raw, rep_lbl in rep_map.items():
            ms = res["model_selection"][rep_raw]
            cols = [c.replace("Probability_", "") for c in ms["columns"]]  # ['BDEI', 'BD', 'BDSS']
            probs = np.asarray(ms["probs"], dtype=np.float64)
            preds = [cols[int(np.argmax(row))] for row in probs]
            ms_summary = confusion_and_accuracy(true_labels, preds)
            acc = ms_summary["accuracy"]

            param_res: dict[str, Any] = {}
            for m_idx, m in enumerate(MODEL_NAMES):
                tgt = fig3[m]["target"]
                rows = res["params"][rep_raw][m][m_idx * 100 : (m_idx + 1) * 100]
                param_res[m] = {}
                # R_0
                y_r0 = tgt["R_nought"].to_numpy(dtype=np.float64)
                p_r0 = np.array([r["R_naught"] for r in rows], dtype=np.float64)
                param_res[m]["R_0"] = regression_metrics(y_r0, p_r0)
                # infectious_period
                tau_col = "infectious_time" if m == "BDEI" else "infectious_period"
                y_tau = tgt[tau_col].to_numpy(dtype=np.float64)
                p_tau = np.array([r["Infectious_period"] for r in rows], dtype=np.float64)
                param_res[m]["infectious_period"] = regression_metrics(y_tau, p_tau)
                if m == "BDEI":
                    y_ir = tgt["incubation_time"].to_numpy(dtype=np.float64) / y_tau
                    p_ir = np.array([r["Incubation_period"] for r in rows], dtype=np.float64) / np.maximum(p_tau, 1e-12)
                    param_res[m]["inc_ratio"] = regression_metrics(y_ir, p_ir)
                elif m == "BDSS":
                    y_x = tgt["x_transmission"].to_numpy(dtype=np.float64)
                    p_x = np.array([r["X_transmission"] for r in rows], dtype=np.float64)
                    y_f = tgt["fraction_1"].to_numpy(dtype=np.float64)
                    p_f = np.array([r["Superspreading_individuals_fraction"] for r in rows], dtype=np.float64)
                    param_res[m]["x_transmission"] = regression_metrics(y_x, p_x)
                    param_res[m]["fraction_ss"] = regression_metrics(y_f, p_f)

            scen[rep_lbl] = {
                "model_selection": ms_summary,
                "parameter_recovery": param_res,
            }
            print(
                f"  [{sname:14s} | {rep_lbl:8s}] 3-way acc={100*acc:.1f}% | "
                f"R0 MRE BD={param_res['BD']['R_0']['mre']:.3f}, "
                f"BDEI={param_res['BDEI']['R_0']['mre']:.3f}, "
                f"BDSS={param_res['BDSS']['R_0']['mre']:.3f}",
                flush=True,
            )
        out["scenarios"][sname] = scen

    out["elapsed_s"] = float(time.perf_counter() - t0)
    out_path = EXP_REPO_ROOT / "results" / "viral_inference_inversion" / "phylodeep_wrong_rho.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[PhyloDeep wrong-rho] Done in {out['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

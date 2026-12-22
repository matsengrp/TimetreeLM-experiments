#!/usr/bin/env python3
"""Evaluate live PhyloDeep (CNN-CBLV & FFNN-SS) softmax probabilities on Option 2 OOD + Zurich trees.

Reads ood_eval_trees.json produced by run_ood_typicality.py (identical trees and sampling_probas),
also loads published Fig_3 Supp_Table_5 in-distribution model-selection probabilities, and computes:
  - Predicted class breakdown & max-class confidence per OOD group (silent overconfidence!)
  - OOD detection AUROC using PhyloDeep's (1 - max_prob) and softmax entropy vs. TimetreeLM.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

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

from benchmarks.phylodeep_bridge import (
    load_fig3_benchmark,
    run_live_phylodeep_batch,
)


def _auroc(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    u, _ = stats.mannwhitneyu(ood_scores, in_scores, alternative="greater")
    return float(u / (len(in_scores) * len(ood_scores)))


def _entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def main() -> None:
    t0 = time.perf_counter()
    res_dir = EXP_REPO_ROOT / "results" / "viral_ood_typicality"
    ood_trees_path = res_dir / "ood_eval_trees.json"
    ood_trees = json.loads(ood_trees_path.read_text())

    # Include Fig_3 in-distribution trees through the exact same live evaluator for apples-to-apples
    fig3 = load_fig3_benchmark()
    id_nwks: list[str] = []
    id_sp: list[float] = []
    for m in ("BD", "BDEI", "BDSS"):
        id_nwks.extend(fig3[m]["newicks"])
        id_sp.extend(fig3[m]["target"]["sampling_proba"].to_numpy(dtype=np.float64).tolist())

    all_groups: dict[str, dict[str, Any]] = {
        "in_dist_fig3": {"newicks": id_nwks, "sampling_probas": id_sp},
        **ood_trees,
    }

    rep_map = {"CNN_FULL_TREE": "CNN_CBLV", "FFNN_SUMSTATS": "FFNN_SS"}
    out: dict[str, Any] = {"groups": {}, "ood_auroc": {}}

    for gname, gdata in all_groups.items():
        print(f"[PhyloDeep OOD] Scoring {gname} ({len(gdata['newicks'])} trees)...", flush=True)
        res = run_live_phylodeep_batch(
            gdata["newicks"],
            gdata["sampling_probas"],
            param_models=(),  # only need 3-way model selection probabilities!
        )
        g_entry: dict[str, Any] = {}
        for rep_raw, rep_lbl in rep_map.items():
            ms = res["model_selection"][rep_raw]
            cols = [c.replace("Probability_", "") for c in ms["columns"]]
            probs = np.asarray(ms["probs"], dtype=np.float64)
            max_p = np.max(probs, axis=-1)
            ent = _entropy(probs)
            preds = [cols[int(np.argmax(row))] for row in probs]
            counts = {c: int(sum(p == c for p in preds)) for c in ("BD", "BDEI", "BDSS")}
            g_entry[rep_lbl] = {
                "columns": cols,
                "probs": probs.tolist(),
                "pred_counts": counts,
                "max_prob_median": float(np.median(max_p)),
                "max_prob_mean": float(np.mean(max_p)),
                "frac_conf_gt_90": float(np.mean(max_p > 0.90)),
                "frac_conf_gt_95": float(np.mean(max_p > 0.95)),
                "frac_conf_gt_99": float(np.mean(max_p > 0.99)),
                "entropy_median": float(np.median(ent)),
            }
            print(
                f"  [{gname:22s} | {rep_lbl:8s}] counts={counts} | "
                f"med_max_p={np.median(max_p):.4f}, >95%={100*np.mean(max_p>0.95):.1f}%, >99%={100*np.mean(max_p>0.99):.1f}%",
                flush=True,
            )
        out["groups"][gname] = g_entry

    # Compute OOD AUROC using uncertainty = (1 - max_prob) and entropy
    for rep_lbl in ("CNN_CBLV", "FFNN_SS"):
        id_probs = np.asarray(out["groups"]["in_dist_fig3"][rep_lbl]["probs"], dtype=np.float64)
        id_unc = 1.0 - np.max(id_probs, axis=-1)
        id_ent = _entropy(id_probs)
        out["ood_auroc"][rep_lbl] = {}
        all_o_unc = []
        all_o_ent = []
        for ood_name in ("ood_bd_skyline", "ood_relaxed_clock", "ood_semi_markov", "ood_heritable_fitness"):
            o_probs = np.asarray(out["groups"][ood_name][rep_lbl]["probs"], dtype=np.float64)
            o_unc = 1.0 - np.max(o_probs, axis=-1)
            o_ent = _entropy(o_probs)
            all_o_unc.append(o_unc)
            all_o_ent.append(o_ent)
            out["ood_auroc"][rep_lbl][ood_name] = {
                "one_minus_maxp_auroc": _auroc(id_unc, o_unc),
                "entropy_auroc": _auroc(id_ent, o_ent),
            }
        out["ood_auroc"][rep_lbl]["all_ood_pooled"] = {
            "one_minus_maxp_auroc": _auroc(id_unc, np.concatenate(all_o_unc)),
            "entropy_auroc": _auroc(id_ent, np.concatenate(all_o_ent)),
        }

    out["elapsed_s"] = float(time.perf_counter() - t0)
    out_path = res_dir / "phylodeep_ood_preds.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[PhyloDeep OOD] Done in {out['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

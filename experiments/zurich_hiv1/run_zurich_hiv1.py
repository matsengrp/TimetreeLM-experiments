#!/usr/bin/env python3
"""Empirical Zurich HIV-1 subtype B MSM transmission cluster (n=200, Voznica et al. 2022).

Evaluates frozen 5-member viral TimetreeLM ensembles (BD, BDEI, BDSS) using the exact
same unified fp32 adaptive-log-tau + Sobol box-refinement integrator as Track B
(farmrats2 benchmarks/viral_adaptive_inference.py), across:
  1. Primary de-rounded (+-0.005 yr uniform tip jitter, 5 replicates), rho=0.25, tau in [1, 20] yr
  2. Training-box cap check: de-rounded (5 reps), rho=0.25, tau in [1, 10] yr
  3. Sampling-fraction sensitivity: de-rounded (1 rep), rho in {0.20, 0.30}, tau in [1, 20] yr
  4. Raw unjittered diagnostic: raw Zurich.trees (18 exact ~1e-9 yr rounded-date tip ties intact)

Outputs JSON summary to results/zurich_hiv1/zurich_hiv1_summary.json.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
EXP_REPO_ROOT = EXP_DIR.parents[1]
FARMRATS2_ROOT = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
for _p in (str(FARMRATS2_ROOT / "src"), str(FARMRATS2_ROOT)):
    if _p not in sys.path:
        sys.path.append(_p)

from benchmarks.phylodeep_track_b import MODEL_NAMES
from benchmarks.refine_viral_track_b import load_viral_joint_model
from benchmarks.viral_adaptive_inference import (
    DEFAULT_STAGE_COUNTS,
    NeuralViralGroupEvaluator,
    refine_viral_group_posterior,
)
from timetreelm.timetree import Timetree, newick_to_timetree, parse_newick
from timetreelm.training import resolve_device


def load_zurich_timetree(
    tree_path: Path, *, jitter_halfwidth: float = 0.0, seed: int = 0
) -> tuple[Timetree, int]:
    """Load Zurich.trees with optional uniform +-jitter_halfwidth yr tip-date de-rounding."""
    raw_nwk = tree_path.read_text().strip()
    if jitter_halfwidth <= 0.0:
        tt = newick_to_timetree(raw_nwk, include_root_stem=True, rng=np.random.default_rng(seed))
        n_near_zero = int(np.sum(tt.waiting_times <= 1e-8))
        return tt, n_near_zero

    rng = np.random.default_rng(seed)
    root = parse_newick(raw_nwk)

    def _jitter_leaves(node) -> None:
        if node.is_leaf:
            delta = float(rng.uniform(-jitter_halfwidth, jitter_halfwidth))
            node.dist = max(1e-6, float(node.dist) + delta)
        else:
            for ch in node.children:
                _jitter_leaves(ch)

    _jitter_leaves(root)
    # Re-serialize cleanly to preserve exact tree structure and pass through newick_to_timetree.
    from timetreelm.phylodynamics import tree_to_newick

    nwk_j = tree_to_newick(root, include_root_stem=True)
    tt = newick_to_timetree(nwk_j, include_root_stem=True, rng=np.random.default_rng(seed + 1000))
    n_near_zero = int(np.sum(tt.waiting_times <= 1e-8))
    return tt, n_near_zero


def _aggregate_replicates(reps: list[dict[str, Any]]) -> dict[str, Any]:
    """Average log-evidences and posterior summaries across jitter replicates."""
    out: dict[str, Any] = {
        "n_replicates": len(reps),
        "log_evidence": float(np.mean([r["log_evidence"] for r in reps])),
        "log_evidence_sd": float(np.std([r["log_evidence"] for r in reps])),
        "min_ess": float(min(r["ess"] for r in reps)),
        "max_wall_mass": float(max(r["wall_mass"] for r in reps)),
        "param_names": reps[0]["param_names"],
    }
    for key in ("mean", "median", "ci_05", "ci_95", "ci_025", "ci_975"):
        arr = np.array([r[key] for r in reps], dtype=np.float64)
        out[key] = arr.mean(axis=0).tolist()
    if "incubation_period" in reps[0]:
        out["incubation_period"] = {
            k: float(np.mean([r["incubation_period"][k] for r in reps]))
            for k in ("mean", "median", "ci_05", "ci_95", "ci_025", "ci_975")
        }
    out["replicates"] = reps
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Empirical Zurich HIV-1 evaluation (#2 unified integrator).")
    parser.add_argument("--tree", type=Path, default=EXP_DIR / "Zurich.trees")
    parser.add_argument(
        "--track-a-dir",
        type=Path,
        default=FARMRATS2_ROOT / "results" / "phylodeep_track_a_sable",
    )
    parser.add_argument(
        "--track-b-dir",
        type=Path,
        default=FARMRATS2_ROOT / "results" / "phylodeep_track_b_sable_shared30k",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=EXP_REPO_ROOT / "results" / "zurich_hiv1" / "zurich_hiv1_summary.json",
    )
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--tau-coarse", type=int, default=16)
    parser.add_argument("--tau-grid", type=int, default=16)
    parser.add_argument("--log-drop", type=float, default=15.0)
    args = parser.parse_args()

    device = resolve_device(None)
    print(f"[Zurich HIV-1] Using device={device}, tree={args.tree}", flush=True)
    t0 = time.perf_counter()

    joint_models = {
        m: load_viral_joint_model(
            m, args.track_a_dir, args.track_b_dir, n_ensemble=args.n_ensemble, device=device
        )
        for m in MODEL_NAMES
    }

    configs = [
        ("jittered_tau20_rho025", 0.25, (1.0, 20.0), 0.005, 5),
        ("jittered_tau10_rho025", 0.25, (1.0, 10.0), 0.005, 5),
        ("raw_tau20_rho025", 0.25, (1.0, 20.0), 0.0, 1),
        ("jittered_tau20_rho020", 0.20, (1.0, 20.0), 0.005, 1),
        ("jittered_tau20_rho030", 0.30, (1.0, 20.0), 0.005, 1),
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "integrator": {
            "method": "pooled_adaptive_log_tau_and_fp32_sobol_box_refinement",
            "precision": "float32",
            "tau_coarse": args.tau_coarse,
            "tau_grid": args.tau_grid,
            "log_drop": args.log_drop,
        },
        "configs": {},
    }

    for cname, rho, tau_bounds, jitter_hw, n_rep in configs:
        t_c = time.perf_counter()
        tts = [
            load_zurich_timetree(args.tree, jitter_halfwidth=jitter_hw, seed=100 + r)
            for r in range(n_rep)
        ]
        n_zero = [nz for _, nz in tts]
        timed_by_m: dict[str, Any] = {}
        shape_by_m: dict[str, Any] = {}

        for m_idx, m in enumerate(MODEL_NAMES):
            sc = DEFAULT_STAGE_COUNTS["single"][m]
            t_reps, s_reps = [], []
            for r_idx, (tt, _) in enumerate(tts):
                ev = NeuralViralGroupEvaluator(
                    joint_models[m], [tt], np.array([rho], dtype=np.float64), amp=False
                )
                r_timed = refine_viral_group_posterior(
                    m,
                    functools.partial(ev.evaluate_adaptive_tau, tau_bounds=tau_bounds),
                    stage_counts=sc,
                    stage_tau_schedule=((24, 12), (16, 12), (args.tau_coarse, args.tau_grid)),
                    log_drop=args.log_drop,
                    seed=5000 + 100 * m_idx + r_idx,
                    shape_only=False,
                    tau_bounds=tau_bounds,
                )
                r_shape = refine_viral_group_posterior(
                    m,
                    lambda pts, _ev=ev: {"shape_ll": _ev.eval_shape(pts)},
                    stage_counts=sc,
                    log_drop=args.log_drop,
                    seed=6000 + 100 * m_idx + r_idx,
                    shape_only=True,
                )
                t_reps.append(r_timed)
                s_reps.append(r_shape)
            timed_by_m[m] = _aggregate_replicates(t_reps)
            shape_by_m[m] = _aggregate_replicates(s_reps)

        t_bf_bd = timed_by_m["BDSS"]["log_evidence"] - timed_by_m["BD"]["log_evidence"]
        t_bf_bdei = timed_by_m["BDSS"]["log_evidence"] - timed_by_m["BDEI"]["log_evidence"]
        s_bf_bd = shape_by_m["BDSS"]["log_evidence"] - shape_by_m["BD"]["log_evidence"]
        s_bf_bdei = shape_by_m["BDSS"]["log_evidence"] - shape_by_m["BDEI"]["log_evidence"]

        cfg_entry = {
            "rho": rho,
            "tau_bounds_yr": list(tau_bounds),
            "jitter_halfwidth_yr": jitter_hw,
            "n_replicates": n_rep,
            "n_near_zero_waiting_times": n_zero,
            "timed_logBF_BDSS_vs_BD": float(t_bf_bd),
            "timed_logBF_BDSS_vs_BDEI": float(t_bf_bdei),
            "shape_logBF_BDSS_vs_BD": float(s_bf_bd),
            "shape_logBF_BDSS_vs_BDEI": float(s_bf_bdei),
            "timed": timed_by_m,
            "shape": shape_by_m,
            "elapsed_s": float(time.perf_counter() - t_c),
        }
        summary["configs"][cname] = cfg_entry
        args.out.write_text(json.dumps(summary, indent=2))

        bdss_t = timed_by_m["BDSS"]
        print(
            f"  [{cname:22s}] timed logBF(BDSS/BD)={t_bf_bd:+.2f}, (BDSS/BDEI)={t_bf_bdei:+.2f} | "
            f"shape logBF=({s_bf_bd:+.2f}, {s_bf_bdei:+.2f}) | "
            f"BDSS R0={bdss_t['median'][0]:.2f}[{bdss_t['ci_025'][0]:.2f},{bdss_t['ci_975'][0]:.2f}], "
            f"tau={bdss_t['median'][1]:.2f}[{bdss_t['ci_025'][1]:.2f},{bdss_t['ci_975'][1]:.2f}] "
            f"(minESS={bdss_t['min_ess']:.0f}, maxWM={bdss_t['max_wall_mass']:.4f}) | {cfg_entry['elapsed_s']:.1f}s",
            flush=True,
        )

    summary["total_elapsed_s"] = float(time.perf_counter() - t0)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n[Zurich HIV-1] Complete in {summary['total_elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

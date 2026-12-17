#!/usr/bin/env python3
"""Finish remaining Multi-K Student-t5 AIS calibration cells ONLY:
  - BDEI K=20 (warm-started from coarse K=1 -> K=5 -> K=20)
  - BDSS K=1, K=5, K=20
Writes JSON incrementally after EVERY (model, K) cell so nothing is ever lost.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch

torch.set_num_threads(4)

EXP_DIR = Path(__file__).resolve().parent
EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = EXP_REPO_ROOT / "results" / "zurich_and_ais_calibration"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXP_DIR))
from run_zurich_and_calibration_ais import (
    FREE_NAMES,
    TRACK_A_DIR,
    calibrate_tempering_logo_is,
    eval_viral_joint_fp32,
    fit_and_sample_truncated_t,
    get_free_bounds,
    load_viral_ensembles,
    sobol_in_box,
)
from timetreelm.timetree import newick_to_timetree

OUT_JSON = RESULTS_DIR / "remaining_bdei_bdss_ais_fp32.json"


def run_model_ais(
    model,
    m: str,
    m_idx: int,
    groups: list[dict],
    device: torch.device,
    beta_grid: np.ndarray,
    k_list: tuple[int, ...],
    out_store: dict[str, Any],
) -> None:
    t0 = time.perf_counter()
    g_list = [g for g in groups if g["model"] == m]
    n_g = len(g_list)
    bounds = get_free_bounds(m, tau_hi=10.0)
    lo0 = np.array([b[0] for b in bounds], dtype=np.float64)
    hi0 = np.array([b[1] for b in bounds], dtype=np.float64)
    pnames = FREE_NAMES[m]
    truth = np.array([[g["params"][p] for p in pnames] for g in g_list], dtype=np.float64)

    tts_by_g = [
        [newick_to_timetree(nwk, include_root_stem=True) for nwk in g["newicks"]]
        for g in g_list
    ]
    sp_by_g = [float(g["params"]["sampling_proba"]) for g in g_list]

    # Fast coarse locator on K=1
    n_coarse = 1024 if m == "BDEI" else 1536
    pts_coarse = sobol_in_box(lo0, hi0, n_coarse, seed=3000 + m_idx)
    prev_pts: list[np.ndarray] = []
    prev_iw: list[np.ndarray] = []
    for g_i in range(n_g):
        s0, t0_ll = eval_viral_joint_fp32(model, m, [tts_by_g[g_i][0]], pts_coarse, sp_by_g[g_i], device)
        prev_pts.append(pts_coarse)
        prev_iw.append((s0 + t0_ll)[0])

    out_store.setdefault(m, {"param_names": pnames, "by_K": {}})

    # Always step K=1 -> K=5 -> K=20 so K=20 is tightly warm-started (using lightweight 256-pt warm-start when skipping reporting)
    for k_val in (1, 5, 20):
        do_report = k_val in k_list
        n_stage1 = 160 if k_val > 1 else (384 if do_report else 256)
        n_stage2 = 256 if (k_val == 20 and do_report) else (512 if do_report else 0)

        ais_pts_list: list[np.ndarray] = []
        ais_ll_list: list[np.ndarray] = []
        ais_lq_list: list[np.ndarray] = []

        for g_i in range(n_g):
            infl = 1.6 if k_val == 1 else 1.4
            pts_1, lq_1 = fit_and_sample_truncated_t(
                prev_pts[g_i], prev_iw[g_i], lo0, hi0,
                n_samples=n_stage1,
                seed=4000 + 100 * m_idx + 10 * k_val + g_i,
                inflate=infl,
            )
            s_1, t_1 = eval_viral_joint_fp32(
                model, m, tts_by_g[g_i][:k_val], pts_1, sp_by_g[g_i], device
            )
            tot_1 = (s_1 + t_1).sum(axis=0)
            if k_val > 1 and n_stage2 > 0:
                pts_2, lq_2 = fit_and_sample_truncated_t(
                    pts_1, tot_1 - lq_1, lo0, hi0,
                    n_samples=n_stage2,
                    seed=5000 + 100 * m_idx + 10 * k_val + g_i,
                    inflate=1.35,
                )
                s_2, t_2 = eval_viral_joint_fp32(
                    model, m, tts_by_g[g_i][:k_val], pts_2, sp_by_g[g_i], device
                )
                tot_2 = (s_2 + t_2).sum(axis=0)
                pts_f, ll_f, lq_f = pts_2, tot_2, lq_2
            else:
                pts_f, ll_f, lq_f = pts_1, tot_1, lq_1

            ais_pts_list.append(pts_f)
            ais_ll_list.append(ll_f)
            ais_lq_list.append(lq_f)

        prev_pts = ais_pts_list
        prev_iw = [ll - lq for ll, lq in zip(ais_ll_list, ais_lq_list)]

        if do_report:
            cal_timed = calibrate_tempering_logo_is(ais_pts_list, ais_ll_list, ais_lq_list, truth, beta_grid)
            out_store[m]["by_K"][f"K={k_val}"] = {"timed": cal_timed}
            OUT_JSON.write_text(json.dumps(out_store, indent=2))
            print(
                f"  [{m:4s} K={k_val:2d}] medESS={cal_timed['untempered_med_ess']:5.1f} (min {cal_timed['untempered_min_ess']:4.1f}) | "
                f"Untempered CI90={[round(100*x,1) for x in cal_timed['untempered_ci90']]} (avg {100*cal_timed['untempered_mean_ci90']:.1f}%) | "
                f"LOGO beta={cal_timed['logo_beta_mean']:.3f} -> CI90={[round(100*x,1) for x in cal_timed['logo_ci90']]} (avg {100*cal_timed['logo_mean_ci90']:.1f}%) | "
                f"UntMRE={[round(x,3) for x in cal_timed['untempered_mre']]}",
                flush=True,
            )
        else:
            print(f"  [{m:4s} K={k_val:2d}] warm-start done ({time.perf_counter()-t0:.0f}s elapsed)", flush=True)

    print(f"  [{m}] complete in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Finishing BDEI K=20 & BDSS K=1,5,20 Student-t5 AIS (fp32) on {device}", flush=True)
    models = load_viral_ensembles(device)
    with open(TRACK_A_DIR / "multi_k_data_g20_k20_s2803.pkl", "rb") as f:
        groups = pickle.load(f)

    beta_grid = np.geomspace(0.05, 1.0, 32)
    beta_grid[-1] = 1.0
    out_store: dict[str, Any] = {}

    # Run BDEI (warm-start K=1,5 quickly, report K=20) then BDSS (report K=1,5,20)
    run_model_ais(models["BDEI"], "BDEI", 1, groups, device, beta_grid, (20,), out_store)
    run_model_ais(models["BDSS"], "BDSS", 2, groups, device, beta_grid, (1, 5, 20), out_store)

    out_store["elapsed_total_s"] = time.perf_counter() - t_start
    OUT_JSON.write_text(json.dumps(out_store, indent=2))
    print(f"\nALL REMAINING CELLS DONE in {out_store['elapsed_total_s']:.1f}s -> {OUT_JSON}", flush=True)
    if torch.cuda.is_available():
        print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()

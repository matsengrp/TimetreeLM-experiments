#!/usr/bin/env python3
"""Two-layer mathematical verification of the Weibull-dwell Semi-Markov Speed-Heterogeneity BD model.

Verifies:
  1. Unit Test 1 (k_w = 1.0 Markovian ODE check):
     - Exact parity with Stadler BD when r_speeds = (1, 1) (to <= 1e-10).
     - Exact invariance of 2-state DOP853 ODE log-density along congruence curve C
       at r_speeds = (1, 6), q_0 = 0.50 (to <= 1e-11).
     - Non-zero log-likelihood sensitivity when perturbing q_0 off C.
  2. Unit Test 2 (k_w = 2.0 Semi-Markov Monte Carlo check):
     - 10,000 trees (n = 100) each at focal theta_0 (rho=0.25) and two shifted points
       along C (rho'=0.12 and rho'=0.50).
     - Two-sample KS tests on tree_height, root_stem, mean_waiting_time, mean_tip_age,
       colless_norm, cherry_frac, and top25_rank_parent (exact distributional invariance).
     - Strong non-neutrality vs. constant-rate BD (Colless imbalance & ranked-shape burstiness).
  3. Prior-box coverage & simulation throughput check across n in [200, 500].
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_REPO_ROOT = SCRIPT_DIR.parents[1]
TIMETREELM_ROOT = Path(
    os.environ.get(
        "TIMETREELM_ROOT",
        os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM")),
    )
)
sys.path.insert(0, str(TIMETREELM_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from timetreelm.phylodynamics import bd_unlabeled_timetree_log_density, simulate_bd
from weibull_speed_bd import (
    DEFAULT_K_WEIBULL,
    DEFAULT_Q0,
    DEFAULT_R_SPEEDS,
    FOCAL_R0,
    FOCAL_RHO,
    FOCAL_TAU,
    TRAIN_QTILDE_BOUNDS,
    TRAIN_R0_BOUNDS,
    TRAIN_RHO_BOUNDS,
    check_prior_box_coverage,
    congruent_point_from_rho,
    markov_speed_bd_unlabeled_log_density,
    simulate_weibull_speed_bd,
    tree_summary_stats,
)

OUT_PATH = (
    EXP_REPO_ROOT
    / "results"
    / "universality_identifiability_power"
    / "weibull_speed_bd_verification.json"
)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def top25_rank_parent(sim_tree) -> float:
    """Fraction of non-root events whose parent rank lies in the newest 25% of open slots."""
    seq = sim_tree.seq
    open_ranks = [0, 0]
    hits = 0
    total = 0
    for step in range(1, seq.m):
        p = seq.parents[step - 1]
        ev = seq.events[step - 1]
        k = len(open_ranks)
        if k >= 8:
            n_newer = sum(1 for r in open_ranks if r > p)
            if n_newer < 0.25 * k:
                hits += 1
            total += 1
        open_ranks.remove(p)
        if ev == 1:
            open_ranks.append(step)
            open_ranks.append(step)
    return float(hits) / float(max(total, 1))


def _sim_mc_chunk(args: tuple[str, float, float, float, float, int, int, int]) -> dict[str, list[float]]:
    mode, r0, tau, rho, q0, n_tips, count, seed = args
    rng = np.random.default_rng(seed)
    keys = [
        "tree_height",
        "root_stem",
        "mean_waiting_time",
        "mean_tip_age",
        "colless_norm",
        "cherry_frac",
        "top25_rank_parent",
        "n_trials",
    ]
    out: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(count):
        if mode == "bd":
            st = simulate_bd(r0, tau, rho, n_tips, rng=rng)
        else:
            st = simulate_weibull_speed_bd(
                r0,
                tau,
                rho,
                q0,
                n_tips,
                r_speeds=DEFAULT_R_SPEEDS,
                k_weibull=DEFAULT_K_WEIBULL,
                rng=rng,
            )
        stats = tree_summary_stats(st)
        for k in keys[:-2]:
            out[k].append(stats[k])
        out["top25_rank_parent"].append(top25_rank_parent(st))
        out["n_trials"].append(float(st.n_trials))
    return out


def run_parallel_mc(
    mode: str,
    r0: float,
    tau: float,
    rho: float,
    q0: float,
    n_tips: int,
    n_trees: int,
    seed: int,
    n_workers: int,
) -> dict[str, np.ndarray]:
    chunks = [n_trees // n_workers] * n_workers
    for i in range(n_trees % n_workers):
        chunks[i] += 1
    tasks = [
        (mode, r0, tau, rho, q0, n_tips, c, seed + 1009 * i)
        for i, c in enumerate(chunks)
        if c > 0
    ]
    merged: dict[str, list[float]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_sim_mc_chunk, tasks):
            for k, v in res.items():
                merged.setdefault(k, []).extend(v)
    return {k: np.asarray(v, dtype=np.float64) for k, v in merged.items()}


def main() -> None:
    t_start = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    rng = np.random.default_rng(202601)

    print("=== UNIT TEST 1: Exact 2-State DOP853 ODE (k_w = 1.0) ===", flush=True)
    max_err_stadler = 0.0
    for _ in range(10):
        st = simulate_bd(FOCAL_R0, FOCAL_TAU, FOCAL_RHO, 40, rng=rng)
        ll_st = bd_unlabeled_timetree_log_density(
            st.event_times,
            st.seq.events,
            lam=FOCAL_R0 / FOCAL_TAU,
            gamma=1.0 / FOCAL_TAU,
            sampling_proba=FOCAL_RHO,
            condition_on_n=True,
        )
        ll_ode = markov_speed_bd_unlabeled_log_density(
            st,
            r0=FOCAL_R0,
            infectious_period=FOCAL_TAU,
            sampling_proba=FOCAL_RHO,
            q_switch=DEFAULT_Q0,
            r_speeds=(1.0, 1.0),
            condition_on_n=True,
        )
        max_err_stadler = max(max_err_stadler, abs(ll_st - ll_ode))

    rho_pts = [0.05, 0.12, 0.25, 0.45, 0.65]
    max_cong_spread = 0.0
    q_perturb_diffs = []
    for _ in range(10):
        st = simulate_weibull_speed_bd(
            FOCAL_R0,
            FOCAL_TAU,
            FOCAL_RHO,
            DEFAULT_Q0,
            40,
            r_speeds=DEFAULT_R_SPEEDS,
            k_weibull=1.0,
            rng=rng,
        )
        lls = []
        for rp in rho_pts:
            r0_p, tau_p, rho_p, _ = congruent_point_from_rho(
                rp, FOCAL_R0, FOCAL_TAU, FOCAL_RHO, DEFAULT_Q0
            )
            lls.append(
                markov_speed_bd_unlabeled_log_density(
                    st,
                    r0=r0_p,
                    infectious_period=tau_p,
                    sampling_proba=rho_p,
                    q_switch=DEFAULT_Q0,
                    r_speeds=DEFAULT_R_SPEEDS,
                    condition_on_n=True,
                )
            )
        max_cong_spread = max(max_cong_spread, max(lls) - min(lls))
        ll_q2 = markov_speed_bd_unlabeled_log_density(
            st,
            r0=FOCAL_R0,
            infectious_period=FOCAL_TAU,
            sampling_proba=FOCAL_RHO,
            q_switch=2.0 * DEFAULT_Q0,
            r_speeds=DEFAULT_R_SPEEDS,
            condition_on_n=True,
        )
        q_perturb_diffs.append(abs(ll_q2 - lls[2]))

    print(f"  Max |LL_ODE - LL_Stadler| (r=(1,1), 10 trees):   {max_err_stadler:.3e}", flush=True)
    print(f"  Max spread along C (k_w=1, r=(1,6), 10x5 pts):   {max_cong_spread:.3e}", flush=True)
    print(f"  Mean |Delta LL| for 2x q0 shift (off-curve):     {np.mean(q_perturb_diffs):.3f} nats", flush=True)
    assert max_err_stadler < 1e-10, f"Stadler ODE parity failed: {max_err_stadler}"
    assert max_cong_spread < 1e-10, f"Markov ODE congruence failed: {max_cong_spread}"

    print("\n=== UNIT TEST 2: Semi-Markov Monte Carlo Congruence & Non-Neutrality (k_w = 2.0) ===", flush=True)
    n_mc = 10_000
    n_tips_mc = 100
    t0 = time.perf_counter()
    pts_mc = {
        "base_rho025": congruent_point_from_rho(0.25, FOCAL_R0, FOCAL_TAU, FOCAL_RHO, DEFAULT_Q0),
        "shift_rho012": congruent_point_from_rho(0.12, FOCAL_R0, FOCAL_TAU, FOCAL_RHO, DEFAULT_Q0),
        "shift_rho050": congruent_point_from_rho(0.50, FOCAL_R0, FOCAL_TAU, FOCAL_RHO, DEFAULT_Q0),
    }
    mc_data: dict[str, dict[str, np.ndarray]] = {}
    for idx, (label, (r0_p, tau_p, rho_p, qt_p)) in enumerate(pts_mc.items()):
        ts = time.perf_counter()
        mc_data[label] = run_parallel_mc(
            "weibull",
            r0_p,
            tau_p,
            rho_p,
            DEFAULT_Q0,
            n_tips_mc,
            n_mc,
            seed=100_000 + 10_000 * idx,
            n_workers=n_workers,
        )
        print(
            f"  Simulated {n_mc} trees for {label} "
            f"(R0={r0_p:.3f}, tau={tau_p:.3f}, rho={rho_p:.2f}, qt={qt_p:.3f}) in {time.perf_counter() - ts:.1f}s",
            flush=True,
        )

    bd_mc = run_parallel_mc(
        "bd", FOCAL_R0, FOCAL_TAU, FOCAL_RHO, DEFAULT_Q0, n_tips_mc, 5_000, seed=500_000, n_workers=n_workers
    )
    print(f"  Simulated 5,000 neutral BD trees in {time.perf_counter() - t0:.1f}s total", flush=True)

    stat_keys = [
        "tree_height",
        "root_stem",
        "mean_waiting_time",
        "mean_tip_age",
        "colless_norm",
        "cherry_frac",
        "top25_rank_parent",
    ]
    ks_results: dict[str, dict[str, dict[str, float]]] = {}
    for comp in ("shift_rho012", "shift_rho050"):
        ks_results[comp] = {}
        print(f"\n  KS tests: base_rho025 vs {comp} (N={n_mc} each, n={n_tips_mc}):", flush=True)
        for k in stat_keys:
            a = mc_data["base_rho025"][k]
            b = mc_data[comp][k]
            ks = ks_2samp(a, b)
            ks_results[comp][k] = {
                "base_mean": float(a.mean()),
                "comp_mean": float(b.mean()),
                "ks_stat": float(ks.statistic),
                "p_value": float(ks.pvalue),
            }
            print(
                f"    {k:18s}: base={a.mean():.5f}, comp={b.mean():.5f} | KS={ks.statistic:.4f}, p={ks.pvalue:.4f}",
                flush=True,
            )

    # Non-neutrality vs constant-rate BD
    non_neutral: dict[str, dict[str, float]] = {}
    print(f"\n  Non-neutrality vs constant-rate BD (n={n_tips_mc}):", flush=True)
    for k in ("colless_norm", "cherry_frac", "top25_rank_parent"):
        a = mc_data["base_rho025"][k]
        b = bd_mc[k]
        ks = ks_2samp(a, b)
        cohen_d = float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var())))
        non_neutral[k] = {
            "weibull_mean": float(a.mean()),
            "weibull_sd": float(a.std()),
            "bd_mean": float(b.mean()),
            "bd_sd": float(b.std()),
            "cohen_d": cohen_d,
            "ks_stat": float(ks.statistic),
            "p_value": float(ks.pvalue),
        }
        print(
            f"    {k:18s}: Weibull={a.mean():.4f}+/-{a.std():.4f} vs BD={b.mean():.4f}+/-{b.std():.4f} "
            f"| d={cohen_d:+.3f}, KS={ks.statistic:.4f}, p={ks.pvalue:.2e}",
            flush=True,
        )

    print("\n=== UNIT TEST 3: Prior-Box Coverage & Training Simulation Health ===", flush=True)
    cov = check_prior_box_coverage()
    print(json.dumps(cov, indent=2), flush=True)
    assert cov["curve_strictly_inside_train_box_and_tau_grid"]
    assert cov["profile_grid_strictly_inside_train_box"]

    # Benchmark 200 random training-box draws at unit timescale tau=1, n in [200, 500]
    t_bench = time.perf_counter()
    n_bench = 200
    n_fail = 0
    trials_list = []
    for _ in range(n_bench):
        n_t = int(rng.integers(200, 501))
        r0_t = float(rng.uniform(*TRAIN_R0_BOUNDS))
        rho_t = float(rng.uniform(*TRAIN_RHO_BOUNDS))
        qt_t = float(rng.uniform(*TRAIN_QTILDE_BOUNDS))
        try:
            st = simulate_weibull_speed_bd(
                r0_t,
                1.0,
                rho_t,
                qt_t,
                n_t,
                r_speeds=DEFAULT_R_SPEEDS,
                k_weibull=DEFAULT_K_WEIBULL,
                rng=rng,
            )
            trials_list.append(st.n_trials)
        except RuntimeError:
            n_fail += 1
    dt_bench = time.perf_counter() - t_bench
    health = {
        "n_bench": n_bench,
        "n_success": n_bench - n_fail,
        "n_fail": n_fail,
        "success_rate": float(n_bench - n_fail) / float(n_bench),
        "median_trials": float(np.median(trials_list)),
        "p95_trials": float(np.percentile(trials_list, 95)),
        "max_trials": int(np.max(trials_list)),
        "elapsed_s": dt_bench,
        "trees_per_sec_single_core": float(n_bench - n_fail) / dt_bench,
    }
    print(f"  Training-box health (n in [200,500], 1 core): {json.dumps(health, indent=2)}", flush=True)

    summary: dict[str, Any] = {
        "model": {
            "name": "Weibull-dwell Semi-Markov Constant-R0 Anagenetic Speed-Heterogeneity Viral BD",
            "r_speeds": list(DEFAULT_R_SPEEDS),
            "k_weibull": DEFAULT_K_WEIBULL,
            "q0_calendar": DEFAULT_Q0,
            "eta_dwell_calendar": 1.0 / DEFAULT_Q0,
            "focal_theta": {"R0": FOCAL_R0, "tau": FOCAL_TAU, "rho": FOCAL_RHO, "q_tilde": DEFAULT_Q0 * FOCAL_TAU},
        },
        "unit_test_1_markov_ode": {
            "n_trees": 10,
            "n_tips": 40,
            "max_abs_err_vs_stadler_r11": max_err_stadler,
            "max_spread_along_C_r16": max_cong_spread,
            "mean_abs_delta_ll_2x_q0": float(np.mean(q_perturb_diffs)),
        },
        "unit_test_2_semimarkov_mc": {
            "n_trees_per_point": n_mc,
            "n_tips": n_tips_mc,
            "points": {k: list(v) for k, v in pts_mc.items()},
            "ks_invariance": ks_results,
            "non_neutrality_vs_bd": non_neutral,
        },
        "unit_test_3_prior_box_and_health": {
            "coverage": cov,
            "sim_health": health,
        },
        "total_elapsed_s": time.perf_counter() - t_start,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved verification summary -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

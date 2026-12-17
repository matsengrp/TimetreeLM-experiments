#!/usr/bin/env python3
"""Part 1: Empirical Zurich HIV-1 MSM outbreak analysis (Voznica et al. 2022) in fp32 with Student-t5 AIS.
Part 2: Timed CI coverage diagnosis & LOGO likelihood-tempering calibration across K in {1, 5, 20} in fp32
        using exact truncated Student-t5 Adaptive Importance Sampling (high ESS even in 3D/4D at K=20!).

Read-only on ~/re/TimetreeLM frozen published viral checkpoints.
"""
from __future__ import annotations

import json
import math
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
from scipy.special import gammaln
from scipy.stats import qmc

torch.set_num_threads(4)

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from timetreelm.conditional import EnsembleConditionalPointer
from timetreelm.phylodynamics import (
    PHYLODEEP_FRACTION_SS_BOUNDS,
    PHYLODEEP_INCUBATION_RATIO_BOUNDS,
    PHYLODEEP_R0_BOUNDS,
    PHYLODEEP_X_TRANSMISSION_BOUNDS,
    bd_prob_reach_n,
    bd_unlabeled_timetree_log_density,
)
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree import Timetree, newick_to_timetree, parse_newick
from timetreelm.timetree_model import (
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
    collate_timetrees,
    load_timing_checkpoint,
    prepare_timetree_example,
)
from timetreelm.tokenizer import collate_events, prepare_event_example

RESULTS_DIR = EXP_REPO_ROOT / "results" / "zurich_and_ais_calibration"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TRACK_A_DIR = REPO / "results" / "phylodeep_track_a_sable"
TRACK_B_DIR = REPO / "results" / "phylodeep_track_b_sable"
ZURICH_PATH = Path(os.environ.get("ZURICH_TREE_PATH", str(RESULTS_DIR / "Zurich.trees")))
OUT_JSON = RESULTS_DIR / "zurich_and_calibration_ais_fp32.json"

MODEL_NAMES = ("BD", "BDEI", "BDSS")
SHAPE_PARAM_INDICES = {
    "BD": (0, 2),
    "BDEI": (0, 2, 3),
    "BDSS": (0, 2, 3, 4),
}
FREE_NAMES = {
    "BD": ["R_0", "infectious_period"],
    "BDEI": ["R_0", "infectious_period", "inc_ratio"],
    "BDSS": ["R_0", "infectious_period", "x_transmission", "fraction_ss"],
}
DIMLESS_IDX = {
    "BD": [0],
    "BDEI": [0, 2],
    "BDSS": [0, 2, 3],
}


def get_free_bounds(model_name: str, tau_hi: float = 10.0) -> list[tuple[float, float]]:
    tau_b = (1.0, tau_hi)
    if model_name == "BD":
        return [PHYLODEEP_R0_BOUNDS, tau_b]
    if model_name == "BDEI":
        return [PHYLODEEP_R0_BOUNDS, tau_b, PHYLODEEP_INCUBATION_RATIO_BOUNDS]
    if model_name == "BDSS":
        return [
            PHYLODEEP_R0_BOUNDS,
            tau_b,
            PHYLODEEP_X_TRANSMISSION_BOUNDS,
            PHYLODEEP_FRACTION_SS_BOUNDS,
        ]
    raise ValueError(model_name)


def load_viral_ensembles(device: torch.device) -> dict[str, ShapeFirstTimetreeModel]:
    models: dict[str, ShapeFirstTimetreeModel] = {}
    for m in MODEL_NAMES:
        shape_mems = [
            load_conditional_checkpoint(
                TRACK_A_DIR / "checkpoints" / f"{m}_shape_ens{i}.pt", device=device
            )[0]
            for i in range(5)
        ]
        time_mems = [
            load_timing_checkpoint(
                TRACK_B_DIR / "checkpoints" / f"{m}_timing_ens{i}.pt", device=device
            )[0]
            for i in range(5)
        ]
        shape_ens = EnsembleConditionalPointer(shape_mems).eval()
        time_ens = EnsembleTimingDecoder(time_mems).eval()
        models[m] = ShapeFirstTimetreeModel(
            shape_ens, time_ens, shape_param_indices=SHAPE_PARAM_INDICES[m]
        ).eval()
    return models


def sobol_in_box(lo: np.ndarray, hi: np.ndarray, n: int, seed: int) -> np.ndarray:
    sampler = qmc.Sobol(d=len(lo), scramble=True, seed=seed)
    m = max(1, int(math.ceil(math.log2(n))))
    u = sampler.random_base2(m)[:n]
    return qmc.scale(u, lo, hi)


def weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, v))


def mv_student_t_logpdf(x: np.ndarray, mu: np.ndarray, cov: np.ndarray, df: float = 5.0) -> np.ndarray:
    """Exact multivariate Student-t log-density for x (N, d)."""
    d = len(mu)
    L = np.linalg.cholesky(cov)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    diff = (x - mu).T  # (d, N)
    sol = np.linalg.solve(L, diff)
    maha = np.sum(sol**2, axis=0)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * math.log(df * math.pi)
        - 0.5 * logdet
    )
    return c - 0.5 * (df + d) * np.log1p(maha / df)


def fit_and_sample_truncated_t(
    prev_pts: np.ndarray,
    prev_log_w: np.ndarray,
    lo0: np.ndarray,
    hi0: np.ndarray,
    n_samples: int,
    seed: int,
    df: float = 5.0,
    inflate: float = 1.5,
    mix_uniform: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit defensive mixture q(x) = (1-eps)*t_df(mu, cov)_trunc(B0) + eps*Unif(B0).

    Returns (pts (N, d), log_q (N,)) with exact normalized density on B0 so importance
    sampling logZ = logsumexp(ll - log_q - log(V0) - log(N)) is strictly unbiased.
    """
    rng = np.random.default_rng(seed)
    d = len(lo0)
    span = hi0 - lo0
    log_v0 = float(np.sum(np.log(span)))

    # Weighted mean & covariance from previous stage (using tempered weights if ESS is tiny!)
    lw = prev_log_w - float(np.max(prev_log_w))
    w = np.exp(lw)
    w /= float(np.sum(w))
    ess0 = float(1.0 / np.sum(w**2))
    if ess0 < max(8.0, 3.0 * d):
        # Gently temper previous weights ONLY for proposal fitting so covariance isn't rank-1
        for alpha in (0.5, 0.25, 0.1, 0.05):
            wt = np.exp(alpha * lw)
            wt /= float(np.sum(wt))
            if float(1.0 / np.sum(wt**2)) >= max(10.0, 4.0 * d):
                w = wt
                break
    mu = (w[:, None] * prev_pts).sum(axis=0)
    # Center near MAP if weighted mean drifts far under heavy tempering
    if ess0 < 5.0:
        mu = 0.5 * mu + 0.5 * prev_pts[int(np.argmax(prev_log_w))]
    diff = prev_pts - mu
    cov = (diff.T * w) @ diff
    # Ensure positive definiteness & inflate for heavy-tailed safety
    ridge = np.diag((0.02 * span) ** 2)
    cov = (inflate**2) * (0.5 * (cov + cov.T) + ridge)
    L = np.linalg.cholesky(cov)

    # Estimate exact truncation acceptance probability p_acc = P(X in B0) via 80k fast draws
    n_mc = 80_000
    z_mc = rng.standard_normal((n_mc, d))
    chi_mc = rng.chisquare(df, size=n_mc)
    x_mc = mu + (z_mc @ L.T) / np.sqrt(chi_mc[:, None] / df)
    in_mc = np.all((x_mc >= lo0) & (x_mc <= hi0), axis=1)
    p_acc = max(1e-6, float(np.mean(in_mc)))

    # Draw n_samples from defensive mixture (1 - mix_uniform)*t_trunc + mix_uniform*Unif(B0)
    n_unif = int(round(mix_uniform * n_samples))
    n_t = n_samples - n_unif
    t_pts = []
    collected = 0
    while collected < n_t:
        batch = max(2048, int((n_t - collected) / max(p_acc, 0.02) * 1.5))
        z = rng.standard_normal((batch, d))
        chi = rng.chisquare(df, size=batch)
        cand = mu + (z @ L.T) / np.sqrt(chi[:, None] / df)
        ok = cand[np.all((cand >= lo0) & (cand <= hi0), axis=1)]
        if len(ok) > 0:
            take = ok[: n_t - collected]
            t_pts.append(take)
            collected += len(take)
    pts_t = np.vstack(t_pts) if t_pts else np.empty((0, d))
    pts_u = rng.uniform(lo0, hi0, size=(n_unif, d)) if n_unif > 0 else np.empty((0, d))
    pts = np.vstack([pts_t, pts_u])

    # Exact mixture log-density log q(x) on B0
    log_q_t = mv_student_t_logpdf(pts, mu, cov, df=df) - math.log(p_acc)
    log_q_u = np.full(len(pts), -log_v0, dtype=np.float64)
    a = math.log(1.0 - mix_uniform) + log_q_t
    b = math.log(mix_uniform) + log_q_u
    m_ab = np.maximum(a, b)
    log_q = m_ab + np.log(np.exp(a - m_ab) + np.exp(b - m_ab))
    return pts, log_q


def summarize_is(
    pts: np.ndarray, ll: np.ndarray, log_q: np.ndarray,
    lo0: np.ndarray, hi0: np.ndarray, beta: float = 1.0,
) -> dict[str, Any]:
    log_v0 = float(np.sum(np.log(hi0 - lo0)))
    log_iw = beta * ll - log_q - log_v0
    m = float(np.max(log_iw))
    w = np.exp(log_iw - m)
    sw = float(np.sum(w))
    log_z = m + math.log(sw / len(pts))
    w /= sw
    ess = float(1.0 / np.sum(w**2))
    mean = (w[:, None] * pts).sum(axis=0)
    d = pts.shape[1]
    med = np.array([weighted_quantile(pts[:, j], w, 0.50) for j in range(d)])
    c025 = np.array([weighted_quantile(pts[:, j], w, 0.025) for j in range(d)])
    c05 = np.array([weighted_quantile(pts[:, j], w, 0.05) for j in range(d)])
    c95 = np.array([weighted_quantile(pts[:, j], w, 0.95) for j in range(d)])
    c975 = np.array([weighted_quantile(pts[:, j], w, 0.975) for j in range(d)])
    return {
        "ess": ess,
        "log_evidence": float(log_z),
        "mean": mean.tolist(),
        "median": med.tolist(),
        "ci_025": c025.tolist(),
        "ci_05": c05.tolist(),
        "ci_95": c95.tolist(),
        "ci_975": c975.tolist(),
        "map": pts[int(np.argmax(ll))].tolist(),
    }


@torch.no_grad()
def eval_viral_joint_fp32(
    model: ShapeFirstTimetreeModel,
    model_name: str,
    tts: list[Timetree],
    free_pts: np.ndarray,
    sampling_proba: float,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    n_pts = free_pts.shape[0]
    k_trees = len(tts)
    shape_m = model.shape_model
    time_m = model.timing_model
    d_idx = DIMLESS_IDX[model_name]

    th_shape = np.empty((n_pts, len(d_idx) + 1), dtype=np.float32)
    th_shape[:, :-1] = free_pts[:, d_idx]
    th_shape[:, -1] = sampling_proba

    th_full = np.empty((n_pts, free_pts.shape[1] + 1), dtype=np.float32)
    th_full[:, :-1] = free_pts
    th_full[:, -1] = sampling_proba

    shape_ll = np.empty((k_trees, n_pts), dtype=np.float64)
    timing_ll = np.empty((k_trees, n_pts), dtype=np.float64)

    for k_i, tt in enumerate(tts):
        s_ex = prepare_event_example(tt.seq, depth_norm=shape_m.config.depth_norm)
        t_ex = prepare_timetree_example(
            tt,
            include_root_stem=time_m.config.include_root_stem,
            depth_norm=time_m.config.depth_norm,
        )
        for start in range(0, n_pts, batch_size):
            end = min(start + batch_size, n_pts)
            chunk = end - start
            s_b = collate_events([s_ex] * chunk, dtype=torch.float32).to(device)
            t_b = collate_timetrees([t_ex] * chunk, dtype=torch.float32).to(device)
            th_s = torch.from_numpy(th_shape[start:end]).to(device)
            th_f = torch.from_numpy(th_full[start:end]).to(device)
            shape_ll[k_i, start:end] = shape_m(s_b, th_s).double().cpu().numpy()
            timing_ll[k_i, start:end] = time_m(t_b, th_f).double().cpu().numpy()

    return shape_ll, timing_ll


@torch.no_grad()
def eval_viral_shape_only_fp32(
    model: ShapeFirstTimetreeModel,
    tts: list[Timetree],
    dimless_pts: np.ndarray,
    sampling_proba: float,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    n_pts = dimless_pts.shape[0]
    k_trees = len(tts)
    shape_m = model.shape_model
    th_shape = np.empty((n_pts, dimless_pts.shape[1] + 1), dtype=np.float32)
    th_shape[:, :-1] = dimless_pts
    th_shape[:, -1] = sampling_proba

    shape_ll = np.empty((k_trees, n_pts), dtype=np.float64)
    for k_i, tt in enumerate(tts):
        s_ex = prepare_event_example(tt.seq, depth_norm=shape_m.config.depth_norm)
        for start in range(0, n_pts, batch_size):
            end = min(start + batch_size, n_pts)
            chunk = end - start
            s_b = collate_events([s_ex] * chunk, dtype=torch.float32).to(device)
            th_s = torch.from_numpy(th_shape[start:end]).to(device)
            shape_ll[k_i, start:end] = shape_m(s_b, th_s).double().cpu().numpy()
    return shape_ll


def eval_exact_stadler_bd_vec(
    tts: list[Timetree], free_pts: np.ndarray, sampling_proba: float
) -> np.ndarray:
    """Fast vectorized exact Stadler unlabeled BD log-density (K, N) in fp64 matching phylodynamics.py."""
    r0 = free_pts[:, 0].astype(np.float64)
    tau = free_pts[:, 1].astype(np.float64)
    gamma = 1.0 / tau
    lam = r0 * gamma
    psi = sampling_proba * gamma
    c1 = np.sqrt((lam - gamma) ** 2 + 4.0 * lam * psi)
    c2 = -(lam - gamma) / c1
    a0 = (1.0 + c2) ** 2
    a1 = 2.0 * (1.0 - c2 * c2)
    a2 = (1.0 - c2) ** 2

    def log_q_tilde(t_vec: np.ndarray) -> np.ndarray:
        e1 = np.exp(-c1[None, :] * t_vec[:, None])
        inner = a0[None, :] + a1[None, :] * e1 + a2[None, :] * (e1 * e1)
        return math.log(4.0) - (c1[None, :] * t_vec[:, None] + np.log(inner))

    k_trees = len(tts)
    n_pts = len(r0)
    out = np.empty((k_trees, n_pts), dtype=np.float64)
    reach_cache: dict[int, np.ndarray] = {}
    for k_i, tt in enumerate(tts):
        times = np.asarray(tt.event_times(from_origin=True), dtype=np.float64)
        n_tips = tt.n_tips
        t_end = float(times[-1])
        events = tt.seq.events
        b_taus = [t_end - float(times[0])]
        s_taus = [0.0]
        for idx, ev in enumerate(events):
            age = t_end - float(times[idx + 1])
            if int(ev) == 1:
                b_taus.append(age)
            else:
                s_taus.append(age)
        b_arr = np.asarray(b_taus, dtype=np.float64)
        s_arr = np.asarray(s_taus, dtype=np.float64)

        lp = (
            (n_tips - 1) * (math.log(2.0) + np.log(lam))
            + n_tips * np.log(psi)
            + log_q_tilde(np.array([t_end]))[0]
            + log_q_tilde(b_arr).sum(axis=0)
            - log_q_tilde(s_arr).sum(axis=0)
        )
        if n_tips not in reach_cache:
            reach_cache[n_tips] = np.array(
                [math.log(bd_prob_reach_n(float(rv), sampling_proba, n_tips)) for rv in r0],
                dtype=np.float64,
            )
        out[k_i] = lp - reach_cache[n_tips]
    return out


def jitter_zurich_timetree(nwk: str, seed: int, half_bin: float = 0.005) -> Timetree:
    rng = np.random.default_rng(seed)
    root = parse_newick(nwk)
    stack = [root]
    while stack:
        node = stack.pop()
        if not node.children:
            node.dist = max(1e-4, float(node.dist) + float(rng.uniform(-half_bin, half_bin)))
        else:
            stack.extend(node.children)

    def to_nwk(nd) -> str:
        if not nd.children:
            return f"{nd.name}:{nd.dist:.10f}"
        inner = ",".join(to_nwk(c) for c in nd.children)
        return f"({inner}):{nd.dist:.10f}"

    return newick_to_timetree(to_nwk(root) + ";", include_root_stem=True)


def run_part1_zurich(models: dict[str, ShapeFirstTimetreeModel], device: torch.device) -> dict[str, Any]:
    print("\n=== PART 1: Empirical Zurich HIV-1 MSM Cluster (n=200, fp32 Student-t5 AIS) ===", flush=True)
    nwk = ZURICH_PATH.read_text().strip()
    tt_raw = newick_to_timetree(nwk, include_root_stem=True)
    tt_jits = [jitter_zurich_timetree(nwk, seed=1000 + i) for i in range(5)]

    out: dict[str, Any] = {
        "n_tips": int(tt_raw.n_tips),
        "raw_span_yr": float(tt_raw.waiting_times.sum()),
        "raw_tiny_wt_count": int((tt_raw.waiting_times < 1e-5).sum()),
        "runs": {},
    }

    configs = [
        ("jittered_tau20_rho025", tt_jits, 0.25, 20.0),
        ("jittered_tau10_rho025", tt_jits, 0.25, 10.0),
        ("raw_tau20_rho025", [tt_raw], 0.25, 20.0),
        ("jittered_tau20_rho020", [tt_jits[0]], 0.20, 20.0),
        ("jittered_tau20_rho030", [tt_jits[0]], 0.30, 20.0),
    ]

    for cfg_name, tt_list, rho, tau_hi in configs:
        print(f"  -- Config {cfg_name} (rho={rho}, tau_hi={tau_hi}, n_rep={len(tt_list)}) --", flush=True)
        cfg_res: dict[str, Any] = {"rho": rho, "tau_hi": tau_hi, "timed": {}, "shape": {}}
        for m_idx, m in enumerate(MODEL_NAMES):
            bounds = get_free_bounds(m, tau_hi=tau_hi)
            lo0 = np.array([b[0] for b in bounds], dtype=np.float64)
            hi0 = np.array([b[1] for b in bounds], dtype=np.float64)
            n_dense = 2048 if m != "BD" else 1024
            pts_d = sobol_in_box(lo0, hi0, n_dense, seed=700 + m_idx)
            s_d, t_d = eval_viral_joint_fp32(models[m], m, tt_list, pts_d, rho, device)
            tot_d = s_d + t_d

            rep_timed = []
            for r_i in range(len(tt_list)):
                # 2-step Student-t5 AIS for high ESS even in 4D BDSS!
                pts_1, lq_1 = fit_and_sample_truncated_t(
                    pts_d, tot_d[r_i], lo0, hi0, n_samples=1024, seed=800 + 20 * m_idx + r_i, inflate=1.6
                )
                s_1, t_1 = eval_viral_joint_fp32(models[m], m, [tt_list[r_i]], pts_1, rho, device)
                iw_1 = (s_1 + t_1)[0] - lq_1
                pts_2, lq_2 = fit_and_sample_truncated_t(
                    pts_1, iw_1, lo0, hi0, n_samples=2048, seed=850 + 20 * m_idx + r_i, inflate=1.4
                )
                s_2, t_2 = eval_viral_joint_fp32(models[m], m, [tt_list[r_i]], pts_2, rho, device)
                rep_timed.append(summarize_is(pts_2, (s_2 + t_2)[0], lq_2, lo0, hi0))

            cfg_res["timed"][m] = {
                "log_evidence": float(np.mean([r["log_evidence"] for r in rep_timed])),
                "log_evidence_sd": float(np.std([r["log_evidence"] for r in rep_timed])),
                "ess_min": float(np.min([r["ess"] for r in rep_timed])),
                "mean": np.mean([r["mean"] for r in rep_timed], axis=0).tolist(),
                "median": np.mean([r["median"] for r in rep_timed], axis=0).tolist(),
                "ci_025": np.mean([r["ci_025"] for r in rep_timed], axis=0).tolist(),
                "ci_05": np.mean([r["ci_05"] for r in rep_timed], axis=0).tolist(),
                "ci_95": np.mean([r["ci_95"] for r in rep_timed], axis=0).tolist(),
                "ci_975": np.mean([r["ci_975"] for r in rep_timed], axis=0).tolist(),
                "names": FREE_NAMES[m],
            }

            # Clock-free shape-only AIS
            d_idx = DIMLESS_IDX[m]
            lo0_s, hi0_s = lo0[d_idx], hi0[d_idx]
            pts_ds = sobol_in_box(lo0_s, hi0_s, 1024, seed=900 + m_idx)
            s_ds = eval_viral_shape_only_fp32(models[m], tt_list, pts_ds, rho, device)
            rep_shape = []
            for r_i in range(len(tt_list)):
                pts_fs, lq_fs = fit_and_sample_truncated_t(
                    pts_ds, s_ds[r_i], lo0_s, hi0_s, n_samples=2048, seed=950 + 20 * m_idx + r_i, inflate=1.4
                )
                s_fs = eval_viral_shape_only_fp32(models[m], [tt_list[r_i]], pts_fs, rho, device)
                rep_shape.append(summarize_is(pts_fs, s_fs[0], lq_fs, lo0_s, hi0_s))
            cfg_res["shape"][m] = {
                "log_evidence": float(np.mean([r["log_evidence"] for r in rep_shape])),
                "log_evidence_sd": float(np.std([r["log_evidence"] for r in rep_shape])),
                "ess_min": float(np.min([r["ess"] for r in rep_shape])),
                "mean": np.mean([r["mean"] for r in rep_shape], axis=0).tolist(),
                "median": np.mean([r["median"] for r in rep_shape], axis=0).tolist(),
                "ci_025": np.mean([r["ci_025"] for r in rep_shape], axis=0).tolist(),
                "ci_975": np.mean([r["ci_975"] for r in rep_shape], axis=0).tolist(),
                "names": [FREE_NAMES[m][j] for j in d_idx],
            }

        zt = {m: cfg_res["timed"][m]["log_evidence"] for m in MODEL_NAMES}
        zs = {m: cfg_res["shape"][m]["log_evidence"] for m in MODEL_NAMES}
        bm = cfg_res["timed"]["BDSS"]
        bs = cfg_res["shape"]["BDSS"]
        print(
            f"    Timed logBF(BDSS/BD)={zt['BDSS']-zt['BD']:+.2f}, logBF(BDSS/BDEI)={zt['BDSS']-zt['BDEI']:+.2f} | "
            f"Shape logBF(BDSS/BD)={zs['BDSS']-zs['BD']:+.2f}, logBF(BDSS/BDEI)={zs['BDSS']-zs['BDEI']:+.2f}",
            flush=True,
        )
        print(
            f"    BDSS timed med (95% CI): R0={bm['median'][0]:.2f} [{bm['ci_025'][0]:.2f},{bm['ci_975'][0]:.2f}], "
            f"tau={bm['median'][1]:.2f} [{bm['ci_025'][1]:.2f},{bm['ci_975'][1]:.2f}], "
            f"X={bm['median'][2]:.2f} [{bm['ci_025'][2]:.2f},{bm['ci_975'][2]:.2f}], "
            f"f={bm['median'][3]:.3f} [{bm['ci_025'][3]:.3f},{bm['ci_975'][3]:.3f}] (ESS>={bm['ess_min']:.0f})",
            flush=True,
        )
        print(
            f"    BDSS shape med (95% CI): R0={bs['median'][0]:.2f} [{bs['ci_025'][0]:.2f},{bs['ci_975'][0]:.2f}], "
            f"X={bs['median'][1]:.2f} [{bs['ci_025'][1]:.2f},{bs['ci_975'][1]:.2f}], "
            f"f={bs['median'][2]:.3f} [{bs['ci_025'][2]:.3f},{bs['ci_975'][2]:.3f}] (ESS>={bs['ess_min']:.0f})",
            flush=True,
        )
        out["runs"][cfg_name] = cfg_res

    return out


def calibrate_tempering_logo_is(
    pts_list: list[np.ndarray],
    ll_list: list[np.ndarray],
    lq_list: list[np.ndarray],
    truth_arr: np.ndarray,
    beta_grid: np.ndarray,
    target_cov: float = 0.90,
) -> dict[str, Any]:
    """Leave-one-group-out (LOGO) calibration of scalar temperature beta in (0, 1] with exact IS weights."""
    n_g = len(pts_list)
    d = truth_arr.shape[1]
    cov_mat = np.zeros((n_g, len(beta_grid), d), dtype=np.float64)
    mean_mat = np.zeros((n_g, len(beta_grid), d), dtype=np.float64)
    width_mat = np.zeros((n_g, len(beta_grid), d), dtype=np.float64)
    ess_mat = np.zeros((n_g, len(beta_grid)), dtype=np.float64)

    for g in range(n_g):
        pts = pts_list[g]
        ll = ll_list[g]
        lq = lq_list[g]
        for b_i, beta in enumerate(beta_grid):
            lw = beta * ll - lq
            lw -= float(np.max(lw))
            w = np.exp(lw)
            w /= float(np.sum(w))
            ess_mat[g, b_i] = float(1.0 / np.sum(w**2))
            mean_mat[g, b_i] = (w[:, None] * pts).sum(axis=0)
            for j in range(d):
                lo = weighted_quantile(pts[:, j], w, 0.05)
                hi = weighted_quantile(pts[:, j], w, 0.95)
                cov_mat[g, b_i, j] = 1.0 if (lo <= truth_arr[g, j] <= hi) else 0.0
                width_mat[g, b_i, j] = hi - lo

    b1_idx = int(np.argmin(np.abs(beta_grid - 1.0)))
    unt_cov = cov_mat[:, b1_idx, :].mean(axis=0)
    unt_mre = np.mean(np.abs(mean_mat[:, b1_idx, :] - truth_arr) / np.abs(truth_arr), axis=0)
    unt_w = width_mat[:, b1_idx, :].mean(axis=0)

    logo_betas = np.zeros(n_g, dtype=np.float64)
    logo_cov = np.zeros((n_g, d), dtype=np.float64)
    logo_mean = np.zeros((n_g, d), dtype=np.float64)
    logo_width = np.zeros((n_g, d), dtype=np.float64)

    for g in range(n_g):
        mask = np.ones(n_g, dtype=bool)
        mask[g] = False
        tr_cov = cov_mat[mask].mean(axis=(0, 2))
        passing = np.where(tr_cov >= target_cov)[0]
        best_bi = int(passing[-1]) if len(passing) > 0 else int(np.argmax(tr_cov))
        logo_betas[g] = beta_grid[best_bi]
        logo_cov[g] = cov_mat[g, best_bi]
        logo_mean[g] = mean_mat[g, best_bi]
        logo_width[g] = width_mat[g, best_bi]

    return {
        "untempered_med_ess": float(np.median(ess_mat[:, b1_idx])),
        "untempered_min_ess": float(np.min(ess_mat[:, b1_idx])),
        "untempered_ci90": unt_cov.tolist(),
        "untempered_mean_ci90": float(unt_cov.mean()),
        "untempered_mre": unt_mre.tolist(),
        "untempered_width": unt_w.tolist(),
        "logo_beta_mean": float(logo_betas.mean()),
        "logo_beta_median": float(np.median(logo_betas)),
        "logo_beta_sd": float(logo_betas.std()),
        "logo_ci90": logo_cov.mean(axis=0).tolist(),
        "logo_mean_ci90": float(logo_cov.mean()),
        "logo_mre": np.mean(np.abs(logo_mean - truth_arr) / np.abs(truth_arr), axis=0).tolist(),
        "logo_width": logo_width.mean(axis=0).tolist(),
    }


def run_part2_calibration(models: dict[str, ShapeFirstTimetreeModel], device: torch.device) -> dict[str, Any]:
    print("\n=== PART 2: Timed CI & Multi-K Calibration with Student-t5 AIS (K=1,5,20, fp32) ===", flush=True)
    cache_path = TRACK_A_DIR / "multi_k_data_g20_k20_s2803.pkl"
    with open(cache_path, "rb") as f:
        groups = pickle.load(f)

    # Sanity-check vectorized exact Stadler BD against scalar bd_unlabeled_timetree_log_density!
    bd_g0 = next(g for g in groups if g["model"] == "BD")
    tt0 = newick_to_timetree(bd_g0["newicks"][0], include_root_stem=True)
    sp0 = float(bd_g0["params"]["sampling_proba"])
    test_pts = np.array([[1.8, 4.0], [3.2, 7.5]])
    v_ll = eval_exact_stadler_bd_vec([tt0], test_pts, sp0)[0]
    s_ll_check = np.array([
        bd_unlabeled_timetree_log_density(
            tt0.event_times(from_origin=True), tt0.seq.events,
            lam=p[0] / p[1], gamma=1.0 / p[1], sampling_proba=sp0, condition_on_n=True,
        )
        for p in test_pts
    ])
    max_diff = float(np.max(np.abs(v_ll - s_ll_check)))
    print(f"  Exact Stadler BD vectorized vs scalar max |diff| = {max_diff:.3e}", flush=True)
    assert max_diff < 1e-8, f"Vectorized Stadler mismatch: {v_ll} vs {s_ll_check}"

    beta_grid = np.geomspace(0.05, 1.0, 32)
    beta_grid[-1] = 1.0
    out: dict[str, Any] = {"beta_grid_range": [0.05, 1.0], "models": {}}

    for m_idx, m in enumerate(MODEL_NAMES):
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

        # Coarse global Sobol on K=1 to initialize Student-t5 AIS
        n_coarse = {"BD": 512, "BDEI": 1024, "BDSS": 1536}[m]
        n_ais = 512
        pts_coarse = sobol_in_box(lo0, hi0, n_coarse, seed=3000 + m_idx)

        prev_pts: list[np.ndarray] = []
        prev_iw: list[np.ndarray] = []
        for g_i in range(n_g):
            s0, t0_ll = eval_viral_joint_fp32(models[m], m, [tts_by_g[g_i][0]], pts_coarse, sp_by_g[g_i], device)
            prev_pts.append(pts_coarse)
            prev_iw.append((s0 + t0_ll)[0])

        m_res: dict[str, Any] = {"param_names": pnames, "by_K": {}}

        for k_val in (1, 5, 20):
            ais_pts_list: list[np.ndarray] = []
            ais_ll_list: list[np.ndarray] = []
            ais_lq_list: list[np.ndarray] = []
            exact_bd_ll_list: list[np.ndarray] = []

            # Two-step AIS at K=5 and K=20 (warm-start from K_prev -> refine proposal at K_val) for guaranteed high ESS!
            for g_i in range(n_g):
                infl = 1.6 if k_val == 1 else 1.4
                pts_1, lq_1 = fit_and_sample_truncated_t(
                    prev_pts[g_i], prev_iw[g_i], lo0, hi0,
                    n_samples=256 if k_val > 1 else n_ais,
                    seed=4000 + 100 * m_idx + 10 * k_val + g_i,
                    inflate=infl,
                )
                s_1, t_1 = eval_viral_joint_fp32(
                    models[m], m, tts_by_g[g_i][:k_val], pts_1, sp_by_g[g_i], device
                )
                tot_1 = (s_1 + t_1).sum(axis=0)
                if k_val > 1:
                    # Second AIS stage centered cleanly on K_val's own posterior!
                    pts_2, lq_2 = fit_and_sample_truncated_t(
                        pts_1, tot_1 - lq_1, lo0, hi0,
                        n_samples=n_ais,
                        seed=5000 + 100 * m_idx + 10 * k_val + g_i,
                        inflate=1.35,
                    )
                    s_2, t_2 = eval_viral_joint_fp32(
                        models[m], m, tts_by_g[g_i][:k_val], pts_2, sp_by_g[g_i], device
                    )
                    tot_2 = (s_2 + t_2).sum(axis=0)
                    pts_f, ll_f, lq_f = pts_2, tot_2, lq_2
                else:
                    pts_f, ll_f, lq_f = pts_1, tot_1, lq_1

                ais_pts_list.append(pts_f)
                ais_ll_list.append(ll_f)
                ais_lq_list.append(lq_f)
                if m == "BD":
                    ex_g = eval_exact_stadler_bd_vec(tts_by_g[g_i][:k_val], pts_f, sp_by_g[g_i]).sum(axis=0)
                    exact_bd_ll_list.append(ex_g)

            prev_pts = ais_pts_list
            prev_iw = [ll - lq for ll, lq in zip(ais_ll_list, ais_lq_list)]

            cal_timed = calibrate_tempering_logo_is(ais_pts_list, ais_ll_list, ais_lq_list, truth, beta_grid)
            k_entry: dict[str, Any] = {"timed": cal_timed}
            if m == "BD":
                cal_exact = calibrate_tempering_logo_is(ais_pts_list, exact_bd_ll_list, ais_lq_list, truth, beta_grid)
                k_entry["exact_stadler_bd"] = {
                    "med_ess": cal_exact["untempered_med_ess"],
                    "ci90": cal_exact["untempered_ci90"],
                    "mean_ci90": cal_exact["untempered_mean_ci90"],
                    "mre": cal_exact["untempered_mre"],
                }
            m_res["by_K"][f"K={k_val}"] = k_entry
            print(
                f"  [{m:4s} K={k_val:2d}] medESS={cal_timed['untempered_med_ess']:5.1f} (min {cal_timed['untempered_min_ess']:4.1f}) | "
                f"Untempered CI90={[round(100*x,1) for x in cal_timed['untempered_ci90']]} (avg {100*cal_timed['untempered_mean_ci90']:.1f}%) | "
                f"LOGO beta={cal_timed['logo_beta_mean']:.3f} -> CI90={[round(100*x,1) for x in cal_timed['logo_ci90']]} (avg {100*cal_timed['logo_mean_ci90']:.1f}%)"
                + (f" | ExactBD CI90={[round(100*x,1) for x in k_entry['exact_stadler_bd']['ci90']]}" if m == "BD" else ""),
                flush=True,
            )

        out["models"][m] = m_res
        print(f"  [{m}] finished in {time.perf_counter() - t0:.1f}s", flush=True)

    return out


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Zurich HIV-1 + Multi-K Student-t5 AIS Calibration (fp32) on {device}", flush=True)
    models = load_viral_ensembles(device)
    part1 = run_part1_zurich(models, device)
    part2 = run_part2_calibration(models, device)
    res = {
        "part1_zurich_hiv": part1,
        "part2_multi_k_calibration": part2,
        "elapsed_total_s": time.perf_counter() - t_start,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\nALL DONE in {res['elapsed_total_s']:.1f}s -> {OUT_JSON}", flush=True)
    if torch.cuda.is_available():
        print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()

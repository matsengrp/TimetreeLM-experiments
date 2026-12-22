#!/usr/bin/env python3
"""2D Shape-vs.-Timing Out-of-Model Typicality ("OOD Detector") via Martingale AEP z-scores.

Computes exact single-forward-pass orthogonal typicality z-scores (z_shape, z_timing)
from the frozen 5-member viral TimetreeLM ensembles (BD, BDEI, BDSS) in strict float32:

  z_shape(T)  = sum_i [ (log q_i(a_i) - E[log q_i]) + 1_nt*(log r_i(e_i) - E[log r_i]) ]
                / sqrt( sum_i (Var[log q_i] + 1_nt*Var[log r_i]) )

  z_timing(T) = sum_i (log p_i(u_i) - E[log p_i(U)]) / sqrt( sum_i Var[log p_i(U)] )

where p_i(u) is the exact 40-component (5 ensemble members x 8 GMM components) conditional
density over u_i = log(N_{i-1} * Delta t_i / tau), with exact E and Var computed via
9-point Gauss-Hermite quadrature per mixture component. Under any well-specified model,
the martingale difference property guarantees (z_shape, z_timing) -> N(0, I_2) with exact
orthogonality E[z_shape * z_timing] = 0, independent of tree size n, model M, and tau.
Also records the Rosenblatt PIT Kolmogorov-Smirnov statistic on U_i = F_i(u_i).

Evaluates across:
  1. In-distribution PhyloDeep Fig_3 (300 trees: 100 BD, 100 BDEI, 100 BDSS)
  2. OOD #1 (Timing shift): BD Skyline (R_0 drops 3.5 -> 0.9 mid-outbreak; 50 trees)
  3. OOD #2 (Clock noise): Uncorrelated lognormal relaxed-clock jitter (sigma=0.6; 60 Fig_3 trees)
  4. OOD #3 (Non-Markovian shape+timing): Weibull-dwell semi-Markov BD (50 trees)
  5. OOD #4 (Heritable clade shape): Heritable viral fitness/transmissibility BD (50 trees)
  6. Empirical Zurich HIV-1 cluster (n=200, rho=0.25): raw (18 rounded-date ties) vs. de-rounded (5 reps)

Also writes out all generated OOD + Zurich Newick strings & sampling_probas to a companion
JSON so live PhyloDeep (CNN-CBLV & FFNN-SS) can be evaluated on the identical trees locally.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.polynomial.hermite import hermgauss
from scipy import stats

EXP_DIR = Path(__file__).resolve().parent
EXP_REPO_ROOT = EXP_DIR.parents[1]
TIMETREELM_ROOT = Path(
    os.environ.get(
        "TIMETREELM_ROOT",
        os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM")),
    )
)
for _p in (
    str(TIMETREELM_ROOT / "src"),
    str(TIMETREELM_ROOT),
    str(EXP_REPO_ROOT / "experiments" / "universality_identifiability_power"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.phylodeep_bridge import load_fig3_benchmark
from benchmarks.phylodeep_track_b import MODEL_NAMES
from benchmarks.refine_viral_track_b import load_viral_joint_model
from benchmarks.viral_adaptive_inference import (
    DEFAULT_STAGE_COUNTS,
    NeuralViralGroupEvaluator,
    refine_viral_group_posterior,
)
from timetreelm.events import replay_open_lineages
from timetreelm.phylodynamics import (
    SimulatedTimetree,
    _prune_and_build_timetree,
    tree_to_newick,
)
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    newick_to_timetree,
    parse_newick,
    simulated_to_timetree,
)
from timetreelm.timetree_model import TimetreeLM
from timetreelm.tokenizer import collate_events
from timetreelm.training import resolve_device
from weibull_speed_bd import simulate_weibull_speed_bd

_LOG_TWO_PI = math.log(2.0 * math.pi)
_GH_X9, _GH_W9 = hermgauss(9)
_GH_X9_F32 = _GH_X9.astype(np.float32)
_GH_W9_F32 = (_GH_W9 / math.sqrt(math.pi)).astype(np.float32)


# ---------------------------------------------------------------------------
# OOD Viral Simulators (pure NumPy, fast, reproducible)
# ---------------------------------------------------------------------------


def simulate_bd_skyline(
    *,
    r0_early: float,
    r0_late: float,
    infectious_period: float,
    sampling_proba: float,
    n_tips: int,
    switch_tip_frac: float = 0.45,
    rng: np.random.Generator,
    max_attempts: int = 5000,
) -> SimulatedTimetree:
    """Two-epoch BD Skyline: R_0 switches from r0_early -> r0_late after switch_tip_frac*n_tips."""
    gamma = 1.0 / infectious_period
    psi = sampling_proba * gamma
    mu = (1.0 - sampling_proba) * gamma
    lam_early = r0_early * gamma
    lam_late = r0_late * gamma
    switch_n = max(10, int(round(switch_tip_frac * n_tips)))

    for attempt in range(1, max_attempts + 1):
        parent = [-1]
        left = [-1]
        right = [-1]
        event_time = [0.0]
        is_sampled = [False]
        active = [0]
        n_sampled = 0
        t = 0.0

        while active and n_sampled < n_tips:
            lam = lam_early if n_sampled < switch_n else lam_late
            k = len(active)
            rate_total = k * (lam + psi + mu)
            t += float(rng.exponential(1.0 / rate_total))
            idx_pos = int(rng.integers(0, k))
            nid = active[idx_pos]
            u = float(rng.random()) * (lam + psi + mu)
            if u < lam:
                c1 = len(parent)
                c2 = c1 + 1
                left[nid] = c1
                right[nid] = c2
                event_time[nid] = t
                parent.extend([nid, nid])
                left.extend([-1, -1])
                right.extend([-1, -1])
                event_time.extend([t, t])
                is_sampled.extend([False, False])
                active[idx_pos] = c1
                active.append(c2)
            elif u < lam + psi:
                event_time[nid] = t
                is_sampled[nid] = True
                active[idx_pos] = active[-1]
                active.pop()
                n_sampled += 1
            else:
                event_time[nid] = t
                active[idx_pos] = active[-1]
                active.pop()

        if n_sampled == n_tips:
            return _prune_and_build_timetree(
                parent, left, right, event_time, is_sampled, n_tips, t, attempt
            )
    raise RuntimeError(f"BD Skyline failed to reach {n_tips} tips in {max_attempts} attempts")


def simulate_heritable_fitness_bd(
    *,
    r0_init: float,
    sigma_log_lambda: float,
    infectious_period: float,
    sampling_proba: float,
    n_tips: int,
    rng: np.random.Generator,
    max_attempts: int = 5000,
) -> SimulatedTimetree:
    """Heritable viral transmissibility BD (heterochronous ClaDS-like viral fitness evolution).

    At each transmission, both daughter lineages inherit mutated transmission rates
    lambda_child = clip(lambda_parent * exp(N(-0.5*sigma^2, sigma^2)), 0.1*lam0, 12*lam0),
    while removal rate gamma = 1/infectious_period and sampling probability rho stay constant.
    Unlike host-level BDSS (non-heritable), viral transmissibility is inherited along clades.
    """
    gamma = 1.0 / infectious_period
    psi = sampling_proba * gamma
    mu = (1.0 - sampling_proba) * gamma
    lam0 = r0_init * gamma
    lam_lo = 0.10 * lam0
    lam_hi = 12.0 * lam0
    drift = -0.5 * sigma_log_lambda * sigma_log_lambda

    for attempt in range(1, max_attempts + 1):
        parent = [-1]
        left = [-1]
        right = [-1]
        event_time = [0.0]
        is_sampled = [False]
        active = [0]
        active_lam = [lam0]
        sum_lam = lam0
        n_sampled = 0
        t = 0.0

        while active and n_sampled < n_tips:
            k = len(active)
            rate_total = sum_lam + k * gamma
            t += float(rng.exponential(1.0 / rate_total))
            u = float(rng.random()) * rate_total
            if u < sum_lam:
                # Choose transmitting lineage proportional to active_lam
                # Vectorized draw via cumulative search
                arr_l = np.asarray(active_lam, dtype=np.float64)
                cs = np.cumsum(arr_l)
                idx_pos = int(np.searchsorted(cs, u, side="right"))
                if idx_pos >= k:
                    idx_pos = k - 1
                nid = active[idx_pos]
                old_l = active_lam[idx_pos]
                l1 = float(np.clip(old_l * math.exp(drift + sigma_log_lambda * float(rng.standard_normal())), lam_lo, lam_hi))
                l2 = float(np.clip(old_l * math.exp(drift + sigma_log_lambda * float(rng.standard_normal())), lam_lo, lam_hi))
                c1 = len(parent)
                c2 = c1 + 1
                left[nid] = c1
                right[nid] = c2
                event_time[nid] = t
                parent.extend([nid, nid])
                left.extend([-1, -1])
                right.extend([-1, -1])
                event_time.extend([t, t])
                is_sampled.extend([False, False])
                active[idx_pos] = c1
                active_lam[idx_pos] = l1
                active.append(c2)
                active_lam.append(l2)
                sum_lam += l1 + l2 - old_l
            else:
                # Removal (uniform across active lineages since gamma is shared)
                idx_pos = int(rng.integers(0, k))
                nid = active[idx_pos]
                old_l = active_lam[idx_pos]
                event_time[nid] = t
                if float(rng.random()) < sampling_proba:
                    is_sampled[nid] = True
                    n_sampled += 1
                active[idx_pos] = active[-1]
                active_lam[idx_pos] = active_lam[-1]
                active.pop()
                active_lam.pop()
                sum_lam -= old_l

        if n_sampled == n_tips:
            return _prune_and_build_timetree(
                parent, left, right, event_time, is_sampled, n_tips, t, attempt
            )
    raise RuntimeError(f"Heritable-fitness BD failed to reach {n_tips} tips in {max_attempts} attempts")


def apply_relaxed_clock_jitter(
    newick: str, *, sigma_clock: float, rng: np.random.Generator
) -> str:
    """Multiply every branch length independently by LogNormal(-0.5*sigma^2, sigma^2)."""
    root = parse_newick(newick)
    drift = -0.5 * sigma_clock * sigma_clock

    def _jitter(node) -> None:
        mult = math.exp(drift + sigma_clock * float(rng.standard_normal()))
        node.dist = max(1e-7, float(node.dist) * mult)
        for ch in node.children:
            _jitter(ch)

    _jitter(root)
    return tree_to_newick(root, include_root_stem=True)


def load_zurich_tree(tree_path: Path, jitter_hw: float = 0.0, seed: int = 100) -> tuple[Timetree, str]:
    raw_nwk = tree_path.read_text().strip()
    if jitter_hw <= 0.0:
        tt = newick_to_timetree(raw_nwk, include_root_stem=True, rng=np.random.default_rng(seed))
        return tt, raw_nwk
    rng = np.random.default_rng(seed)
    root = parse_newick(raw_nwk)

    def _jitter(node) -> None:
        if node.is_leaf:
            node.dist = max(1e-6, float(node.dist) + float(rng.uniform(-jitter_hw, jitter_hw)))
        else:
            for ch in node.children:
                _jitter(ch)

    _jitter(root)
    nwk_j = tree_to_newick(root, include_root_stem=True)
    tt = newick_to_timetree(nwk_j, include_root_stem=True, rng=np.random.default_rng(seed + 1000))
    return tt, nwk_j


# ---------------------------------------------------------------------------
# Exact Single-Forward-Pass Martingale Typicality (z_shape, z_timing) + PIT
# ---------------------------------------------------------------------------


@torch.inference_mode()
def compute_martingale_typicality(
    joint_model: TimetreeLM,
    timetree: Timetree,
    full_theta: np.ndarray,
) -> dict[str, float]:
    """Compute exact orthogonal martingale typicality (z_shape, z_timing) in one forward pass."""
    device = joint_model.shape_model.current_device()
    th_full = torch.as_tensor(full_theta, dtype=torch.float32, device=device).unsqueeze(0)
    th_shape = th_full[:, list(joint_model.shape_param_indices)]

    # 1. Exact ranked-shape martingale typicality (pointer + diagonal)
    eb = collate_events([timetree.seq]).to(device)
    ptr_lp, diag_logits = joint_model.shape_model.forward_distributions(eb, th_shape)
    ptr_lp = ptr_lp.to(torch.float64)[0]  # (L, L)
    active = (eb.open_before > 0)[0]  # (L, L)
    step_mask = eb.step_mask[0]  # (L,)
    parents = eb.target_parents[0]  # (L,)
    events = eb.target_events[0]  # (L,)
    nontrivial = eb.diag_nontrivial[0] & step_mask  # (L,)

    L = int(step_mask.sum().item())
    ptr_lp = ptr_lp[:L, :L]
    active = active[:L, :L]
    parents = parents[:L]
    events = events[:L]
    nontrivial = nontrivial[:L]

    q = torch.where(active, torch.exp(ptr_lp), torch.zeros_like(ptr_lp))
    safe_lp = torch.where(active, ptr_lp, torch.zeros_like(ptr_lp))
    mu_ptr = (q * safe_lp).sum(dim=-1)  # (L,)
    var_ptr = (q * (safe_lp - mu_ptr.unsqueeze(-1)).pow(2)).sum(dim=-1)  # (L,)
    obs_ptr = ptr_lp[torch.arange(L, device=device), parents]

    diff_ptr = float((obs_ptr - mu_ptr).sum().item())
    vsum_ptr = float(var_ptr.sum().item())

    assert diag_logits is not None
    dl = diag_logits.to(torch.float64)[0, :L]
    log_rm = -F.softplus(-dl)
    log_rp = -F.softplus(dl)
    rm = torch.exp(log_rm)
    rp = torch.exp(log_rp)
    mu_diag = rm * log_rm + rp * log_rp
    var_diag = rm * rp * (log_rm - log_rp).pow(2)
    obs_diag = torch.where(events == -1, log_rm, log_rp)

    nt_f = nontrivial.to(torch.float64)
    diff_diag = float(((obs_diag - mu_diag) * nt_f).sum().item())
    vsum_diag = float((var_diag * nt_f).sum().item())

    z_ptr = diff_ptr / math.sqrt(max(vsum_ptr, 1e-12))
    z_diag = diff_diag / math.sqrt(max(vsum_diag, 1e-12))
    z_shape = (diff_ptr + diff_diag) / math.sqrt(max(vsum_ptr + vsum_diag, 1e-12))

    # 1b. Exact model-conditioned shape martingale diagnostics (imbalance, recency lag, event-type trend)
    _, _, depths_np = replay_open_lineages(timetree.seq)
    depths_j = torch.as_tensor(depths_np[:L], dtype=torch.float64, device=device)  # (L,)
    # Imbalance (parent depth) martingale: g_i(j) = depth(j)
    mu_dep = (q * depths_j.unsqueeze(0)).sum(dim=-1)  # (L,)
    var_dep = (q * (depths_j.unsqueeze(0) - mu_dep.unsqueeze(-1)).pow(2)).sum(dim=-1)
    obs_dep = depths_j[parents]
    z_imb = float((obs_dep - mu_dep).sum().item()) / math.sqrt(max(float(var_dep.sum().item()), 1e-12))

    # Recency lag martingale: g_i(j) = (i - j) / m
    steps_i = torch.arange(1, L + 1, dtype=torch.float64, device=device).unsqueeze(1)
    idx_j = torch.arange(0, L, dtype=torch.float64, device=device).unsqueeze(0)
    lag_mat = ((steps_i - idx_j).clamp_min(0.0)) / float(timetree.seq.m)  # (L, L)
    mu_lag = (q * lag_mat).sum(dim=-1)
    var_lag = (q * (lag_mat - mu_lag.unsqueeze(-1)).pow(2)).sum(dim=-1)
    obs_lag = lag_mat[torch.arange(L, device=device), parents]
    z_lag = float((obs_lag - mu_lag).sum().item()) / math.sqrt(max(float(var_lag.sum().item()), 1e-12))

    # Event-type temporal trend martingale: c_i * (1_{e_i=-1} - r_i) on nontrivial steps
    # Detects time-varying R_0(t) (e.g., BD Skyline) even clock-free!
    y_minus = (events == -1).to(torch.float64)
    c_shape = torch.linspace(-0.5, 0.5, L, dtype=torch.float64, device=device)
    nt_w = c_shape * nt_f
    num_dt = float((nt_w * (y_minus - rm)).sum().item())
    den_dt = float(((nt_w.pow(2)) * rm * rp).sum().item())
    z_diag_trend = num_dt / math.sqrt(max(den_dt, 1e-12))

    # 2. Exact waiting-time martingale typicality in u-space (40-component ensemble GMM)
    tb = collate_timetrees(
        [timetree],
        include_root_stem=joint_model.timing_model.config.include_root_stem,
    ).to(device)
    members = (
        list(joint_model.timing_model.members)
        if hasattr(joint_model.timing_model, "members")
        else [joint_model.timing_model]
    )
    n_m = len(members)
    log_m = math.log(n_m)

    log_pis, mus, sigmas = [], [], []
    u_target = None
    for mem in members:
        lp_i, mu_i, sig_i, u_i = mem.forward_mixture_params(tb, th_full)
        log_pis.append(lp_i.to(torch.float64)[0] - log_m)  # (T, K)
        mus.append(mu_i.to(torch.float64)[0])
        sigmas.append(sig_i.to(torch.float64)[0])
        u_target = u_i.to(torch.float64)[0]  # (T,)

    t_mask = tb.step_mask[0]
    T = int(t_mask.sum().item())
    # Concatenate across ensemble members -> C = 5 * 8 = 40 mixture components
    log_pi = torch.cat(log_pis, dim=-1)[:T]  # (T, C)
    mu = torch.cat(mus, dim=-1)[:T]  # (T, C)
    sigma = torch.cat(sigmas, dim=-1)[:T]  # (T, C)
    u_obs = u_target[:T]  # (T,)
    pi = torch.exp(log_pi)

    # Observed u-space log-density: log p_i(u_obs_i)
    diff_obs = (u_obs.unsqueeze(-1) - mu) / sigma
    comp_obs = log_pi - 0.5 * _LOG_TWO_PI - torch.log(sigma) - 0.5 * diff_obs.pow(2)
    lp_u_obs = torch.logsumexp(comp_obs, dim=-1)  # (T,)

    # Exact E[log p_i(U)] and Var[log p_i(U)] via 9-point Gauss-Hermite per component
    gh_x = torch.as_tensor(_GH_X9_F32, dtype=torch.float64, device=device)  # (G,)
    gh_w = torch.as_tensor(_GH_W9_F32, dtype=torch.float64, device=device)  # (G,)
    # Sample points u_pts: (T, C, G) -> flatten to (T, C*G)
    u_pts = mu.unsqueeze(-1) + math.sqrt(2.0) * sigma.unsqueeze(-1) * gh_x.view(1, 1, -1)
    w_pts = (pi.unsqueeze(-1) * gh_w.view(1, 1, -1)).reshape(T, -1)  # (T, C*G), sums to 1
    u_flat = u_pts.reshape(T, -1)  # (T, Q) where Q = C*G = 360

    # Evaluate log p_i(u_flat) for every quadrature point: (T, Q, C)
    diff_q = (u_flat.unsqueeze(-1) - mu.unsqueeze(1)) / sigma.unsqueeze(1)
    comp_q = (
        log_pi.unsqueeze(1)
        - 0.5 * _LOG_TWO_PI
        - torch.log(sigma).unsqueeze(1)
        - 0.5 * diff_q.pow(2)
    )
    lp_q = torch.logsumexp(comp_q, dim=-1)  # (T, Q)

    mu_u = (w_pts * lp_q).sum(dim=-1)  # (T,)
    var_u = (w_pts * (lp_q - mu_u.unsqueeze(-1)).pow(2)).sum(dim=-1)  # (T,)

    diff_t = float((lp_u_obs - mu_u).sum().item())
    vsum_t = float(var_u.sum().item())
    z_timing = diff_t / math.sqrt(max(vsum_t, 1e-12))

    # Exact Rosenblatt PIT: U_i = F_i(u_obs_i) ~ Uniform(0, 1) i.i.d. under true model
    cdf_comp = 0.5 * (1.0 + torch.erf(diff_obs / math.sqrt(2.0)))
    pit = (pi * cdf_comp).sum(dim=-1).clamp(1e-12, 1.0 - 1e-12).cpu().numpy()
    ks_stat, ks_p = stats.kstest(pit, "uniform")

    # Orthogonal Rosenblatt normal-score diagnostics: xi_i = Phi^{-1}(U_i) ~ i.i.d. N(0, 1)
    xi = stats.norm.ppf(np.clip(pit, 1e-12, 1.0 - 1e-12))
    c_t = np.linspace(-0.5, 0.5, len(xi), dtype=np.float64)
    z_time_trend = float(np.sum(c_t * xi) / math.sqrt(max(float(np.sum(c_t * c_t)), 1e-12)))
    c_q = c_t * c_t - float(np.mean(c_t * c_t))
    z_time_quad = float(np.sum(c_q * xi) / math.sqrt(max(float(np.sum(c_q * c_q)), 1e-12)))
    z_time_ac1 = float(np.sum(xi[1:] * xi[:-1]) / math.sqrt(max(len(xi) - 1, 1)))

    # Composite orthogonal goodness-of-fit distances:
    # Shape:  (z_shape, z_imb, z_diag_trend) -> 3-df RMS / chi2-equivalent radial score
    # Timing: (z_timing, z_time_trend, z_time_ac1) -> 3-df strictly orthogonal radial score
    d_shape = math.sqrt(z_shape * z_shape + z_imb * z_imb + z_diag_trend * z_diag_trend)
    d_timing = math.sqrt(z_timing * z_timing + z_time_trend * z_time_trend + z_time_ac1 * z_time_ac1)
    d_joint = math.hypot(d_shape, d_timing)
    r_2d = math.hypot(z_shape, z_timing)

    # Also compute max single-event timing surprisal (useful for detecting localized ties!)
    step_z_t = ((lp_u_obs - mu_u) / torch.sqrt(var_u.clamp_min(1e-12))).cpu().numpy()
    min_step_z_t = float(np.min(step_z_t))

    return {
        "z_shape": float(z_shape),
        "z_timing": float(z_timing),
        "z_ptr": float(z_ptr),
        "z_diag": float(z_diag),
        "z_imb": float(z_imb),
        "z_lag": float(z_lag),
        "z_diag_trend": float(z_diag_trend),
        "z_time_trend": float(z_time_trend),
        "z_time_quad": float(z_time_quad),
        "z_time_ac1": float(z_time_ac1),
        "d_shape": float(d_shape),
        "d_timing": float(d_timing),
        "d_joint": float(d_joint),
        "r_2d": float(r_2d),
        "pit_ks_stat": float(ks_stat),
        "pit_ks_neglog10p": float(-math.log10(max(float(ks_p), 1e-300))),
        "min_step_z_timing": min_step_z_t,
        "n_steps_shape": L,
        "n_steps_timing": T,
    }


def _pack_fitted_theta(model_name: str, post: dict[str, Any], rho: float) -> np.ndarray:
    """Pack posterior mean of fitted viral model into full theta array."""
    m_vals = post["mean"]
    if model_name == "BD":
        # param_names: R_0, infectious_period -> theta: (R_0, tau, rho)
        return np.array([m_vals[0], m_vals[1], rho], dtype=np.float64)
    if model_name == "BDEI":
        # param_names: R_0, infectious_period, inc_ratio -> theta: (R_0, tau, inc_ratio, rho)
        return np.array([m_vals[0], m_vals[1], m_vals[2], rho], dtype=np.float64)
    if model_name == "BDSS":
        # param_names: R_0, infectious_period, x_transmission, fraction_ss
        return np.array([m_vals[0], m_vals[1], m_vals[2], m_vals[3], rho], dtype=np.float64)
    raise ValueError(model_name)


def fit_and_score_tree(
    joint_models: dict[str, TimetreeLM],
    tt: Timetree,
    rho: float,
    *,
    tau_bounds: tuple[float, float] = (1.0, 10.0),
    seed: int = 42,
    stage_scale: str = "fast",
) -> dict[str, Any]:
    """Select best model in {BD, BDEI, BDSS}, fit posterior mean, and compute (z_shape, z_timing)."""
    # Use crisp lightweight stage counts for OOD screening (gives exact best_model & mean)
    sc_map = (
        {"BD": (32, 32, 128), "BDEI": (64, 64, 192), "BDSS": (128, 96, 256)}
        if stage_scale == "fast"
        else DEFAULT_STAGE_COUNTS["single"]
    )
    tau_sched = ((16, 8), (12, 8), (12, 12)) if stage_scale == "fast" else ((20, 12), (16, 12), (16, 16))
    posts: dict[str, Any] = {}
    for m_idx, m in enumerate(MODEL_NAMES):
        ev = NeuralViralGroupEvaluator(
            joint_models[m], [tt], np.array([rho], dtype=np.float64), amp=False
        )
        posts[m] = refine_viral_group_posterior(
            m,
            functools.partial(ev.evaluate_adaptive_tau, tau_bounds=tau_bounds),
            stage_counts=sc_map[m],
            stage_tau_schedule=tau_sched,
            log_drop=15.0,
            seed=seed + 100 * m_idx,
            shape_only=False,
            tau_bounds=tau_bounds,
        )
    best_m = max(MODEL_NAMES, key=lambda mm: posts[mm]["log_evidence"])
    best_theta = _pack_fitted_theta(best_m, posts[best_m], rho)
    typ = compute_martingale_typicality(joint_models[best_m], tt, best_theta)
    return {
        "best_model": best_m,
        "log_evidences": {m: float(posts[m]["log_evidence"]) for m in MODEL_NAMES},
        "best_theta": best_theta.tolist(),
        "best_ess": float(posts[best_m]["ess"]),
        "n_tips": int(tt.n_tips),
        "rho": float(rho),
        **typ,
    }


def _group_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
    zs = np.array([r["z_shape"] for r in recs], dtype=np.float64)
    zt = np.array([r["z_timing"] for r in recs], dtype=np.float64)
    ds = np.array([r["d_shape"] for r in recs], dtype=np.float64)
    dt = np.array([r["d_timing"] for r in recs], dtype=np.float64)
    dj = np.array([r["d_joint"] for r in recs], dtype=np.float64)
    r2 = np.array([r["r_2d"] for r in recs], dtype=np.float64)
    chi2_2_95 = math.sqrt(5.991464547107979)
    chi2_6_95 = math.sqrt(12.591587243743977)  # sqrt(chi2_{6, 0.95}) = 3.548
    chi2_3_95 = math.sqrt(7.814727903251179)   # sqrt(chi2_{3, 0.95}) = 2.795
    corr = float(np.corrcoef(zs, zt)[0, 1]) if len(recs) >= 3 else float("nan")
    return {
        "n": len(recs),
        "z_shape_mean": float(np.mean(zs)),
        "z_shape_sd": float(np.std(zs)),
        "z_shape_median": float(np.median(zs)),
        "z_timing_mean": float(np.mean(zt)),
        "z_timing_sd": float(np.std(zt)),
        "z_timing_median": float(np.median(zt)),
        "z_imb_median": float(np.median([r["z_imb"] for r in recs])),
        "z_diag_trend_median": float(np.median([r["z_diag_trend"] for r in recs])),
        "z_time_trend_median": float(np.median([r["z_time_trend"] for r in recs])),
        "z_time_ac1_median": float(np.median([r["z_time_ac1"] for r in recs])),
        "d_shape_median": float(np.median(ds)),
        "d_timing_median": float(np.median(dt)),
        "d_joint_median": float(np.median(dj)),
        "corr_shape_timing": corr,
        "r_2d_median": float(np.median(r2)),
        "frac_outside_95_2d": float(np.mean(r2 > chi2_2_95)),
        "frac_outside_95_joint6": float(np.mean(dj > chi2_6_95)),
        "frac_d_shape_gt_95": float(np.mean(ds > chi2_3_95)),
        "frac_d_timing_gt_95": float(np.mean(dt > chi2_3_95)),
    }


def _auroc(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC (higher score = more OOD)."""
    u, _ = stats.mannwhitneyu(ood_scores, in_scores, alternative="greater")
    return float(u / (len(in_scores) * len(ood_scores)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Option 2: 2D shape-vs.-timing OOD typicality.")
    parser.add_argument(
        "--track-a-dir",
        type=Path,
        default=TIMETREELM_ROOT / "results" / "phylodeep_track_a_sable",
    )
    parser.add_argument(
        "--track-b-dir",
        type=Path,
        default=TIMETREELM_ROOT / "results" / "phylodeep_track_b_sable",
    )
    parser.add_argument(
        "--zurich-tree",
        type=Path,
        default=EXP_REPO_ROOT / "experiments" / "zurich_hiv1" / "Zurich.trees",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=EXP_REPO_ROOT / "results" / "viral_ood_typicality" / "ood_typicality_summary.json",
    )
    parser.add_argument(
        "--ood-trees-out",
        type=Path,
        default=EXP_REPO_ROOT / "results" / "viral_ood_typicality" / "ood_eval_trees.json",
    )
    parser.add_argument(
        "--b1-cache-dir",
        type=Path,
        default=TIMETREELM_ROOT / "results" / "track_b_refined_shared30k",
        help="Optional cached fp32 b1_{BD,BDEI,BDSS}.json posteriors for Fig_3 ID trees.",
    )
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--n-id-per-model", type=int, default=100)
    parser.add_argument("--n-ood", type=int, default=50)
    args = parser.parse_args()

    device = resolve_device(None)
    print(f"[OOD Typicality] device={device}", flush=True)
    t0 = time.perf_counter()

    joint_models = {
        m: load_viral_joint_model(
            m, args.track_a_dir, args.track_b_dir, n_ensemble=args.n_ensemble, device=device
        )
        for m in MODEL_NAMES
    }

    fig3 = load_fig3_benchmark()
    rng = np.random.default_rng(20261221)

    # ------------------------------------------------------------------
    # Build all evaluation tree groups (and save Newicks for PhyloDeep!)
    # ------------------------------------------------------------------
    groups_data: dict[str, list[tuple[Timetree, str, float, dict[str, Any]]]] = {}

    # 1. In-distribution Fig_3
    id_list = []
    for m in MODEL_NAMES:
        tgt = fig3[m]["target"]
        for i in range(args.n_id_per_model):
            nwk = fig3[m]["newicks"][i]
            tt = newick_to_timetree(nwk, include_root_stem=True)
            rho = float(tgt["sampling_proba"].iloc[i])
            tau_col = "infectious_time" if m == "BDEI" else "infectious_period"
            meta = {"true_model": m, "idx": i, "true_tau": float(tgt[tau_col].iloc[i])}
            if m == "BD":
                meta["true_theta"] = [float(tgt["R_nought"].iloc[i]), float(tgt["infectious_period"].iloc[i]), rho]
            elif m == "BDEI":
                ir = float(tgt["incubation_time"].iloc[i]) / float(tgt["infectious_time"].iloc[i])
                meta["true_theta"] = [float(tgt["R_nought"].iloc[i]), float(tgt["infectious_time"].iloc[i]), ir, rho]
            else:
                meta["true_theta"] = [
                    float(tgt["R_nought"].iloc[i]),
                    float(tgt["infectious_period"].iloc[i]),
                    float(tgt["x_transmission"].iloc[i]),
                    float(tgt["fraction_1"].iloc[i]),
                    rho,
                ]
            id_list.append((tt, nwk, rho, meta))
    groups_data["in_dist_fig3"] = id_list

    # 2. OOD #1: BD Skyline (R_0 drops 3.5 -> 0.85 mid-outbreak, strong timing shift, neutral shape)
    print("Simulating OOD #1: BD Skyline...", flush=True)
    sky_list = []
    for i in range(args.n_ood):
        n_tips = int(rng.integers(220, 460))
        rho = float(rng.uniform(0.15, 0.70))
        tau = float(rng.uniform(2.0, 7.0))
        sim = simulate_bd_skyline(
            r0_early=4.0,
            r0_late=0.85,
            infectious_period=tau,
            sampling_proba=rho,
            n_tips=n_tips,
            switch_tip_frac=0.45,
            rng=rng,
        )
        tt = simulated_to_timetree(sim)
        sky_list.append((tt, sim.to_newick(include_root_stem=True), rho, {"tau": tau}))
    groups_data["ood_bd_skyline"] = sky_list

    # 3. OOD #2: Uncorrelated Relaxed-Clock Jitter (sigma=0.6 on 60 Fig_3 trees, 20/model)
    print("Constructing OOD #2: Relaxed-Clock Jitter (sigma=0.6)...", flush=True)
    rc_list = []
    n_rc_per = max(1, (args.n_ood + 2) // 3)
    for m in MODEL_NAMES:
        tgt = fig3[m]["target"]
        for i in range(n_rc_per):
            nwk_j = apply_relaxed_clock_jitter(fig3[m]["newicks"][i], sigma_clock=0.60, rng=rng)
            tt_j = newick_to_timetree(nwk_j, include_root_stem=True, rng=rng)
            rho = float(tgt["sampling_proba"].iloc[i])
            rc_list.append((tt_j, nwk_j, rho, {"source_model": m, "source_idx": i}))
    groups_data["ood_relaxed_clock"] = rc_list[: args.n_ood]

    # 4. OOD #3: Non-Markovian Semi-Markov Viral BD (Weibull speed switching)
    print("Simulating OOD #3: Non-Markovian Semi-Markov BD...", flush=True)
    sm_list = []
    for i in range(args.n_ood):
        n_tips = int(rng.integers(220, 460))
        rho = float(rng.uniform(0.15, 0.60))
        tau = float(rng.uniform(3.0, 7.0))
        sim = simulate_weibull_speed_bd(
            r0=2.5,
            infectious_period=tau,
            sampling_proba=rho,
            q_switch=0.5,
            n_tips=n_tips,
            r_speeds=(1.0, 6.0),
            k_weibull=2.0,
            rng=rng,
        )
        tt = simulated_to_timetree(sim)
        sm_list.append((tt, sim.to_newick(include_root_stem=True), rho, {"tau": tau}))
    groups_data["ood_semi_markov"] = sm_list

    # 5. OOD #4: Heritable Viral Fitness/Transmissibility BD (sigma=0.55)
    print("Simulating OOD #4: Heritable-Fitness Viral BD...", flush=True)
    hf_list = []
    for i in range(args.n_ood):
        n_tips = int(rng.integers(220, 460))
        rho = float(rng.uniform(0.15, 0.60))
        tau = float(rng.uniform(2.0, 7.0))
        sim = simulate_heritable_fitness_bd(
            r0_init=2.2,
            sigma_log_lambda=0.55,
            infectious_period=tau,
            sampling_proba=rho,
            n_tips=n_tips,
            rng=rng,
        )
        tt = simulated_to_timetree(sim)
        hf_list.append((tt, sim.to_newick(include_root_stem=True), rho, {"tau": tau}))
    groups_data["ood_heritable_fitness"] = hf_list

    # 6. Empirical Zurich HIV-1: raw (18 rounded-date ties) vs. de-rounded (5 replicates)
    z_raw_tt, z_raw_nwk = load_zurich_tree(args.zurich_tree, jitter_hw=0.0, seed=100)
    groups_data["zurich_raw"] = [(z_raw_tt, z_raw_nwk, 0.25, {"tau_bounds": (1.0, 20.0)})]
    z_der = []
    for r in range(5):
        tt_j, nwk_j = load_zurich_tree(args.zurich_tree, jitter_hw=0.005, seed=100 + r)
        z_der.append((tt_j, nwk_j, 0.25, {"rep": r, "tau_bounds": (1.0, 20.0)}))
    groups_data["zurich_derounded"] = z_der

    # Save Newicks for live PhyloDeep evaluation locally
    args.ood_trees_out.parent.mkdir(parents=True, exist_ok=True)
    export_trees = {
        gname: {
            "newicks": [nwk for _, nwk, _, _ in glist],
            "sampling_probas": [rho for _, _, rho, _ in glist],
        }
        for gname, glist in groups_data.items()
        if gname != "in_dist_fig3"  # Fig_3 already has published PhyloDeep probs!
    }
    args.ood_trees_out.write_text(json.dumps(export_trees))
    print(f"Wrote OOD + Zurich Newicks for PhyloDeep -> {args.ood_trees_out}", flush=True)

    # ------------------------------------------------------------------
    # Score every group with frozen TimetreeLM ensembles
    # ------------------------------------------------------------------
    summary: dict[str, Any] = {
        "meta": {
            "n_ensemble": args.n_ensemble,
            "precision": "float32",
            "method": "martingale_aep_typicality_2d_exact_gh9",
        },
        "groups": {},
        "group_stats": {},
        "true_theta_id_check": {},
        "ood_auroc": {},
    }

    # First check exact calibration at TRUE theta on in-distribution Fig_3
    t_id_true = []
    for tt, _, _, meta in groups_data["in_dist_fig3"]:
        m = meta["true_model"]
        typ = compute_martingale_typicality(
            joint_models[m], tt, np.asarray(meta["true_theta"], dtype=np.float64)
        )
        t_id_true.append(typ)
    summary["true_theta_id_check"] = _group_stats(t_id_true)
    print(
        f"[ID True-Theta Calibration] z_shape={summary['true_theta_id_check']['z_shape_mean']:+.2f}±{summary['true_theta_id_check']['z_shape_sd']:.2f}, "
        f"z_timing={summary['true_theta_id_check']['z_timing_mean']:+.2f}±{summary['true_theta_id_check']['z_timing_sd']:.2f}, "
        f"d_shape_med={summary['true_theta_id_check']['d_shape_median']:.2f}, "
        f"d_timing_med={summary['true_theta_id_check']['d_timing_median']:.2f}, "
        f"out95_joint6={100*summary['true_theta_id_check']['frac_outside_95_joint6']:.1f}%",
        flush=True,
    )

    # Optionally load cached fp32 B1 posteriors for Fig_3 in-distribution trees (exact Table 1 fits!)
    b1_cache: dict[str, dict[str, Any]] | None = None
    if args.b1_cache_dir and all((args.b1_cache_dir / f"b1_{m}.json").exists() for m in MODEL_NAMES):
        b1_cache = {
            m: json.loads((args.b1_cache_dir / f"b1_{m}.json").read_text())["trees"]
            for m in MODEL_NAMES
        }
        print(f"Loaded cached fp32 B1 posteriors from {args.b1_cache_dir} for in_dist_fig3!", flush=True)

    for g_idx, (gname, glist) in enumerate(groups_data.items()):
        t_g = time.perf_counter()
        print(f"\n=== Scoring group: {gname} ({len(glist)} trees) ===", flush=True)
        recs = []
        for i, (tt, _, rho, meta) in enumerate(glist):
            if gname == "in_dist_fig3" and b1_cache is not None:
                # Global Fig_3 index: BD 0..99, BDEI 100..199, BDSS 200..299
                global_idx = MODEL_NAMES.index(meta["true_model"]) * 100 + int(meta["idx"])
                key = str(global_idx)
                posts = {m: b1_cache[m][key] for m in MODEL_NAMES}
                best_m = max(MODEL_NAMES, key=lambda mm: posts[mm]["log_evidence"])
                best_theta = _pack_fitted_theta(best_m, posts[best_m], rho)
                typ = compute_martingale_typicality(joint_models[best_m], tt, best_theta)
                rec = {
                    "best_model": best_m,
                    "log_evidences": {m: float(posts[m]["log_evidence"]) for m in MODEL_NAMES},
                    "best_theta": best_theta.tolist(),
                    "best_ess": float(posts[best_m]["ess"]),
                    "n_tips": int(tt.n_tips),
                    "rho": float(rho),
                    "true_model": meta["true_model"],
                    **typ,
                }
            else:
                tb = tuple(meta.get("tau_bounds", (1.0, 10.0)))
                scale = "full" if gname.startswith("zurich") else "fast"
                rec = fit_and_score_tree(
                    joint_models, tt, rho, tau_bounds=tb, seed=30000 + 1000 * g_idx + i, stage_scale=scale
                )
                if "true_model" in meta:
                    rec["true_model"] = meta["true_model"]
            recs.append(rec)
            if (i + 1) % 25 == 0 or i + 1 == len(glist):
                print(
                    f"  [{gname}] {i + 1}/{len(glist)} | elapsed={time.perf_counter() - t_g:.1f}s",
                    flush=True,
                )
        summary["groups"][gname] = recs
        st = _group_stats(recs)
        st["elapsed_s"] = float(time.perf_counter() - t_g)
        summary["group_stats"][gname] = st
        print(
            f"  --> [{gname:22s}] d_shape_med={st['d_shape_median']:.2f} (z_s={st['z_shape_median']:+.2f}, imb={st['z_imb_median']:+.2f}, dt={st['z_diag_trend_median']:+.2f}) | "
            f"d_timing_med={st['d_timing_median']:.2f} (z_t={st['z_timing_median']:+.2f}, tr={st['z_time_trend_median']:+.2f}, ac1={st['z_time_ac1_median']:+.2f}) | "
            f"out95_joint6={100*st['frac_outside_95_joint6']:.1f}%",
            flush=True,
        )
        args.out.write_text(json.dumps(summary, indent=2))

    # Compute OOD AUROC against in_dist_fig3
    id_recs = summary["groups"]["in_dist_fig3"]
    id_dj = np.array([r["d_joint"] for r in id_recs])
    id_ds = np.array([r["d_shape"] for r in id_recs])
    id_dt = np.array([r["d_timing"] for r in id_recs])
    id_r2 = np.array([r["r_2d"] for r in id_recs])
    id_ks = np.array([r["pit_ks_stat"] for r in id_recs])

    all_ood_dj = []
    all_ood_r2 = []
    for ood_name in ("ood_bd_skyline", "ood_relaxed_clock", "ood_semi_markov", "ood_heritable_fitness"):
        orecs = summary["groups"][ood_name]
        o_dj = np.array([r["d_joint"] for r in orecs])
        o_ds = np.array([r["d_shape"] for r in orecs])
        o_dt = np.array([r["d_timing"] for r in orecs])
        o_r2 = np.array([r["r_2d"] for r in orecs])
        o_ks = np.array([r["pit_ks_stat"] for r in orecs])
        all_ood_dj.append(o_dj)
        all_ood_r2.append(o_r2)
        summary["ood_auroc"][ood_name] = {
            "d_joint_auroc": _auroc(id_dj, o_dj),
            "d_shape_auroc": _auroc(id_ds, o_ds),
            "d_timing_auroc": _auroc(id_dt, o_dt),
            "r_2d_aep_auroc": _auroc(id_r2, o_r2),
            "pit_ks_auroc": _auroc(id_ks, o_ks),
        }
    summary["ood_auroc"]["all_ood_pooled"] = {
        "d_joint_auroc": _auroc(id_dj, np.concatenate(all_ood_dj)),
        "r_2d_aep_auroc": _auroc(id_r2, np.concatenate(all_ood_r2)),
    }

    summary["total_elapsed_s"] = float(time.perf_counter() - t0)
    args.out.write_text(json.dumps(summary, indent=2))
    print("\n=== OOD AUROC Summary (TimetreeLM 2D Typicality) ===", flush=True)
    for k, v in summary["ood_auroc"].items():
        print(f"  {k:24s}: {v}", flush=True)
    print(f"\n[OOD Typicality] Done in {summary['total_elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

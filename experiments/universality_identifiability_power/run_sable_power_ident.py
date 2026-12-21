"""Comprehensive fp32 Power, Neyman-Pearson Efficiency, Louca-Pennell Congruence & Parag-Omega Study.

Runs strictly in fp32 (amp=False) on frozen 5-member TimetreeLM ensembles on sable GPU 1,
without touching ~/re/TimetreeLM working tree or f2-audit's directories/GPUs.

Studies:
  1. Louca-Pennell exact 1D congruence ridge & 3x3 neural Fisher nullspace + Parag Omega on frozen BD.
  2. Exact Neyman-Pearson LRT efficiency vs frozen TimetreeLM BD across n in {100, 200, 350, 500}.
  3. Macroevolution power curves (ClaDS vs CRBD, ADS vs CRBD, ClaDS vs ADS), multi-K pooling,
     fp32 Fisher + Parag Omega vs n in {50, 100, 200, 500}, and homogeneous misspecification audit.
  4. Viral phylodynamics power curves (BDEI vs BD, BDSS vs BD) & Parag Omega vs n in {200, 350, 500}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

# Import farmrats2 strictly read-only from FARMRATS2_ROOT (default ~/re/TimetreeLM)
EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from timetreelm.conditional import EnsembleConditionalPointer
from timetreelm.events import neutral_joint_log_prob
from timetreelm.macroevolution import (
    colless_index,
    simulate_ads,
    simulate_clads,
    simulate_crbd,
)
from timetreelm.phylodynamics import (
    PHYLODEEP_FRACTION_SS_BOUNDS,
    PHYLODEEP_INCUBATION_RATIO_BOUNDS,
    PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS,
    PHYLODEEP_R0_BOUNDS,
    PHYLODEEP_SAMPLING_PROBA_BOUNDS,
    PHYLODEEP_X_TRANSMISSION_BOUNDS,
    bd_unlabeled_timetree_log_density,
    simulate_bd,
    simulate_bdei,
    simulate_bdss,
)
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    prepare_timetree_example,
    simulated_to_timetree,
)
from timetreelm.timetree_model import (
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
    load_timing_checkpoint,
    nested_fisher_decomposition,
)
from timetreelm.tokenizer import collate_events, prepare_event_example

MACRO_BASE = REPO_ROOT / "results/macroevolution_trophy_a_sable/checkpoints"
ADS_BASE = REPO_ROOT / "results/macroevolution_ads_sable/checkpoints"
VIRAL_A_BASE = REPO_ROOT / "results/phylodeep_track_a_sable/checkpoints"
VIRAL_B_BASE = REPO_ROOT / "results/phylodeep_track_b_sable/checkpoints"

OUT_DIR = EXP_REPO_ROOT / "results" / "universality_identifiability_power"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_shape_ens(ckpt_dir: Path, prefix: str, device: torch.device, n_ens: int = 5) -> EnsembleConditionalPointer:
    members = []
    for k in range(n_ens):
        m, _ = load_conditional_checkpoint(ckpt_dir / f"{prefix}_ens{k}.pt", device=device)
        m.to(device=device, dtype=torch.float32).eval()
        members.append(m)
    return EnsembleConditionalPointer(members).to(device=device, dtype=torch.float32).eval()


def load_timing_ens(ckpt_dir: Path, prefix: str, device: torch.device, n_ens: int = 5) -> EnsembleTimingDecoder:
    members = []
    for k in range(n_ens):
        m, _ = load_timing_checkpoint(ckpt_dir / f"{prefix}_ens{k}.pt", device=device)
        m.to(device=device, dtype=torch.float32).eval()
        members.append(m)
    return EnsembleTimingDecoder(members).to(device=device, dtype=torch.float32).eval()


def parag_omega(fisher: np.ndarray, prior_prec: np.ndarray) -> float:
    """Parag et al. (2021/2022) Information Ratio Omega = sqrt(det(I) / det(I + P))."""
    f_sym = 0.5 * (fisher + fisher.T)
    p_sym = 0.5 * (prior_prec + prior_prec.T)
    eig_i = np.linalg.eigvalsh(f_sym)
    if np.min(eig_i) <= 0.0:
        return 0.0
    sign_i, ld_i = np.linalg.slogdet(f_sym)
    sign_ip, ld_ip = np.linalg.slogdet(f_sym + p_sym)
    if sign_i <= 0 or sign_ip <= 0:
        return 0.0
    return float(math.exp(0.5 * (ld_i - ld_ip)))


def uniform_prior_precision(bounds: list[tuple[float, float]]) -> np.ndarray:
    """Precision matrix matching variance (b - a)^2 / 12 of Uniform(a, b)."""
    diag = [12.0 / ((b - a) ** 2) for a, b in bounds]
    return np.diag(np.array(diag, dtype=np.float64))


def roc_auc_from_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney ROC AUC."""
    diff = pos_scores[:, None] - neg_scores[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


@torch.no_grad()
def eval_viral_tree_at_thetas_fp32(
    shape_ens: EnsembleConditionalPointer,
    timing_ens: EnsembleTimingDecoder,
    tt: Timetree,
    thetas_full: np.ndarray,  # (G, theta_dim)
    shape_param_indices: tuple[int, ...],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (shape_ll, timing_ll) arrays of shape (G,) strictly in fp32."""
    g = len(thetas_full)
    s_ex = prepare_event_example(tt.seq, depth_norm=shape_ens.config.depth_norm)
    t_ex = prepare_timetree_example(tt, include_root_stem=True, depth_norm=timing_ens.config.depth_norm)
    s_ll = np.empty(g, dtype=np.float64)
    t_ll = np.empty(g, dtype=np.float64)
    th_shape = thetas_full[:, list(shape_param_indices)]
    for start in range(0, g, batch_size):
        end = min(start + batch_size, g)
        chunk = end - start
        sb = collate_events([s_ex] * chunk, dtype=torch.float32).to(device)
        tb = collate_timetrees([t_ex] * chunk, dtype=torch.float32).to(device)
        ts = torch.tensor(th_shape[start:end], device=device, dtype=torch.float32)
        tf = torch.tensor(thetas_full[start:end], device=device, dtype=torch.float32)
        s_ll[start:end] = shape_ens(sb, ts).double().cpu().numpy()
        t_ll[start:end] = timing_ens(tb, tf).double().cpu().numpy()
    return s_ll, t_ll


@torch.no_grad()
def eval_macro_grid_fp32(
    shape_ens: EnsembleConditionalPointer | None,
    timing_ens: EnsembleTimingDecoder,
    timetrees: list[Timetree],
    dimless_pts: np.ndarray,  # (S_d, d_dim)
    device: torch.device,
    tau_grid: int = 20,
    tau_log_halfwidth: float = math.log(20.0),
    shape_bs: int = 64,
    timing_bs: int = 256,
) -> dict[str, np.ndarray]:
    """Strictly fp32 macroevolution evaluation with Jeffreys timescale quadrature."""
    s_d, d_dim = dimless_pts.shape
    gl_x, gl_w = np.polynomial.legendre.leggauss(tau_grid)
    log_tau_offsets = tau_log_halfwidth * gl_x
    log_w_tau = np.log(0.5 * gl_w)
    log_w_dimless = -math.log(s_d)

    k_trees = len(timetrees)
    shape_ll = np.empty((k_trees, s_d), dtype=np.float64)
    timing_marg_ll = np.empty((k_trees, s_d), dtype=np.float64)

    for idx, tt in enumerate(timetrees):
        if shape_ens is None:
            shape_ll[idx, :] = neutral_joint_log_prob(tt.seq)
        else:
            s_ex = prepare_event_example(tt.seq, depth_norm=shape_ens.config.depth_norm)
            for start in range(0, s_d, shape_bs):
                end = min(start + shape_bs, s_d)
                sb = collate_events([s_ex] * (end - start), dtype=torch.float32).to(device)
                th_t = torch.tensor(dimless_pts[start:end], device=device, dtype=torch.float32)
                shape_ll[idx, start:end] = shape_ens(sb, th_t).double().cpu().numpy()

        crown_h = float(np.sum(tt.waiting_times))
        tau_hat = crown_h / max(math.log(tt.n_tips / 2.0), 0.1)
        tau_nodes = tau_hat * np.exp(log_tau_offsets)
        n_joint = s_d * tau_grid
        th_full = np.empty((n_joint, d_dim + 1), dtype=np.float64)
        th_full[:, :d_dim] = np.repeat(dimless_pts, tau_grid, axis=0)
        th_full[:, d_dim] = np.tile(tau_nodes, s_d)

        t_ex = prepare_timetree_example(tt, include_root_stem=False, depth_norm=timing_ens.config.depth_norm)
        t_ll_flat = np.empty(n_joint, dtype=np.float64)
        for start in range(0, n_joint, timing_bs):
            end = min(start + timing_bs, n_joint)
            tb = collate_timetrees([t_ex] * (end - start), dtype=torch.float32).to(device)
            th_t = torch.tensor(th_full[start:end], device=device, dtype=torch.float32)
            t_ll_flat[start:end] = timing_ens(tb, th_t).double().cpu().numpy()

        t_ll_mat = t_ll_flat.reshape(s_d, tau_grid)
        lw = t_ll_mat + log_w_tau[None, :]
        mx = np.max(lw, axis=1, keepdims=True)
        timing_marg_ll[idx] = mx[:, 0] + np.log(np.sum(np.exp(lw - mx), axis=1))

    tot_ll = shape_ll + timing_marg_ll
    # Per-tree marginal logZ
    def _lse_row(mat: np.ndarray) -> np.ndarray:
        m = np.max(mat, axis=1, keepdims=True)
        return m[:, 0] + np.log(np.sum(np.exp(mat - m), axis=1)) + log_w_dimless

    return {
        "shape_ll": shape_ll,
        "total_ll": tot_ll,
        "logZ_shape": _lse_row(shape_ll),
        "logZ_timed": _lse_row(tot_ll),
    }


def pooled_logZ(ll_mat: np.ndarray, K: int, n_groups: int, rng: np.random.Generator) -> np.ndarray:
    """Compute exact pooled logZ across K-tree groups (sampling without replacement per group)."""
    n_avail, s_d = ll_mat.shape
    log_w = -math.log(s_d)
    out = np.empty(n_groups, dtype=np.float64)
    for g in range(n_groups):
        idx = rng.choice(n_avail, size=K, replace=(K > n_avail))
        summed = np.sum(ll_mat[idx], axis=0)
        m = float(np.max(summed))
        out[g] = m + math.log(float(np.sum(np.exp(summed - m)))) + log_w
    return out


# =========================================================================
# STUDY 1: Louca-Pennell Exact 1D Congruence Ridge & 3x3 Neural Fisher Nullspace
# =========================================================================
def run_study1_congruence_bd(
    bd_shape: EnsembleConditionalPointer,
    bd_timing: EnsembleTimingDecoder,
    device: torch.device,
) -> dict[str, Any]:
    print("\n=== STUDY 1: Louca-Pennell Congruence Ridge & Fisher Nullspace (Frozen BD, fp32) ===", flush=True)
    rng = np.random.default_rng(101)
    r0_base, tau_base, rho_base = 2.5, 5.0, 0.25
    gamma_base = 1.0 / tau_base
    lam_base = r0_base * gamma_base
    psi_base = rho_base * gamma_base
    A = lam_base - gamma_base        # 0.30
    B = lam_base * psi_base          # 0.025

    def congruent_point(rho_p: float) -> tuple[float, float, float]:
        lam_p = 0.5 * (A + math.sqrt(A * A + 4.0 * B / rho_p))
        gam_p = lam_p - A
        return lam_p / gam_p, 1.0 / gam_p, rho_p

    # Exact analytical tangent vector d(R0, tau, rho)/drho at rho_base (via central finite diff 1e-6)
    eps_fd = 1e-6
    p_plus = np.array(congruent_point(rho_base + eps_fd))
    p_minus = np.array(congruent_point(rho_base - eps_fd))
    tangent = (p_plus - p_minus) / (2.0 * eps_fd)
    tangent_unit = tangent / np.linalg.norm(tangent)

    # Simulate M = 50 trees of n = 300 from base point
    n_trees, n_tips = 50, 300
    sim_trees = [simulate_bd(r0_base, tau_base, rho_base, n_tips, rng=rng) for _ in range(n_trees)]
    tts = [simulated_to_timetree(st) for st in sim_trees]

    # 1. Profile along exact 1D congruence curve rho' in [0.05, 0.65] (13 points)
    rho_grid = np.linspace(0.05, 0.65, 13)
    curve_thetas = np.array([congruent_point(float(rp)) for rp in rho_grid], dtype=np.float64)
    # Transverse curve: vary R0 in [1.5, 4.0] holding tau_base, rho_base fixed
    r0_trans = np.linspace(1.5, 4.0, 13)
    trans_thetas = np.column_stack([r0_trans, np.full(13, tau_base), np.full(13, rho_base)])

    exact_cong = np.zeros((n_trees, 13), dtype=np.float64)
    neural_cong_timed = np.zeros((n_trees, 13), dtype=np.float64)
    neural_cong_shape = np.zeros((n_trees, 13), dtype=np.float64)
    exact_trans = np.zeros((n_trees, 13), dtype=np.float64)
    neural_trans_timed = np.zeros((n_trees, 13), dtype=np.float64)

    for i, (st, tt) in enumerate(zip(sim_trees, tts)):
        s_c, t_c = eval_viral_tree_at_thetas_fp32(bd_shape, bd_timing, tt, curve_thetas, (0, 2), device)
        neural_cong_shape[i] = s_c
        neural_cong_timed[i] = s_c + t_c
        s_t, t_t = eval_viral_tree_at_thetas_fp32(bd_shape, bd_timing, tt, trans_thetas, (0, 2), device)
        neural_trans_timed[i] = s_t + t_t
        for j, (r0_j, tau_j, rho_j) in enumerate(curve_thetas):
            gam_j = 1.0 / tau_j
            exact_cong[i, j] = bd_unlabeled_timetree_log_density(
                st.event_times, st.seq.events, lam=r0_j * gam_j, gamma=gam_j, sampling_proba=rho_j, condition_on_n=True
            )
        for j, (r0_j, tau_j, rho_j) in enumerate(trans_thetas):
            gam_j = 1.0 / tau_j
            exact_trans[i, j] = bd_unlabeled_timetree_log_density(
                st.event_times, st.seq.events, lam=r0_j * gam_j, gamma=gam_j, sampling_proba=rho_j, condition_on_n=True
            )

    # Center each tree's log-likelihood curve at its base point
    base_idx_c = int(np.argmin(np.abs(rho_grid - rho_base)))
    exact_cong_delta = exact_cong - exact_cong[:, base_idx_c : base_idx_c + 1]
    neural_cong_delta = neural_cong_timed - neural_cong_timed[:, base_idx_c : base_idx_c + 1]
    neural_shape_delta = neural_cong_shape - neural_cong_shape[:, base_idx_c : base_idx_c + 1]

    base_idx_t = int(np.argmin(np.abs(r0_trans - r0_base)))
    exact_trans_delta = exact_trans - exact_trans[:, base_idx_t : base_idx_t + 1]
    neural_trans_delta = neural_trans_timed - neural_trans_timed[:, base_idx_t : base_idx_t + 1]

    # 2. Exact 3x3 fp32 Neural Fisher matrix at (R0, tau, rho) vs Exact Analytical 3x3 Fisher
    joint_bd = ShapeFirstTimetreeModel(bd_shape, bd_timing, shape_param_indices=(0, 2))
    theta_base = np.array([r0_base, tau_base, rho_base], dtype=np.float64)
    nf = nested_fisher_decomposition(joint_bd, tts, theta_base)

    # Exact analytical 3x3 outer-product Fisher via central finite differences (step 1e-5)
    scores_exact = np.zeros((n_trees, 3), dtype=np.float64)
    h_fd = 1e-5
    for i, st in enumerate(sim_trees):
        for d in range(3):
            tp = theta_base.copy(); tp[d] += h_fd
            tm = theta_base.copy(); tm[d] -= h_fd
            lp = bd_unlabeled_timetree_log_density(
                st.event_times, st.seq.events, lam=tp[0]/tp[1], gamma=1.0/tp[1], sampling_proba=tp[2], condition_on_n=True
            )
            lm = bd_unlabeled_timetree_log_density(
                st.event_times, st.seq.events, lam=tm[0]/tm[1], gamma=1.0/tm[1], sampling_proba=tm[2], condition_on_n=True
            )
            scores_exact[i, d] = (lp - lm) / (2.0 * h_fd)
    fisher_exact = (scores_exact.T @ scores_exact) / n_trees
    fisher_neural = 0.5 * (nf.fisher_total + nf.fisher_total.T)
    fisher_shape = 0.5 * (nf.fisher_shape + nf.fisher_shape.T)

    # Eigendecomposition of 3x3 Fisher (ascending order)
    evals_n, evecs_n = np.linalg.eigh(fisher_neural)
    evals_e, evecs_e = np.linalg.eigh(fisher_exact)
    cos_null_neural = float(abs(np.dot(evecs_n[:, 0], tangent_unit)))
    cos_null_exact = float(abs(np.dot(evecs_e[:, 0], tangent_unit)))

    # Standardized Fisher (in unit-box coordinates so eigenvalues are directly comparable)
    scales = np.array([
        PHYLODEEP_R0_BOUNDS[1] - PHYLODEEP_R0_BOUNDS[0],
        PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS[1] - PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS[0],
        PHYLODEEP_SAMPLING_PROBA_BOUNDS[1] - PHYLODEEP_SAMPLING_PROBA_BOUNDS[0],
    ], dtype=np.float64)
    S_mat = np.diag(scales)
    fn_std = S_mat @ fisher_neural @ S_mat
    fe_std = S_mat @ fisher_exact @ S_mat
    t_std = tangent / scales
    t_std /= np.linalg.norm(t_std)
    ev_n_std, vec_n_std = np.linalg.eigh(fn_std)
    ev_e_std, vec_e_std = np.linalg.eigh(fe_std)
    cos_std_neural = float(abs(np.dot(vec_n_std[:, 0], t_std)))
    cos_std_exact = float(abs(np.dot(vec_e_std[:, 0], t_std)))

    # Parag Information Ratio Omega: 3D unidentifiable vs 2D identifiable (rho fixed)
    P3 = uniform_prior_precision([PHYLODEEP_R0_BOUNDS, PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS, PHYLODEEP_SAMPLING_PROBA_BOUNDS])
    P2 = P3[:2, :2]
    omega_3d_exact = parag_omega(fisher_exact, P3)
    omega_3d_neural = parag_omega(fisher_neural, P3)
    omega_2d_exact = parag_omega(fisher_exact[:2, :2], P2)
    omega_2d_neural = parag_omega(fisher_neural[:2, :2], P2)

    print(f"  Exact congruence curve max |Delta LL| (50 trees, 13 pts): {np.max(np.abs(exact_cong_delta)):.3e} nats", flush=True)
    print(f"  Neural congruence curve mean |Delta LL| (timed): {np.mean(np.abs(neural_cong_delta)):.3f} nats (shape: {np.mean(np.abs(neural_shape_delta)):.3f})", flush=True)
    print(f"  Transverse R0 curve mean |Delta LL| (exact vs neural): {np.mean(np.abs(exact_trans_delta)):.2f} vs {np.mean(np.abs(neural_trans_delta)):.2f} nats", flush=True)
    print(f"  Exact 3x3 std-Fisher eigenvalues:  {ev_e_std.tolist()} | cos(v_min, tangent) = {cos_std_exact:.6f}", flush=True)
    print(f"  Neural 3x3 std-Fisher eigenvalues: {ev_n_std.tolist()} | cos(v_min, tangent) = {cos_std_neural:.6f}", flush=True)
    print(f"  Neural 3x3 raw-Fisher cos(v_min, tangent) = {cos_null_neural:.6f} (exact: {cos_null_exact:.6f})", flush=True)
    print(f"  Parag Omega 3D (unknown rho): exact={omega_3d_exact:.5f}, neural={omega_3d_neural:.5f}", flush=True)
    print(f"  Parag Omega 2D (known rho):   exact={omega_2d_exact:.5f}, neural={omega_2d_neural:.5f}", flush=True)

    return {
        "base_theta": [r0_base, tau_base, rho_base],
        "n_tips": n_tips,
        "n_trees": n_trees,
        "rho_grid": rho_grid.tolist(),
        "curve_thetas": curve_thetas.tolist(),
        "exact_cong_max_abs_delta": float(np.max(np.abs(exact_cong_delta))),
        "neural_cong_mean_abs_delta_timed": float(np.mean(np.abs(neural_cong_delta))),
        "neural_cong_mean_delta_profile": np.mean(neural_cong_delta, axis=0).tolist(),
        "neural_cong_sd_delta_profile": np.std(neural_cong_delta, axis=0).tolist(),
        "neural_cong_mean_abs_delta_shape": float(np.mean(np.abs(neural_shape_delta))),
        "exact_trans_mean_delta_profile": np.mean(exact_trans_delta, axis=0).tolist(),
        "neural_trans_mean_delta_profile": np.mean(neural_trans_delta, axis=0).tolist(),
        "fisher_exact": fisher_exact.tolist(),
        "fisher_neural": fisher_neural.tolist(),
        "fisher_shape": fisher_shape.tolist(),
        "std_evals_exact": ev_e_std.tolist(),
        "std_evals_neural": ev_n_std.tolist(),
        "cos_null_std_exact": cos_std_exact,
        "cos_null_std_neural": cos_std_neural,
        "cos_null_raw_exact": cos_null_exact,
        "cos_null_raw_neural": cos_null_neural,
        "omega_3d_exact": omega_3d_exact,
        "omega_3d_neural": omega_3d_neural,
        "omega_2d_exact": omega_2d_exact,
        "omega_2d_neural": omega_2d_neural,
    }


# =========================================================================
# STUDY 2: Exact Neyman-Pearson LRT Efficiency vs Frozen TimetreeLM BD
# =========================================================================
def run_study2_np_efficiency(
    bd_shape: EnsembleConditionalPointer,
    bd_timing: EnsembleTimingDecoder,
    device: torch.device,
) -> dict[str, Any]:
    print("\n=== STUDY 2: Exact Neyman-Pearson Efficiency vs Frozen TimetreeLM BD (fp32) ===", flush=True)
    rng = np.random.default_rng(202)
    r0_0, tau_0, rho_0 = 2.0, 4.0, 0.25
    etas = [0.05, 0.10, 0.15, 0.25]
    n_list = [100, 200, 350, 500]
    m_trees = 150  # per hypothesis

    rows = []
    for n_tips in n_list:
        st0 = [simulate_bd(r0_0, tau_0, rho_0, n_tips, rng=rng) for _ in range(m_trees)]
        tt0 = [simulated_to_timetree(s) for s in st0]
        # Pre-evaluate H0 trees at H0 and all H1 points in one pass
        thetas_all = np.array([[r0_0 * (1.0 + e), tau_0, rho_0] for e in [0.0] + etas], dtype=np.float64)
        exact0 = np.zeros((m_trees, len(thetas_all)))
        neural0 = np.zeros((m_trees, len(thetas_all)))
        for i, (st, tt) in enumerate(zip(st0, tt0)):
            s_ll, t_ll = eval_viral_tree_at_thetas_fp32(bd_shape, bd_timing, tt, thetas_all, (0, 2), device)
            neural0[i] = s_ll + t_ll
            for j, (r0_j, tau_j, rho_j) in enumerate(thetas_all):
                exact0[i, j] = bd_unlabeled_timetree_log_density(
                    st.event_times, st.seq.events, lam=r0_j / tau_j, gamma=1.0 / tau_j, sampling_proba=rho_j, condition_on_n=True
                )

        for e_idx, eta in enumerate(etas):
            r0_1 = r0_0 * (1.0 + eta)
            st1 = [simulate_bd(r0_1, tau_0, rho_0, n_tips, rng=rng) for _ in range(m_trees)]
            tt1 = [simulated_to_timetree(s) for s in st1]
            pair_th = np.array([[r0_0, tau_0, rho_0], [r0_1, tau_0, rho_0]], dtype=np.float64)
            lr_exact_0 = exact0[:, e_idx + 1] - exact0[:, 0]
            lr_neural_0 = neural0[:, e_idx + 1] - neural0[:, 0]
            lr_exact_1 = np.empty(m_trees)
            lr_neural_1 = np.empty(m_trees)
            for i, (st, tt) in enumerate(zip(st1, tt1)):
                s_ll, t_ll = eval_viral_tree_at_thetas_fp32(bd_shape, bd_timing, tt, pair_th, (0, 2), device)
                lr_neural_1[i] = (s_ll[1] + t_ll[1]) - (s_ll[0] + t_ll[0])
                lp0 = bd_unlabeled_timetree_log_density(
                    st.event_times, st.seq.events, lam=r0_0 / tau_0, gamma=1.0 / tau_0, sampling_proba=rho_0, condition_on_n=True
                )
                lp1 = bd_unlabeled_timetree_log_density(
                    st.event_times, st.seq.events, lam=r0_1 / tau_0, gamma=1.0 / tau_0, sampling_proba=rho_0, condition_on_n=True
                )
                lr_exact_1[i] = lp1 - lp0

            # Calibration at exact 5% empirical null quantile (Davis et al. 2013)
            c_exact = float(np.quantile(lr_exact_0, 0.95))
            c_neural = float(np.quantile(lr_neural_0, 0.95))
            pow_exact = float(np.mean(lr_exact_1 > c_exact))
            pow_neural = float(np.mean(lr_neural_1 > c_neural))
            auc_exact = roc_auc_from_scores(lr_exact_1, lr_exact_0)
            auc_neural = roc_auc_from_scores(lr_neural_1, lr_neural_0)
            # Symmetric Bayes accuracy (threshold 0)
            acc_exact = 0.5 * (float(np.mean(lr_exact_0 <= 0.0)) + float(np.mean(lr_exact_1 > 0.0)))
            acc_neural = 0.5 * (float(np.mean(lr_neural_0 <= 0.0)) + float(np.mean(lr_neural_1 > 0.0)))
            corr_lr = float(np.corrcoef(
                np.concatenate([lr_exact_0, lr_exact_1]),
                np.concatenate([lr_neural_0, lr_neural_1]),
            )[0, 1])
            row = {
                "n_tips": n_tips,
                "eta": eta,
                "pow05_exact": pow_exact,
                "pow05_neural": pow_neural,
                "auc_exact": auc_exact,
                "auc_neural": auc_neural,
                "bayes_acc_exact": acc_exact,
                "bayes_acc_neural": acc_neural,
                "lr_corr": corr_lr,
                "kl_exact_est": float(np.mean(lr_exact_1)),
                "kl_neural_est": float(np.mean(lr_neural_1)),
            }
            rows.append(row)
            print(
                f"  n={n_tips:3d}, eta={eta:4.2f} | Pow@5%: exact={pow_exact:.3f}, neural={pow_neural:.3f} | "
                f"AUC: {auc_exact:.3f} vs {auc_neural:.3f} | Acc: {acc_exact:.3f} vs {acc_neural:.3f} | r(LR)={corr_lr:.4f}",
                flush=True,
            )
    return {"base": [r0_0, tau_0, rho_0], "m_trees": m_trees, "rows": rows}


# =========================================================================
# STUDY 3: Macroevolution Power Curves, Multi-K, Fisher/Parag-Omega & Misspec
# =========================================================================
def run_study3_macro(device: torch.device) -> dict[str, Any]:
    print("\n=== STUDY 3: Macroevolution Power Curves, Fisher/Parag-Omega & Misspecification (fp32) ===", flush=True)
    crbd_timing = load_timing_ens(MACRO_BASE, "CRBD_iso_timing", device)
    dd_timing = load_timing_ens(MACRO_BASE, "DD_iso_timing", device)
    clads_shape = load_shape_ens(MACRO_BASE, "ClaDS_iso_shape", device)
    clads_timing = load_timing_ens(MACRO_BASE, "ClaDS_iso_timing", device)
    ads_shape = load_shape_ens(ADS_BASE, "ADS_iso_shape", device)
    ads_timing = load_timing_ens(ADS_BASE, "ADS_iso_timing", device)

    # Sobol grids matching paper (CRBD: 32, DD: 64, ClaDS: 192, ADS: 128)
    def sobol_grid(bounds, n_pts, seed=0):
        sampler = qmc.Sobol(d=len(bounds), scramble=True, seed=seed)
        u = sampler.random(n_pts)
        return qmc.scale(u, [b[0] for b in bounds], [b[1] for b in bounds])

    g_crbd = sobol_grid([(0.0, 0.85)], 32, seed=1)
    g_dd = sobol_grid([(0.0, 0.50), (0.30, 0.98)], 64, seed=2)
    g_clads = sobol_grid([(0.05, 0.90), (0.40, 1.15), (0.0, 0.75)], 192, seed=3)
    g_ads = sobol_grid([(0.25, 1.35), (0.0, 0.75)], 128, seed=4)

    rng = np.random.default_rng(303)
    n_list = [50, 100, 200, 500]
    m_trees = 60

    clads_sigmas = [0.0, 0.15, 0.30, 0.45, 0.65]  # 0.0 = null CRBD(eps=0.20)
    ads_phis = [0.40, 0.65, 0.85, 1.00, 1.25]     # 1.00 = null CRBD(eps=0.20)

    clads_power_rows = []
    ads_power_rows = []
    clads_vs_ads_rows = []
    misspec_out: dict[str, Any] = {}

    for n_tips in n_list:
        print(f"  -- Macro n={n_tips} --", flush=True)
        # Null CRBD trees (eps=0.20)
        tt_null = [simulate_crbd(1.0, 0.20, n_tips, rng=rng) for _ in range(m_trees)]
        ev_null_crbd = eval_macro_grid_fp32(None, crbd_timing, tt_null, g_crbd, device)
        ev_null_clads = eval_macro_grid_fp32(clads_shape, clads_timing, tt_null, g_clads, device)
        ev_null_ads = eval_macro_grid_fp32(ads_shape, ads_timing, tt_null, g_ads, device)

        bf_null_clads_t = ev_null_clads["logZ_timed"] - ev_null_crbd["logZ_timed"]
        bf_null_clads_s = ev_null_clads["logZ_shape"] - ev_null_crbd["logZ_shape"]
        c05_clads_t = float(np.quantile(bf_null_clads_t, 0.95))
        c05_clads_s = float(np.quantile(bf_null_clads_s, 0.95))

        bf_null_ads_t = ev_null_ads["logZ_timed"] - ev_null_crbd["logZ_timed"]
        bf_null_ads_s = ev_null_ads["logZ_shape"] - ev_null_crbd["logZ_shape"]
        c05_ads_t = float(np.quantile(bf_null_ads_t, 0.95))
        c05_ads_s = float(np.quantile(bf_null_ads_s, 0.95))

        # 3a. ClaDS vs CRBD sweep
        tt_clads_45 = None
        ev_c45_clads = None
        ev_c45_ads = None
        for sig in clads_sigmas:
            if sig == 0.0:
                ev_c, ev_l = ev_null_crbd, ev_null_clads
                tts_cur = tt_null
            else:
                tts_cur = [simulate_clads(1.0, sig, 0.85, 0.20, n_tips, rng=rng) for _ in range(m_trees)]
                ev_c = eval_macro_grid_fp32(None, crbd_timing, tts_cur, g_crbd, device)
                ev_l = eval_macro_grid_fp32(clads_shape, clads_timing, tts_cur, g_clads, device)
            bf_t = ev_l["logZ_timed"] - ev_c["logZ_timed"]
            bf_s = ev_l["logZ_shape"] - ev_c["logZ_shape"]
            # Multi-K=5 pooled power (40 random 5-tree pools)
            bf_t_k5 = pooled_logZ(ev_l["total_ll"], 5, 60, rng) - pooled_logZ(ev_c["total_ll"], 5, 60, rng)
            bf_s_k5 = pooled_logZ(ev_l["shape_ll"], 5, 60, rng) - pooled_logZ(ev_c["shape_ll"], 5, 60, rng)
            row = {
                "n_tips": n_tips,
                "sigma": sig,
                "pow_bf10_timed": float(np.mean(bf_t > math.log(10.0))),
                "pow_bf10_shape": float(np.mean(bf_s > math.log(10.0))),
                "pow_cal05_timed": float(np.mean(bf_t > c05_clads_t)),
                "pow_cal05_shape": float(np.mean(bf_s > c05_clads_s)),
                "pow_k5_bf10_timed": float(np.mean(bf_t_k5 > math.log(10.0))),
                "pow_k5_bf10_shape": float(np.mean(bf_s_k5 > math.log(10.0))),
                "mean_logBF_timed": float(np.mean(bf_t)),
                "mean_logBF_shape": float(np.mean(bf_s)),
                "c05_timed": c05_clads_t,
                "c05_shape": c05_clads_s,
            }
            clads_power_rows.append(row)
            print(
                f"    ClaDS(sig={sig:.2f}) vs CRBD: Pow@BF10 T={row['pow_bf10_timed']:.2f}/S={row['pow_bf10_shape']:.2f} | "
                f"Cal5% T={row['pow_cal05_timed']:.2f}/S={row['pow_cal05_shape']:.2f} | K=5 T={row['pow_k5_bf10_timed']:.2f} | meanBF={row['mean_logBF_timed']:.2f}",
                flush=True,
            )
            if abs(sig - 0.45) < 1e-6:
                tt_clads_45 = tts_cur
                ev_c45_clads = ev_l
                ev_c45_ads = eval_macro_grid_fp32(ads_shape, ads_timing, tts_cur, g_ads, device)
                if n_tips == 200:
                    # Misspecification audit (Rabosky & Goldberg 2015 / Louca & Pennell 2021)
                    ev_c45_dd = eval_macro_grid_fp32(None, dd_timing, tts_cur, g_dd, device)
                    bf_dd_vs_crbd = ev_c45_dd["logZ_timed"] - ev_c["logZ_timed"]
                    colless_null = np.array([colless_index(t.seq, normalized=True) for t in tt_null])
                    colless_c45 = np.array([colless_index(t.seq, normalized=True) for t in tts_cur])
                    q95_colless = float(np.quantile(colless_null, 0.95))
                    misspec_out = {
                        "n_tips": 200,
                        "true_model": "ClaDS(sigma=0.45, alpha=0.85, eps=0.20)",
                        "homog_dd_favored_bf10_rate": float(np.mean(bf_dd_vs_crbd > math.log(10.0))),
                        "homog_dd_favored_bf0_rate": float(np.mean(bf_dd_vs_crbd > 0.0)),
                        "mean_logBF_dd_vs_crbd": float(np.mean(bf_dd_vs_crbd)),
                        "colless_reject_95_rate": float(np.mean(colless_c45 > q95_colless)),
                        "clads_vs_best_homog_bf10_timed": float(np.mean((ev_l["logZ_timed"] - np.maximum(ev_c["logZ_timed"], ev_c45_dd["logZ_timed"])) > math.log(10.0))),
                        "clads_vs_best_homog_bf10_shape": float(np.mean((ev_l["logZ_shape"] - ev_c["logZ_shape"]) > math.log(10.0))),
                    }
                    print(f"    [Misspec n=200 ClaDS under CRBD/DD only]: DD>CRBD(BF>0)={misspec_out['homog_dd_favored_bf0_rate']:.2f}, BF>10={misspec_out['homog_dd_favored_bf10_rate']:.2f}, Colless95={misspec_out['colless_reject_95_rate']:.2f}, ClaDS>Homog={misspec_out['clads_vs_best_homog_bf10_timed']:.2f}", flush=True)

        # 3b. ADS vs CRBD sweep
        ev_a65_ads = None
        ev_a65_clads = None
        for phi in ads_phis:
            if abs(phi - 1.0) < 1e-6:
                ev_c, ev_a = ev_null_crbd, ev_null_ads
                tts_cur = tt_null
            else:
                tts_cur = [simulate_ads(1.0, phi, 0.20, n_tips, rng=rng) for _ in range(m_trees)]
                ev_c = eval_macro_grid_fp32(None, crbd_timing, tts_cur, g_crbd, device)
                ev_a = eval_macro_grid_fp32(ads_shape, ads_timing, tts_cur, g_ads, device)
            bf_t = ev_a["logZ_timed"] - ev_c["logZ_timed"]
            bf_s = ev_a["logZ_shape"] - ev_c["logZ_shape"]
            row = {
                "n_tips": n_tips,
                "phi_s": phi,
                "pow_bf10_timed": float(np.mean(bf_t > math.log(10.0))),
                "pow_bf10_shape": float(np.mean(bf_s > math.log(10.0))),
                "pow_cal05_timed": float(np.mean(bf_t > c05_ads_t)),
                "pow_cal05_shape": float(np.mean(bf_s > c05_ads_s)),
                "mean_logBF_timed": float(np.mean(bf_t)),
                "mean_logBF_shape": float(np.mean(bf_s)),
            }
            ads_power_rows.append(row)
            print(
                f"    ADS(phi={phi:.2f}) vs CRBD:  Pow@BF10 T={row['pow_bf10_timed']:.2f}/S={row['pow_bf10_shape']:.2f} | "
                f"Cal5% T={row['pow_cal05_timed']:.2f}/S={row['pow_cal05_shape']:.2f} | meanBF={row['mean_logBF_timed']:.2f}",
                flush=True,
            )
            if abs(phi - 0.65) < 1e-6:
                ev_a65_ads = ev_a
                ev_a65_clads = eval_macro_grid_fp32(clads_shape, clads_timing, tts_cur, g_clads, device)

        # 3c. Head-to-head ClaDS(0.45) vs ADS(0.65)
        assert ev_c45_clads is not None and ev_c45_ads is not None and ev_a65_ads is not None and ev_a65_clads is not None
        acc_t = 0.5 * (
            float(np.mean(ev_c45_clads["logZ_timed"] > ev_c45_ads["logZ_timed"]))
            + float(np.mean(ev_a65_ads["logZ_timed"] > ev_a65_clads["logZ_timed"]))
        )
        acc_s = 0.5 * (
            float(np.mean(ev_c45_clads["logZ_shape"] > ev_c45_ads["logZ_shape"]))
            + float(np.mean(ev_a65_ads["logZ_shape"] > ev_a65_clads["logZ_shape"]))
        )
        clads_vs_ads_rows.append({"n_tips": n_tips, "acc_timed": acc_t, "acc_shape": acc_s})
        print(f"    ClaDS(0.45) vs ADS(0.65) 2-way acc: timed={acc_t:.3f}, shape={acc_s:.3f}", flush=True)

    # 3d. fp32 Nested Fisher & Parag Information Ratio Omega vs n for ClaDS and ADS
    print("  -- Macro fp32 Fisher & Parag Omega vs n --", flush=True)
    fisher_omega_rows = []
    joint_clads = ShapeFirstTimetreeModel(clads_shape, clads_timing, shape_param_indices=(0, 1, 2))
    joint_ads = ShapeFirstTimetreeModel(ads_shape, ads_timing, shape_param_indices=(0, 1))
    P_clads = uniform_prior_precision([(0.05, 0.90), (0.40, 1.15), (0.0, 0.75)])
    P_ads = uniform_prior_precision([(0.25, 1.35), (0.0, 0.75)])

    def schur_profile_last(fisher: np.ndarray) -> np.ndarray:
        f = 0.5 * (fisher + fisher.T)
        d = float(f[-1, -1])
        if d <= 0.0:
            return f[:-1, :-1].copy()
        s = f[:-1, :-1] - (f[:-1, -1:] @ f[-1:, :-1]) / d
        return 0.5 * (s + s.T)

    for n_tips in n_list:
        tts_cl = [simulate_clads(1.0, 0.45, 0.80, 0.25, n_tips, rng=rng) for _ in range(100)]
        nf_cl = nested_fisher_decomposition(joint_clads, tts_cl, np.array([0.45, 0.80, 0.25, 1.0]))
        f_cl_schur = schur_profile_last(nf_cl.fisher_total)
        om_cl_t = parag_omega(f_cl_schur, P_clads)
        om_cl_s = parag_omega(nf_cl.fisher_shape[:3, :3], P_clads)
        om_cl_per = [float(math.sqrt(max(f_cl_schur[k, k], 0.0) / (max(f_cl_schur[k, k], 0.0) + P_clads[k, k]))) for k in range(3)]

        tts_ad = [simulate_ads(1.0, 0.60, 0.25, n_tips, rng=rng) for _ in range(100)]
        nf_ad = nested_fisher_decomposition(joint_ads, tts_ad, np.array([0.60, 0.25, 1.0]))
        f_ad_schur = schur_profile_last(nf_ad.fisher_total)
        om_ad_t = parag_omega(f_ad_schur, P_ads)
        om_ad_s = parag_omega(nf_ad.fisher_shape[:2, :2], P_ads)
        om_ad_per = [float(math.sqrt(max(f_ad_schur[k, k], 0.0) / (max(f_ad_schur[k, k], 0.0) + P_ads[k, k]))) for k in range(2)]

        row = {
            "n_tips": n_tips,
            "clads_omega_timed": om_cl_t,
            "clads_omega_shape": om_cl_s,
            "clads_omega_per_param": dict(zip(["sigma", "alpha", "turnover"], om_cl_per)),
            "clads_shape_frac": dict(zip(["sigma", "alpha", "turnover", "tau"], nf_cl.shape_fraction_diag.tolist())),
            "clads_diag_total": np.diag(nf_cl.fisher_total).tolist(),
            "ads_omega_timed": om_ad_t,
            "ads_omega_shape": om_ad_s,
            "ads_omega_per_param": dict(zip(["phi_s", "turnover"], om_ad_per)),
            "ads_shape_frac": dict(zip(["phi_s", "turnover", "tau"], nf_ad.shape_fraction_diag.tolist())),
            "ads_diag_total": np.diag(nf_ad.fisher_total).tolist(),
        }
        fisher_omega_rows.append(row)
        print(
            f"    n={n_tips:3d} | ClaDS Omega(3D): T={om_cl_t:.3f}/S={om_cl_s:.3f} (sig={om_cl_per[0]:.2f}, alf={om_cl_per[1]:.2f}, eps={om_cl_per[2]:.2f}) | "
            f"ADS Omega(2D): T={om_ad_t:.3f}/S={om_ad_s:.3f} (phi={om_ad_per[0]:.2f}, eps={om_ad_per[1]:.2f})",
            flush=True,
        )

    return {
        "clads_power": clads_power_rows,
        "ads_power": ads_power_rows,
        "clads_vs_ads": clads_vs_ads_rows,
        "fisher_omega": fisher_omega_rows,
        "misspec": misspec_out,
    }


# =========================================================================
# STUDY 4: Viral Phylodynamics Power Curves & Parag Omega vs n
# =========================================================================
def run_study4_viral(
    bd_shape: EnsembleConditionalPointer,
    bd_timing: EnsembleTimingDecoder,
    device: torch.device,
    *,
    viral_a_ckpt_dir: Path = VIRAL_A_BASE,
    viral_b_ckpt_dir: Path = VIRAL_B_BASE,
) -> dict[str, Any]:
    print("\n=== STUDY 4: Viral Phylodynamics Power Curves & Parag Omega vs n (fp32) ===", flush=True)
    bdei_shape = load_shape_ens(viral_a_ckpt_dir, "BDEI_shape", device)
    bdei_timing = load_timing_ens(viral_b_ckpt_dir, "BDEI_timing", device)
    bdss_shape = load_shape_ens(viral_a_ckpt_dir, "BDSS_shape", device)
    bdss_timing = load_timing_ens(viral_b_ckpt_dir, "BDSS_timing", device)

    rng = np.random.default_rng(404)
    r0_0, tau_0, rho_0 = 2.5, 4.0, 0.25
    n_list = [200, 350, 500]
    m_trees = 50

    # Fixed Sobol+GL grids for viral marginal logZ (known rho_0 = 0.25)
    gl_x, gl_w = np.polynomial.legendre.leggauss(12)
    tau_nodes = 0.5 * (10.0 - 1.0) * gl_x + 0.5 * (10.0 + 1.0)
    log_w_tau = np.log(0.5 * gl_w)

    def make_viral_grid(dimless_bounds, n_dimless, seed):
        u = qmc.Sobol(d=len(dimless_bounds), scramble=True, seed=seed).random(n_dimless)
        dpts = qmc.scale(u, [b[0] for b in dimless_bounds], [b[1] for b in dimless_bounds])
        return dpts

    g_bd = make_viral_grid([PHYLODEEP_R0_BOUNDS], 32, seed=11)
    g_bdei = make_viral_grid([PHYLODEEP_R0_BOUNDS, PHYLODEEP_INCUBATION_RATIO_BOUNDS], 96, seed=12)
    g_bdss = make_viral_grid([PHYLODEEP_R0_BOUNDS, PHYLODEEP_X_TRANSMISSION_BOUNDS, PHYLODEEP_FRACTION_SS_BOUNDS], 128, seed=13)

    @torch.no_grad()
    def eval_viral_logZ(shape_ens, timing_ens, tts, dpts, shape_idx):
        s_d = len(dpts)
        k_t = len(tts)
        logZ_s = np.empty(k_t)
        logZ_t = np.empty(k_t)
        # Build shape-only theta array (with dummy tau=1.0 then slice shape_idx)
        d_extra = dpts.shape[1] - 1
        th_shape_only = np.empty((s_d, 2 + d_extra), dtype=np.float64)
        th_shape_only[:, 0] = dpts[:, 0]
        if d_extra > 0:
            th_shape_only[:, 1 : 1 + d_extra] = dpts[:, 1:]
        th_shape_only[:, -1] = rho_0

        # Build joint grid (s_d * 12, 3 + d_extra)
        n_joint = s_d * len(tau_nodes)
        th_joint = np.empty((n_joint, 3 + d_extra), dtype=np.float64)
        th_joint[:, 0] = np.repeat(dpts[:, 0], len(tau_nodes))
        th_joint[:, 1] = np.tile(tau_nodes, s_d)
        if d_extra > 0:
            th_joint[:, 2 : 2 + d_extra] = np.repeat(dpts[:, 1:], len(tau_nodes), axis=0)
        th_joint[:, -1] = rho_0

        for idx, tt in enumerate(tts):
            s_ex = prepare_event_example(tt.seq, depth_norm=shape_ens.config.depth_norm)
            t_ex = prepare_timetree_example(tt, include_root_stem=True, depth_norm=timing_ens.config.depth_norm)
            s_ll = np.empty(s_d)
            for st in range(0, s_d, 64):
                en = min(st + 64, s_d)
                sb = collate_events([s_ex] * (en - st), dtype=torch.float32).to(device)
                ts = torch.tensor(th_shape_only[st:en], device=device, dtype=torch.float32)
                s_ll[st:en] = shape_ens(sb, ts).double().cpu().numpy()

            t_ll_flat = np.empty(n_joint)
            for st in range(0, n_joint, 256):
                en = min(st + 256, n_joint)
                tb = collate_timetrees([t_ex] * (en - st), dtype=torch.float32).to(device)
                tf = torch.tensor(th_joint[st:en], device=device, dtype=torch.float32)
                t_ll_flat[st:en] = timing_ens(tb, tf).double().cpu().numpy()

            t_ll_mat = t_ll_flat.reshape(s_d, len(tau_nodes))
            lw_t = t_ll_mat + log_w_tau[None, :]
            mx_t = np.max(lw_t, axis=1, keepdims=True)
            t_marg = mx_t[:, 0] + np.log(np.sum(np.exp(lw_t - mx_t), axis=1))
            tot = s_ll + t_marg

            ms = float(np.max(s_ll))
            logZ_s[idx] = ms + math.log(float(np.sum(np.exp(s_ll - ms)))) - math.log(s_d)
            mt = float(np.max(tot))
            logZ_t[idx] = mt + math.log(float(np.sum(np.exp(tot - mt)))) - math.log(s_d)
        return logZ_s, logZ_t

    bdei_rows = []
    bdss_rows = []
    fisher_rows = []
    joint_bdei = ShapeFirstTimetreeModel(bdei_shape, bdei_timing, shape_param_indices=(0, 2, 3))
    joint_bdss = ShapeFirstTimetreeModel(bdss_shape, bdss_timing, shape_param_indices=(0, 2, 3, 4))
    P_bdei = uniform_prior_precision([PHYLODEEP_R0_BOUNDS, PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS, PHYLODEEP_INCUBATION_RATIO_BOUNDS])
    P_bdss = uniform_prior_precision([PHYLODEEP_R0_BOUNDS, PHYLODEEP_INFECTIOUS_PERIOD_BOUNDS, PHYLODEEP_X_TRANSMISSION_BOUNDS, PHYLODEEP_FRACTION_SS_BOUNDS])

    for n_tips in n_list:
        print(f"  -- Viral n={n_tips} --", flush=True)
        tt_bd = [simulated_to_timetree(simulate_bd(r0_0, tau_0, rho_0, n_tips, rng=rng)) for _ in range(m_trees)]
        z_bd_s, z_bd_t = eval_viral_logZ(bd_shape, bd_timing, tt_bd, g_bd, (0, 2))
        z_bd_as_bdei_s, z_bd_as_bdei_t = eval_viral_logZ(bdei_shape, bdei_timing, tt_bd, g_bdei, (0, 2, 3))
        z_bd_as_bdss_s, z_bd_as_bdss_t = eval_viral_logZ(bdss_shape, bdss_timing, tt_bd, g_bdss, (0, 2, 3, 4))
        c05_bdei_t = float(np.quantile(z_bd_as_bdei_t - z_bd_t, 0.95))
        c05_bdei_s = float(np.quantile(z_bd_as_bdei_s - z_bd_s, 0.95))
        c05_bdss_t = float(np.quantile(z_bd_as_bdss_t - z_bd_t, 0.95))
        c05_bdss_s = float(np.quantile(z_bd_as_bdss_s - z_bd_s, 0.95))

        for inc_ratio in [0.5, 1.0, 2.0, 4.0]:
            inc_period = tau_0 * inc_ratio
            tts = [simulated_to_timetree(simulate_bdei(r0_0, tau_0, inc_period, rho_0, n_tips, rng=rng)) for _ in range(m_trees)]
            z0_s, z0_t = eval_viral_logZ(bd_shape, bd_timing, tts, g_bd, (0, 2))
            z1_s, z1_t = eval_viral_logZ(bdei_shape, bdei_timing, tts, g_bdei, (0, 2, 3))
            bf_t, bf_s = z1_t - z0_t, z1_s - z0_s
            row = {
                "n_tips": n_tips,
                "inc_ratio": inc_ratio,
                "pow_bf10_timed": float(np.mean(bf_t > math.log(10.0))),
                "pow_bf10_shape": float(np.mean(bf_s > math.log(10.0))),
                "pow_cal05_timed": float(np.mean(bf_t > c05_bdei_t)),
                "pow_cal05_shape": float(np.mean(bf_s > c05_bdei_s)),
                "mean_logBF_timed": float(np.mean(bf_t)),
                "mean_logBF_shape": float(np.mean(bf_s)),
            }
            bdei_rows.append(row)
            print(f"    BDEI(ratio={inc_ratio:.1f}) vs BD: Pow@BF10 T={row['pow_bf10_timed']:.2f}/S={row['pow_bf10_shape']:.2f} | Cal5% T={row['pow_cal05_timed']:.2f}/S={row['pow_cal05_shape']:.2f}", flush=True)

        for x_ss in [3.5, 5.0, 7.0, 9.0]:
            tts = [simulated_to_timetree(simulate_bdss(r0_0, tau_0, x_ss, 0.10, rho_0, n_tips, rng=rng)) for _ in range(m_trees)]
            z0_s, z0_t = eval_viral_logZ(bd_shape, bd_timing, tts, g_bd, (0, 2))
            z1_s, z1_t = eval_viral_logZ(bdss_shape, bdss_timing, tts, g_bdss, (0, 2, 3, 4))
            bf_t, bf_s = z1_t - z0_t, z1_s - z0_s
            row = {
                "n_tips": n_tips,
                "x_ss": x_ss,
                "pow_bf10_timed": float(np.mean(bf_t > math.log(10.0))),
                "pow_bf10_shape": float(np.mean(bf_s > math.log(10.0))),
                "pow_cal05_timed": float(np.mean(bf_t > c05_bdss_t)),
                "pow_cal05_shape": float(np.mean(bf_s > c05_bdss_s)),
                "mean_logBF_timed": float(np.mean(bf_t)),
                "mean_logBF_shape": float(np.mean(bf_s)),
            }
            bdss_rows.append(row)
            print(f"    BDSS(X_ss={x_ss:.1f}) vs BD:  Pow@BF10 T={row['pow_bf10_timed']:.2f}/S={row['pow_bf10_shape']:.2f} | Cal5% T={row['pow_cal05_timed']:.2f}/S={row['pow_cal05_shape']:.2f}", flush=True)

        # Fisher & Parag Omega at canonical points (known rho_0=0.25)
        tts_ei = [simulated_to_timetree(simulate_bdei(2.5, 4.0, 4.0, 0.25, n_tips, rng=rng)) for _ in range(40)]
        nf_ei = nested_fisher_decomposition(joint_bdei, tts_ei, np.array([2.5, 4.0, 1.0, 0.25]))
        om_ei = parag_omega(nf_ei.fisher_total[:3, :3], P_bdei)
        om_ei_per = [float(math.sqrt(max(nf_ei.fisher_total[k, k], 0.0) / (max(nf_ei.fisher_total[k, k], 0.0) + P_bdei[k, k]))) for k in range(3)]

        tts_ss = [simulated_to_timetree(simulate_bdss(2.5, 4.0, 6.0, 0.10, 0.25, n_tips, rng=rng)) for _ in range(40)]
        nf_ss = nested_fisher_decomposition(joint_bdss, tts_ss, np.array([2.5, 4.0, 6.0, 0.10, 0.25]))
        om_ss = parag_omega(nf_ss.fisher_total[:4, :4], P_bdss)
        om_ss_per = [float(math.sqrt(max(nf_ss.fisher_total[k, k], 0.0) / (max(nf_ss.fisher_total[k, k], 0.0) + P_bdss[k, k]))) for k in range(4)]

        frow = {
            "n_tips": n_tips,
            "bdei_omega_3d": om_ei,
            "bdei_omega_per_param": dict(zip(["R0", "tau", "inc_ratio"], om_ei_per)),
            "bdss_omega_4d": om_ss,
            "bdss_omega_per_param": dict(zip(["R0", "tau", "X_ss", "f_ss"], om_ss_per)),
        }
        fisher_rows.append(frow)
        print(
            f"    Viral Omega n={n_tips}: BDEI={om_ei:.3f} (R0={om_ei_per[0]:.2f}, tau={om_ei_per[1]:.2f}, inc={om_ei_per[2]:.2f}) | "
            f"BDSS={om_ss:.3f} (R0={om_ss_per[0]:.2f}, tau={om_ss_per[1]:.2f}, X={om_ss_per[2]:.2f}, f={om_ss_per[3]:.2f})",
            flush=True,
        )

    return {"bdei_power": bdei_rows, "bdss_power": bdss_rows, "fisher_omega": fisher_rows}


def _resolve_ckpt_dir(path: Path) -> Path:
    return path / "checkpoints" if (path / "checkpoints").is_dir() else path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="fp32 Power, Neyman-Pearson Efficiency, Congruence & Parag-Omega Study."
    )
    parser.add_argument(
        "--track-a-dir",
        type=Path,
        default=REPO_ROOT / "results" / "phylodeep_track_a_sable",
        help="Track A directory (containing checkpoints/) or direct checkpoints path.",
    )
    parser.add_argument(
        "--track-b-dir",
        type=Path,
        default=REPO_ROOT / "results" / "phylodeep_track_b_sable",
        help="Track B directory (containing checkpoints/) or direct checkpoints path.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR / "power_ident_results.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--base-results",
        type=Path,
        default=OUT_DIR / "power_ident_results.json",
        help="Existing power_ident_results.json used to preserve skipped studies verbatim (e.g., study3_macro).",
    )
    parser.add_argument(
        "--studies",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4],
        default=[1, 2, 3, 4],
        help="Subset of studies to run (default: 1 2 3 4). Unselected studies are preserved verbatim from --base-results.",
    )
    args = parser.parse_args()

    selected = set(args.studies)
    viral_a_ckpt = _resolve_ckpt_dir(args.track_a_dir)
    viral_b_ckpt = _resolve_ckpt_dir(args.track_b_dir)
    out_file = args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file = out_file.parent / f"{out_file.stem}_partial.json"

    base_data: dict[str, Any] = {}
    if len(selected) < 4:
        base_path = args.base_results
        if not base_path.exists():
            raise FileNotFoundError(
                f"--studies {sorted(selected)} requires existing --base-results at {base_path} to preserve skipped studies."
            )
        base_data = json.loads(base_path.read_text())

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running fp32 Power & Identifiability Study on {device} "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, studies={sorted(selected)}, "
        f"track_b={viral_b_ckpt})",
        flush=True,
    )

    bd_shape = load_shape_ens(viral_a_ckpt, "BD_shape", device) if selected & {1, 2, 4} else None
    bd_timing = load_timing_ens(viral_b_ckpt, "BD_timing", device) if selected & {1, 2, 4} else None

    results: dict[str, Any] = {}

    if 1 in selected:
        assert bd_shape is not None and bd_timing is not None
        results["study1_congruence_bd"] = run_study1_congruence_bd(bd_shape, bd_timing, device)
    elif "study1_congruence_bd" in base_data:
        results["study1_congruence_bd"] = base_data["study1_congruence_bd"]
    partial_file.write_text(json.dumps(results, indent=2))

    if 2 in selected:
        assert bd_shape is not None and bd_timing is not None
        results["study2_np_efficiency"] = run_study2_np_efficiency(bd_shape, bd_timing, device)
    elif "study2_np_efficiency" in base_data:
        results["study2_np_efficiency"] = base_data["study2_np_efficiency"]
    partial_file.write_text(json.dumps(results, indent=2))

    if 3 in selected:
        results["study3_macro"] = run_study3_macro(device)
    else:
        if "study3_macro" not in base_data:
            raise KeyError(f"study3_macro missing from {args.base_results}")
        print("\n=== STUDY 3: Preserving study3_macro verbatim from base results ===", flush=True)
        results["study3_macro"] = base_data["study3_macro"]
    partial_file.write_text(json.dumps(results, indent=2))

    if 4 in selected:
        assert bd_shape is not None and bd_timing is not None
        results["study4_viral"] = run_study4_viral(
            bd_shape,
            bd_timing,
            device,
            viral_a_ckpt_dir=viral_a_ckpt,
            viral_b_ckpt_dir=viral_b_ckpt,
        )
    elif "study4_viral" in base_data:
        results["study4_viral"] = base_data["study4_viral"]

    results["elapsed_total_s"] = time.perf_counter() - t0
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nALL SELECTED STUDIES {sorted(selected)} DONE in {results['elapsed_total_s']:.1f}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()

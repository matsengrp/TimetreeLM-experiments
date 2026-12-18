#!/usr/bin/env python3
"""Strictly fp32 congruence, neural Fisher, and 2D profile surface evaluation for
Weibull-dwell Semi-Markov Speed-Heterogeneity Viral BD (Candidate 2 for Figure 2b).

Evaluates the trained 5-member TimetreeLM ensemble strictly in float32 (no autocast/bf16):
  1. Ranked-shape non-neutrality check on 50 test trees (n=300) vs exact neutral baseline
     and vs 50 constant-rate BD trees.
  2. 1D congruence curve scan along C (rho' in [0.05, 0.65], 13 pts) vs transverse R_0
     and q_0 scans (timed + shape-only).
  3. Exact fp32 4D neural Fisher matrix in physical coordinates (R_0, tau, rho, q_0) via
     autograd through q_tilde = q_0 * tau:
       - 3x3 Fisher in (R_0, tau, rho) at fixed q_0: raw & standardized spectrum, angle to C,
         Parag Omega (3D unknown rho vs 2D known rho).
       - 2x2 unit-box profile Fisher (tau profiled out via Schur complement): lambda_min,
         lambda_max, curvature ratio lambda_max / lambda_min, angle to exact C in (rho, R_0).
       - 4x4 Fisher in (R_0, tau, rho, q_0): verifies q_0 is identifiable while C stays in nullspace.
       - Nested shape-only vs timing Fisher decomposition (I_shape, I_timing, I_total).
  4. 21 x 21 profile log-likelihood surface in (rho, R_0) profiling tau in [1.0, 12.0]
     on 20 test trees (n=300), saving both full timed and shape-only profile surfaces.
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

from timetreelm.conditional import EnsembleConditionalPointer
from timetreelm.events import neutral_joint_log_prob
from timetreelm.phylodynamics import simulate_bd
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree import (
    Timetree,
    collate_timetrees,
    prepare_timetree_example,
    simulated_to_timetree,
)
from timetreelm.timetree_model import EnsembleTimingDecoder, load_timing_checkpoint
from timetreelm.tokenizer import collate_events, prepare_event_example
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
    congruence_tangent_3d,
    congruent_point_from_rho,
    simulate_weibull_speed_bd,
    tree_summary_stats,
)


def load_ensembles_fp32(
    ckpt_dir: Path, device: torch.device, n_ens: int = 5
) -> tuple[EnsembleConditionalPointer, EnsembleTimingDecoder, dict[str, Any]]:
    s_members = []
    t_members = []
    s_metas = []
    t_metas = []
    for k in range(n_ens):
        sm, smeta = load_conditional_checkpoint(
            ckpt_dir / f"WeibullSpeedBD_shape_ens{k}.pt", device=device
        )
        tm, tmeta = load_timing_checkpoint(
            ckpt_dir / f"WeibullSpeedBD_timing_ens{k}.pt", device=device
        )
        s_members.append(sm.to(device=device, dtype=torch.float32).eval())
        t_members.append(tm.to(device=device, dtype=torch.float32).eval())
        s_metas.append(
            {
                "ens_idx": k,
                "best_val_nll": float(smeta.get("best_val_nll", float("nan"))),
                "val_neutral_nll": float(smeta.get("val_neutral_nll", float("nan"))),
                "val_gain_over_neutral_nats": float(
                    smeta.get("val_gain_over_neutral_nats", float("nan"))
                ),
            }
        )
        t_metas.append(
            {
                "ens_idx": k,
                "best_val_nll": float(tmeta.get("best_val_nll", float("nan"))),
            }
        )
    shape_ens = EnsembleConditionalPointer(s_members).to(device=device, dtype=torch.float32).eval()
    timing_ens = EnsembleTimingDecoder(t_members).to(device=device, dtype=torch.float32).eval()
    return shape_ens, timing_ens, {"shape_members": s_metas, "timing_members": t_metas}


def parag_omega(fisher: np.ndarray, prior_prec: np.ndarray) -> float:
    f_sym = 0.5 * (fisher + fisher.T)
    p_sym = 0.5 * (prior_prec + prior_prec.T)
    if float(np.min(np.linalg.eigvalsh(f_sym))) <= 0.0:
        return 0.0
    sign_i, ld_i = np.linalg.slogdet(f_sym)
    sign_ip, ld_ip = np.linalg.slogdet(f_sym + p_sym)
    if sign_i <= 0 or sign_ip <= 0:
        return 0.0
    return float(math.exp(0.5 * (ld_i - ld_ip)))


def uniform_prior_precision(bounds: list[tuple[float, float]]) -> np.ndarray:
    return np.diag(np.array([12.0 / ((b - a) ** 2) for a, b in bounds], dtype=np.float64))


def angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    un = u / np.linalg.norm(u)
    vn = v / np.linalg.norm(v)
    c = float(np.clip(abs(np.dot(un, vn)), 0.0, 1.0))
    return float(math.degrees(math.acos(c)))


@torch.no_grad()
def eval_tree_at_phys_thetas_fp32(
    shape_ens: EnsembleConditionalPointer,
    timing_ens: EnsembleTimingDecoder,
    tt: Timetree,
    phys_thetas: np.ndarray,  # (G, 4): [R0, tau, rho, q0]
    device: torch.device,
    shape_bs: int = 256,
    timing_bs: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (shape_ll, timing_ll) strictly in fp32 for physical [R0, tau, rho, q0]."""
    g = len(phys_thetas)
    # Map physical (R0, tau, rho, q0) -> model (R0, tau, rho, q_tilde = q0 * tau)
    model_full = np.empty((g, 4), dtype=np.float32)
    model_full[:, 0] = phys_thetas[:, 0]
    model_full[:, 1] = phys_thetas[:, 1]
    model_full[:, 2] = phys_thetas[:, 2]
    model_full[:, 3] = phys_thetas[:, 3] * phys_thetas[:, 1]
    model_shape = model_full[:, [0, 2, 3]]

    s_ex = prepare_event_example(tt.seq, depth_norm=shape_ens.config.depth_norm)
    t_ex = prepare_timetree_example(
        tt, include_root_stem=True, depth_norm=timing_ens.config.depth_norm
    )

    s_ll = np.empty(g, dtype=np.float64)
    for st in range(0, g, shape_bs):
        en = min(st + shape_bs, g)
        sb = collate_events([s_ex] * (en - st), dtype=torch.float32).to(device)
        ts = torch.tensor(model_shape[st:en], device=device, dtype=torch.float32)
        s_ll[st:en] = shape_ens(sb, ts).double().cpu().numpy()

    t_ll = np.empty(g, dtype=np.float64)
    for st in range(0, g, timing_bs):
        en = min(st + timing_bs, g)
        tb = collate_timetrees([t_ex] * (en - st), dtype=torch.float32).to(device)
        tf = torch.tensor(model_full[st:en], device=device, dtype=torch.float32)
        t_ll[st:en] = timing_ens(tb, tf).double().cpu().numpy()

    return s_ll, t_ll


def compute_physical_fisher_4d_fp32(
    shape_ens: EnsembleConditionalPointer,
    timing_ens: EnsembleTimingDecoder,
    timetrees: list[Timetree],
    phys_theta0: np.ndarray,  # [R0, tau, rho, q0]
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute exact fp32 outer-product 4D Fisher matrices in physical (R0, tau, rho, q0)."""
    n_trees = len(timetrees)
    s_scores = np.zeros((n_trees, 4), dtype=np.float64)
    t_scores = np.zeros((n_trees, 4), dtype=np.float64)

    for idx, tt in enumerate(timetrees):
        s_ex = prepare_event_example(tt.seq, depth_norm=shape_ens.config.depth_norm)
        t_ex = prepare_timetree_example(
            tt, include_root_stem=True, depth_norm=timing_ens.config.depth_norm
        )
        sb = collate_events([s_ex], dtype=torch.float32).to(device)
        tb = collate_timetrees([t_ex], dtype=torch.float32).to(device)

        # Shape score wrt physical [R0, tau, rho, q0] through q_tilde = q0 * tau
        th_s = torch.tensor(phys_theta0, device=device, dtype=torch.float32, requires_grad=True)
        q_tilde_s = th_s[3] * th_s[1]
        in_shape = torch.stack([th_s[0], th_s[2], q_tilde_s]).unsqueeze(0)
        lp_s = shape_ens(sb, in_shape)[0]
        g_s = torch.autograd.grad(lp_s, th_s)[0]
        s_scores[idx] = g_s.detach().double().cpu().numpy()

        # Timing score wrt physical [R0, tau, rho, q0] through q_tilde = q0 * tau
        th_t = torch.tensor(phys_theta0, device=device, dtype=torch.float32, requires_grad=True)
        q_tilde_t = th_t[3] * th_t[1]
        in_timing = torch.stack([th_t[0], th_t[1], th_t[2], q_tilde_t]).unsqueeze(0)
        lp_t = timing_ens(tb, in_timing)[0]
        g_t = torch.autograd.grad(lp_t, th_t)[0]
        t_scores[idx] = g_t.detach().double().cpu().numpy()

    tot_scores = s_scores + t_scores
    i_shape = (s_scores.T @ s_scores) / n_trees
    i_timing = (t_scores.T @ t_scores) / n_trees
    i_total = (tot_scores.T @ tot_scores) / n_trees
    cross = (s_scores.T @ t_scores) / n_trees
    # Symmetrize numerically
    i_shape = 0.5 * (i_shape + i_shape.T)
    i_timing = 0.5 * (i_timing + i_timing.T)
    i_total = 0.5 * (i_total + i_total.T)
    denom = np.maximum(np.diag(i_shape) + np.diag(i_timing), 1e-12)
    shape_frac = np.diag(i_shape) / denom
    return {
        "fisher_shape_4d": i_shape,
        "fisher_timing_4d": i_timing,
        "fisher_total_4d": i_total,
        "cross_cov_4d": cross,
        "shape_fraction_diag_4d": shape_frac,
        "mean_score_total_4d": np.mean(tot_scores, axis=0),
        "mean_score_shape_4d": np.mean(s_scores, axis=0),
        "mean_score_timing_4d": np.mean(t_scores, axis=0),
    }


def analyze_fisher_spectrum(
    f4: np.ndarray,
    *,
    scales_3d: tuple[float, float, float],
    scales_4d: tuple[float, float, float, float],
    tangent_3d: np.ndarray,
) -> dict[str, Any]:
    """Extract 3D, 2D Schur-profile, and 4D Fisher geometry vs exact congruence curve C."""
    f3 = 0.5 * (f4[:3, :3] + f4[:3, :3].T)
    t3_unit = tangent_3d / np.linalg.norm(tangent_3d)

    # 3D raw
    ev3_raw, vec3_raw = np.linalg.eigh(f3)
    ang3_raw = angle_deg(vec3_raw[:, 0], t3_unit)
    cos3_raw = float(abs(np.dot(vec3_raw[:, 0], t3_unit)))

    # 3D standardized (unit-box coordinates: R0, tau, rho)
    s3 = np.array(scales_3d, dtype=np.float64)
    S3 = np.diag(s3)
    f3_std = 0.5 * (S3 @ f3 @ S3 + (S3 @ f3 @ S3).T)
    ev3_std, vec3_std = np.linalg.eigh(f3_std)
    t3_std = tangent_3d / s3
    t3_std /= np.linalg.norm(t3_std)
    ang3_std = angle_deg(vec3_std[:, 0], t3_std)
    cos3_std = float(abs(np.dot(vec3_std[:, 0], t3_std)))
    gap3_std = float(ev3_std[1] / max(ev3_std[0], 1e-12))

    # 2D profile Fisher in (rho, R_0) profiling out tau (index 1), unit-box coordinates
    idx_rr = [2, 0]  # [rho, R_0]
    sn_std = (
        f3_std[np.ix_(idx_rr, idx_rr)]
        - np.outer(f3_std[idx_rr, 1], f3_std[1, idx_rr]) / f3_std[1, 1]
    )
    sn_std = 0.5 * (sn_std + sn_std.T)
    ev2_std, vec2_std = np.linalg.eigh(sn_std)
    # Exact 2D tangent in [rho, R_0] coordinates: [1.0, dR0/drho]
    t2_raw = np.array([tangent_3d[2], tangent_3d[0]], dtype=np.float64)
    s2 = np.array([s3[2], s3[0]], dtype=np.float64)
    t2_std = t2_raw / s2
    t2_std /= np.linalg.norm(t2_std)
    ang2_std = angle_deg(vec2_std[:, 0], t2_std)
    # Also map minimum eigenvector back to raw (rho, R_0) and check angle
    v2_raw = np.diag(s2) @ vec2_std[:, 0]
    ang2_raw = angle_deg(v2_raw, t2_raw)
    curv_ratio_2d = float(ev2_std[1] / max(ev2_std[0], 1e-12))

    # 4D standardized in (R0, tau, rho, q0)
    s4 = np.array(scales_4d, dtype=np.float64)
    S4 = np.diag(s4)
    f4_std = 0.5 * (S4 @ f4 @ S4 + (S4 @ f4 @ S4).T)
    ev4_std, vec4_std = np.linalg.eigh(f4_std)
    t4_raw = np.array([tangent_3d[0], tangent_3d[1], tangent_3d[2], 0.0], dtype=np.float64)
    t4_std = t4_raw / s4
    t4_std /= np.linalg.norm(t4_std)
    ang4_std = angle_deg(vec4_std[:, 0], t4_std)
    cos4_std = float(abs(np.dot(vec4_std[:, 0], t4_std)))
    gap4_std = float(ev4_std[1] / max(ev4_std[0], 1e-12))

    return {
        "scales_3d": list(scales_3d),
        "scales_4d": list(scales_4d),
        "evals_3d_raw": ev3_raw.tolist(),
        "angle_3d_raw_deg": ang3_raw,
        "cos_3d_raw": cos3_raw,
        "evals_3d_std": ev3_std.tolist(),
        "spectral_gap_3d_std": gap3_std,
        "angle_3d_std_deg": ang3_std,
        "cos_3d_std": cos3_std,
        "profile_2d_std_matrix": sn_std.tolist(),
        "profile_2d_std_evals": ev2_std.tolist(),
        "profile_2d_curvature_ratio": curv_ratio_2d,
        "profile_2d_std_angle_deg": ang2_std,
        "profile_2d_raw_angle_deg": ang2_raw,
        "profile_2d_vmin_std": vec2_std[:, 0].tolist(),
        "profile_2d_vmax_std": vec2_std[:, 1].tolist(),
        "evals_4d_std": ev4_std.tolist(),
        "spectral_gap_4d_std": gap4_std,
        "angle_4d_std_deg": ang4_std,
        "cos_4d_std": cos4_std,
        "vmin_4d_std": vec4_std[:, 0].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate fp32 congruence, neural Fisher, and 2D profile surface for Weibull Speed-BD."
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=TIMETREELM_ROOT / "results" / "weibull_speed_bd_sable" / "checkpoints",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=EXP_REPO_ROOT
        / "results"
        / "universality_identifiability_power"
        / "weibull_speed_bd_congruence.json",
    )
    parser.add_argument("--n-trees-fisher", type=int, default=50)
    parser.add_argument("--n-trees-grid", type=int, default=20)
    parser.add_argument("--n-tips", type=int, default=300)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running strictly fp32 evaluation on {device} from {args.ckpt_dir}", flush=True)
    shape_ens, timing_ens, ckpt_meta = load_ensembles_fp32(args.ckpt_dir, device)

    # Focal point matching Fig. 2b
    r0_0, tau_0, rho_0, q0 = FOCAL_R0, FOCAL_TAU, FOCAL_RHO, DEFAULT_Q0
    phys_theta0 = np.array([r0_0, tau_0, rho_0, q0], dtype=np.float64)
    tangent_3d = congruence_tangent_3d(r0_0, tau_0, rho_0)

    # 1. Simulate 50 test trees (n=300) at focal theta_0 + 50 neutral BD trees
    rng = np.random.default_rng(args.seed)
    sim_trees = [
        simulate_weibull_speed_bd(
            r0_0,
            tau_0,
            rho_0,
            q0,
            args.n_tips,
            r_speeds=DEFAULT_R_SPEEDS,
            k_weibull=DEFAULT_K_WEIBULL,
            rng=rng,
        )
        for _ in range(args.n_trees_fisher)
    ]
    tts = [simulated_to_timetree(st, include_root_stem=True) for st in sim_trees]

    bd_trees = [simulate_bd(r0_0, tau_0, rho_0, args.n_tips, rng=rng) for _ in range(args.n_trees_fisher)]
    bd_tts = [simulated_to_timetree(st, include_root_stem=True) for st in bd_trees]

    # Ranked-shape log-BF vs exact neutral baseline AND vs frozen constant-rate BD shape ensemble
    weib_neutral_ll = np.array([neutral_joint_log_prob(tt.seq) for tt in tts], dtype=np.float64)
    bd_neutral_ll = np.array([neutral_joint_log_prob(tt.seq) for tt in bd_tts], dtype=np.float64)
    weib_shape_at0 = np.empty(args.n_trees_fisher, dtype=np.float64)
    bd_shape_at0 = np.empty(args.n_trees_fisher, dtype=np.float64)
    p0_arr = phys_theta0[None, :]
    for i in range(args.n_trees_fisher):
        s_w, _ = eval_tree_at_phys_thetas_fp32(shape_ens, timing_ens, tts[i], p0_arr, device)
        s_b, _ = eval_tree_at_phys_thetas_fp32(shape_ens, timing_ens, bd_tts[i], p0_arr, device)
        weib_shape_at0[i] = s_w[0]
        bd_shape_at0[i] = s_b[0]

    # Direct comparison against frozen constant-rate BD shape ensemble (controls for heterochronous branching/sampling ratio)
    bd_ckpt_dir = TIMETREELM_ROOT / "results" / "phylodeep_track_a_sable" / "checkpoints"
    vs_bd_shape_stats: dict[str, float] = {}
    if (bd_ckpt_dir / "BD_shape_ens0.pt").exists():
        bd_s_ens = EnsembleConditionalPointer(
            [
                load_conditional_checkpoint(bd_ckpt_dir / f"BD_shape_ens{k}.pt", device=device)[0]
                .to(device=device, dtype=torch.float32)
                .eval()
                for k in range(5)
            ]
        ).to(device=device, dtype=torch.float32).eval()
        th_bd = torch.tensor([[r0_0, rho_0]], device=device, dtype=torch.float32)
        with torch.no_grad():
            weib_under_bd = np.array(
                [
                    float(
                        bd_s_ens(
                            collate_events(
                                [prepare_event_example(tt.seq, depth_norm=bd_s_ens.config.depth_norm)],
                                dtype=torch.float32,
                            ).to(device),
                            th_bd,
                        )[0].item()
                    )
                    for tt in tts
                ],
                dtype=np.float64,
            )
            bd_under_bd = np.array(
                [
                    float(
                        bd_s_ens(
                            collate_events(
                                [prepare_event_example(tt.seq, depth_norm=bd_s_ens.config.depth_norm)],
                                dtype=torch.float32,
                            ).to(device),
                            th_bd,
                        )[0].item()
                    )
                    for tt in bd_tts
                ],
                dtype=np.float64,
            )
        llr_weib = weib_shape_at0 - weib_under_bd
        llr_bd = bd_shape_at0 - bd_under_bd
        auc_shape = float(
            np.mean((llr_weib[:, None] > llr_bd[None, :]) + 0.5 * (llr_weib[:, None] == llr_bd[None, :]))
        )
        vs_bd_shape_stats = {
            "weibull_trees_log_lr_vs_bd_shape_mean": float(llr_weib.mean()),
            "weibull_trees_log_lr_vs_bd_shape_sd": float(llr_weib.std()),
            "weibull_trees_log_lr_vs_bd_shape_median": float(np.median(llr_weib)),
            "weibull_trees_positive_rate": float(np.mean(llr_weib > 0.0)),
            "bd_trees_log_lr_vs_bd_shape_mean": float(llr_bd.mean()),
            "bd_trees_log_lr_vs_bd_shape_sd": float(llr_bd.std()),
            "bd_trees_negative_rate": float(np.mean(llr_bd < 0.0)),
            "shape_only_weibull_vs_bd_roc_auc": auc_shape,
        }

    log_bf_shape_weib = weib_shape_at0 - weib_neutral_ll
    log_bf_shape_bd = bd_shape_at0 - bd_neutral_ll
    weib_colless = np.array([tree_summary_stats(st)["colless_norm"] for st in sim_trees])
    bd_colless = np.array([tree_summary_stats(st)["colless_norm"] for st in bd_trees])
    print(
        f"\n[Non-neutrality n={args.n_tips}, M={args.n_trees_fisher}]\n"
        f"  Weibull ranked-shape log(p_neural/p_neutral) at theta_0: mean={log_bf_shape_weib.mean():+.2f} +/- {log_bf_shape_weib.std():.2f} nats\n"
        f"  Neutral BD ranked-shape log(p_neural/p_neutral) at theta_0: mean={log_bf_shape_bd.mean():+.2f} +/- {log_bf_shape_bd.std():.2f} nats\n"
        f"  Colless: Weibull={weib_colless.mean():.4f}+/-{weib_colless.std():.4f} vs BD={bd_colless.mean():.4f}+/-{bd_colless.std():.4f}",
        flush=True,
    )

    # 2. 1D Congruence curve scan along C vs transverse R_0 and q_0 scans (all 50 trees)
    rho_1d = np.linspace(0.05, 0.65, 13)
    curve_phys = np.array(
        [(*congruent_point_from_rho(float(rp), r0_0, tau_0, rho_0, q0)[:3], q0) for rp in rho_1d],
        dtype=np.float64,
    )
    r0_trans = np.linspace(1.5, 4.0, 13)
    trans_r0_phys = np.column_stack(
        [r0_trans, np.full(13, tau_0), np.full(13, rho_0), np.full(13, q0)]
    )
    q0_trans = np.linspace(0.20, 1.00, 13)
    trans_q0_phys = np.column_stack(
        [np.full(13, r0_0), np.full(13, tau_0), np.full(13, rho_0), q0_trans]
    )

    cong_timed = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)
    cong_shape = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)
    cong_timing = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)
    trans_r0_timed = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)
    trans_r0_shape = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)
    trans_q0_timed = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)
    trans_q0_shape = np.zeros((args.n_trees_fisher, 13), dtype=np.float64)

    for i, tt in enumerate(tts):
        sc, tc = eval_tree_at_phys_thetas_fp32(shape_ens, timing_ens, tt, curve_phys, device)
        cong_shape[i] = sc
        cong_timing[i] = tc
        cong_timed[i] = sc + tc

        sr, tr = eval_tree_at_phys_thetas_fp32(shape_ens, timing_ens, tt, trans_r0_phys, device)
        trans_r0_shape[i] = sr
        trans_r0_timed[i] = sr + tr

        sq, tq = eval_tree_at_phys_thetas_fp32(shape_ens, timing_ens, tt, trans_q0_phys, device)
        trans_q0_shape[i] = sq
        trans_q0_timed[i] = sq + tq

    b_c = int(np.argmin(np.abs(rho_1d - rho_0)))
    b_r = int(np.argmin(np.abs(r0_trans - r0_0)))
    b_q = int(np.argmin(np.abs(q0_trans - q0)))

    cong_timed_d = cong_timed - cong_timed[:, b_c : b_c + 1]
    cong_shape_d = cong_shape - cong_shape[:, b_c : b_c + 1]
    cong_timing_d = cong_timing - cong_timing[:, b_c : b_c + 1]
    trans_r0_timed_d = trans_r0_timed - trans_r0_timed[:, b_r : b_r + 1]
    trans_r0_shape_d = trans_r0_shape - trans_r0_shape[:, b_r : b_r + 1]
    trans_q0_timed_d = trans_q0_timed - trans_q0_timed[:, b_q : b_q + 1]
    trans_q0_shape_d = trans_q0_shape - trans_q0_shape[:, b_q : b_q + 1]

    print(
        f"\n[1D Scans (50 trees, n={args.n_tips})]\n"
        f"  Along C (rho' in [0.05, 0.65]):\n"
        f"    mean |Delta LL| timed = {np.mean(np.abs(cong_timed_d)):.3f} nats | "
        f"max |mean profile| = {np.max(np.abs(np.mean(cong_timed_d, axis=0))):.3f} nats\n"
        f"    mean |Delta LL| shape = {np.mean(np.abs(cong_shape_d)):.3f} nats | "
        f"max |mean profile| = {np.max(np.abs(np.mean(cong_shape_d, axis=0))):.3f} nats\n"
        f"  Transverse R_0 in [1.5, 4.0]:\n"
        f"    mean |Delta LL| timed = {np.mean(np.abs(trans_r0_timed_d)):.2f} nats (shape: {np.mean(np.abs(trans_r0_shape_d)):.2f} nats)\n"
        f"  Transverse q_0 in [0.20, 1.00]:\n"
        f"    mean |Delta LL| timed = {np.mean(np.abs(trans_q0_timed_d)):.2f} nats (shape: {np.mean(np.abs(trans_q0_shape_d)):.2f} nats)",
        flush=True,
    )

    # 3. Exact fp32 4D Neural Fisher (R_0, tau, rho, q_0) via autograd on all 50 trees
    print("\n[Computing fp32 4D Neural Fisher via autograd (50 trees)]...", flush=True)
    t_f = time.perf_counter()
    f_dict = compute_physical_fisher_4d_fp32(shape_ens, timing_ens, tts, phys_theta0, device)
    print(f"  Done in {time.perf_counter() - t_f:.1f}s", flush=True)

    # Unit-box scales:
    # Primary: training box widths (R0: 3.95, tau profile box [1,12]: 11.0, rho: 0.88, q0 in [0.1, 1.0]: 0.90)
    scales_3d_train = (
        TRAIN_R0_BOUNDS[1] - TRAIN_R0_BOUNDS[0],
        11.0,
        TRAIN_RHO_BOUNDS[1] - TRAIN_RHO_BOUNDS[0],
    )
    scales_4d_train = (*scales_3d_train, 0.90)
    # Also compute with legacy Fig 2b scales (4.0, 9.0, 0.99) for direct comparison
    scales_3d_fig2b = (4.0, 9.0, 0.99)
    scales_4d_fig2b = (4.0, 9.0, 0.99, 0.90)

    geom_total = analyze_fisher_spectrum(
        f_dict["fisher_total_4d"],
        scales_3d=scales_3d_train,
        scales_4d=scales_4d_train,
        tangent_3d=tangent_3d,
    )
    geom_total_fig2b_scales = analyze_fisher_spectrum(
        f_dict["fisher_total_4d"],
        scales_3d=scales_3d_fig2b,
        scales_4d=scales_4d_fig2b,
        tangent_3d=tangent_3d,
    )
    geom_shape = analyze_fisher_spectrum(
        f_dict["fisher_shape_4d"],
        scales_3d=scales_3d_train,
        scales_4d=scales_4d_train,
        tangent_3d=tangent_3d,
    )
    geom_timing = analyze_fisher_spectrum(
        f_dict["fisher_timing_4d"],
        scales_3d=scales_3d_train,
        scales_4d=scales_4d_train,
        tangent_3d=tangent_3d,
    )

    # Parag Omega: 3D (unknown rho) vs 2D (known rho)
    P3 = uniform_prior_precision([TRAIN_R0_BOUNDS, (1.0, 12.0), TRAIN_RHO_BOUNDS])
    P2 = P3[:2, :2]
    f3_tot = f_dict["fisher_total_4d"][:3, :3]
    omega_3d = parag_omega(f3_tot, P3)
    omega_2d = parag_omega(f3_tot[:2, :2], P2)

    print(
        f"\n[Fisher Summary (train-box scales R0={scales_3d_train[0]:.2f}, tau={scales_3d_train[1]:.1f}, rho={scales_3d_train[2]:.2f}, q0=0.90)]\n"
        f"  3D std evals:        {[round(x, 2) for x in geom_total['evals_3d_std']]} | gap={geom_total['spectral_gap_3d_std']:.1f}x | angle={geom_total['angle_3d_std_deg']:.2f} deg (raw: {geom_total['angle_3d_raw_deg']:.2f} deg)\n"
        f"  2D profile (rho,R0): evals={[round(x, 2) for x in geom_total['profile_2d_std_evals']]} | ratio={geom_total['profile_2d_curvature_ratio']:.1f}x | angle={geom_total['profile_2d_std_angle_deg']:.2f} deg\n"
        f"  2D (Fig2b scales):   evals={[round(x, 2) for x in geom_total_fig2b_scales['profile_2d_std_evals']]} | ratio={geom_total_fig2b_scales['profile_2d_curvature_ratio']:.1f}x | angle={geom_total_fig2b_scales['profile_2d_std_angle_deg']:.2f} deg\n"
        f"  4D std evals:        {[round(x, 2) for x in geom_total['evals_4d_std']]} | gap={geom_total['spectral_gap_4d_std']:.1f}x | angle={geom_total['angle_4d_std_deg']:.2f} deg\n"
        f"  Shape-only 3D evals: {[round(x, 2) for x in geom_shape['evals_3d_std']]} | gap={geom_shape['spectral_gap_3d_std']:.1f}x | angle={geom_shape['angle_3d_std_deg']:.2f} deg\n"
        f"  Shape-only diag(I_s):{[round(x, 3) for x in np.diag(f_dict['fisher_shape_4d']).tolist()]}\n"
        f"  Timing     diag(I_t):{[round(x, 3) for x in np.diag(f_dict['fisher_timing_4d']).tolist()]}\n"
        f"  Shape frac diag(4D): {[round(x, 3) for x in f_dict['shape_fraction_diag_4d'].tolist()]}\n"
        f"  Parag Omega: 3D (unknown rho)={omega_3d:.4f} | 2D (known rho)={omega_2d:.4f}",
        flush=True,
    )

    # 4. 21 x 21 Profile Log-Likelihood Surface in (rho, R0) profiling tau in [1.0, 12.0]
    print(f"\n[Computing 21x21 profile surface on {args.n_trees_grid} trees (tau in [1.0, 12.0], 25 pts)]...", flush=True)
    t_g = time.perf_counter()
    rho_grid = np.linspace(0.05, 0.65, 21)
    r0_grid = np.linspace(1.20, 4.60, 21)
    tau_grid = np.geomspace(1.0, 12.0, 25)
    n_r, n_r0, n_tau = len(rho_grid), len(r0_grid), len(tau_grid)

    rr_rho, rr_r0 = np.meshgrid(rho_grid, r0_grid, indexing="ij")
    pts_2d = np.column_stack([rr_r0.ravel(), rr_rho.ravel()])  # (441, 2)
    n_2d = len(pts_2d)

    phys_grid = np.empty((n_2d * n_tau, 4), dtype=np.float64)
    phys_grid[:, 0] = np.repeat(pts_2d[:, 0], n_tau)
    phys_grid[:, 1] = np.tile(tau_grid, n_2d)
    phys_grid[:, 2] = np.repeat(pts_2d[:, 1], n_tau)
    phys_grid[:, 3] = q0

    sum_timed_3d = np.zeros((n_2d, n_tau), dtype=np.float64)
    sum_shape_3d = np.zeros((n_2d, n_tau), dtype=np.float64)
    for idx in range(args.n_trees_grid):
        s_ll, t_ll = eval_tree_at_phys_thetas_fp32(
            shape_ens,
            timing_ens,
            tts[idx],
            phys_grid,
            device,
            shape_bs=args.batch_size,
            timing_bs=args.batch_size,
        )
        sum_shape_3d += s_ll.reshape(n_2d, n_tau)
        sum_timed_3d += (s_ll + t_ll).reshape(n_2d, n_tau)
        if (idx + 1) % 5 == 0 or idx + 1 == args.n_trees_grid:
            print(
                f"  Grid tree {idx + 1}/{args.n_trees_grid} ({time.perf_counter() - t_g:.1f}s)",
                flush=True,
            )

    mean_timed_prof = np.max(sum_timed_3d / args.n_trees_grid, axis=1).reshape(n_r, n_r0)
    mean_shape_prof = np.max(sum_shape_3d / args.n_trees_grid, axis=1).reshape(n_r, n_r0)
    mean_timed_prof -= float(np.max(mean_timed_prof))
    mean_shape_prof -= float(np.max(mean_shape_prof))

    # Analytical congruence curve for plotting
    rho_fine = np.linspace(0.05, 0.65, 100)
    fine_pts = [congruent_point_from_rho(float(rp), r0_0, tau_0, rho_0, q0) for rp in rho_fine]

    out: dict[str, Any] = {
        "model": {
            "name": "Weibull-dwell Semi-Markov Constant-R0 Anagenetic Speed-Heterogeneity Viral BD",
            "r_speeds": list(DEFAULT_R_SPEEDS),
            "k_weibull": DEFAULT_K_WEIBULL,
            "q0_calendar": q0,
            "eta_dwell_calendar": 1.0 / q0,
            "train_bounds": {
                "R0": list(TRAIN_R0_BOUNDS),
                "rho": list(TRAIN_RHO_BOUNDS),
                "q_tilde": list(TRAIN_QTILDE_BOUNDS),
            },
        },
        "checkpoints_meta": ckpt_meta,
        "base": [r0_0, tau_0, rho_0, q0],
        "n_tips": args.n_tips,
        "n_trees_fisher": args.n_trees_fisher,
        "n_trees_grid": args.n_trees_grid,
        "non_neutrality_test_n300": {
            "weibull_shape_logbf_vs_neutral_mean": float(log_bf_shape_weib.mean()),
            "weibull_shape_logbf_vs_neutral_sd": float(log_bf_shape_weib.std()),
            "weibull_shape_logbf_vs_neutral_median": float(np.median(log_bf_shape_weib)),
            "bd_shape_logbf_vs_neutral_mean": float(log_bf_shape_bd.mean()),
            "bd_shape_logbf_vs_neutral_sd": float(log_bf_shape_bd.std()),
            "weibull_colless_mean": float(weib_colless.mean()),
            "weibull_colless_sd": float(weib_colless.std()),
            "bd_colless_mean": float(bd_colless.mean()),
            "bd_colless_sd": float(bd_colless.std()),
            **vs_bd_shape_stats,
        },
        "scan_1d": {
            "rho_grid": rho_1d.tolist(),
            "curve_phys_thetas": curve_phys.tolist(),
            "cong_timed_mean_abs_delta": float(np.mean(np.abs(cong_timed_d))),
            "cong_timed_max_abs_mean_profile": float(np.max(np.abs(np.mean(cong_timed_d, axis=0)))),
            "cong_timed_mean_profile": np.mean(cong_timed_d, axis=0).tolist(),
            "cong_timed_sd_profile": np.std(cong_timed_d, axis=0).tolist(),
            "cong_shape_mean_abs_delta": float(np.mean(np.abs(cong_shape_d))),
            "cong_shape_max_abs_mean_profile": float(np.max(np.abs(np.mean(cong_shape_d, axis=0)))),
            "cong_shape_mean_profile": np.mean(cong_shape_d, axis=0).tolist(),
            "cong_timing_mean_abs_delta": float(np.mean(np.abs(cong_timing_d))),
            "r0_trans_grid": r0_trans.tolist(),
            "trans_r0_timed_mean_abs_delta": float(np.mean(np.abs(trans_r0_timed_d))),
            "trans_r0_shape_mean_abs_delta": float(np.mean(np.abs(trans_r0_shape_d))),
            "trans_r0_timed_mean_profile": np.mean(trans_r0_timed_d, axis=0).tolist(),
            "q0_trans_grid": q0_trans.tolist(),
            "trans_q0_timed_mean_abs_delta": float(np.mean(np.abs(trans_q0_timed_d))),
            "trans_q0_shape_mean_abs_delta": float(np.mean(np.abs(trans_q0_shape_d))),
            "trans_q0_timed_mean_profile": np.mean(trans_q0_timed_d, axis=0).tolist(),
        },
        "fisher": {
            "param_order_4d": ["R0", "tau", "rho", "q0"],
            "fisher_total_4d": f_dict["fisher_total_4d"].tolist(),
            "fisher_shape_4d": f_dict["fisher_shape_4d"].tolist(),
            "fisher_timing_4d": f_dict["fisher_timing_4d"].tolist(),
            "cross_cov_4d": f_dict["cross_cov_4d"].tolist(),
            "shape_fraction_diag_4d": f_dict["shape_fraction_diag_4d"].tolist(),
            "mean_score_total_4d": f_dict["mean_score_total_4d"].tolist(),
            "exact_tangent_3d_d_drho": tangent_3d.tolist(),
            "geometry_total_train_scales": geom_total,
            "geometry_total_fig2b_scales": geom_total_fig2b_scales,
            "geometry_shape_train_scales": geom_shape,
            "geometry_timing_train_scales": geom_timing,
            "omega_3d_unknown_rho": omega_3d,
            "omega_2d_known_rho": omega_2d,
        },
        "profile_2d": {
            "rho_grid": rho_grid.tolist(),
            "r0_grid": r0_grid.tolist(),
            "tau_grid": tau_grid.tolist(),
            "neural_profile_delta_ll": mean_timed_prof.tolist(),
            "neural_shape_profile_delta_ll": mean_shape_prof.tolist(),
            "cong_curve_rho": rho_fine.tolist(),
            "cong_curve_r0": [p[0] for p in fine_pts],
            "cong_curve_tau": [p[1] for p in fine_pts],
            "cong_curve_qtilde": [p[3] for p in fine_pts],
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full evaluation summary in {out['elapsed_s']:.1f}s -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()

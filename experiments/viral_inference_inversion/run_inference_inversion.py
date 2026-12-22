#!/usr/bin/env python3
"""Zero-retraining inference inversion: infer unknown sampling fraction rho from clinical 1/gamma.

Reuses the exact frozen 5-member viral TimetreeLM ensembles (BD, BDEI, BDSS) trained on
shared 30k trees (Track A shape + Track B timing) with ZERO retraining. Because sampling
probability rho is a continuous conditioning coordinate of the learned likelihood
p_{phi,psi}(T | R_0, tau, ..., rho), swapping the inference prior from fixed rho to
unknown rho ~ Uniform(0.01, 1.0) paired with a known or clinical infectious-period prior
on tau = 1/gamma immediately turns the same frozen checkpoints into a Bayesian estimator
for case ascertainment (rho) and epidemic parameters.

Evaluates in strict float32 (amp=False):
  1. Fig_3 300 trees (100 BD, 100 BDEI, 100 BDSS), known tau = tau_true (exact mirror
     of PhyloDeep's known-rho benchmark), plus exact analytical Stadler BD check on BD.
  2. Fig_3 300 trees, uncertain clinical prior log(tau) ~ N(log(tau_true), 0.10^2)
     (+-10% relative uncertainty integrated via 9-point Gauss-Hermite quadrature).
  3. Empirical Zurich HIV-1 cluster (n=200, de-rounded 5 replicates), inferring unknown
     rho under clinical priors centered at tau_0 in {9.4, 8.0} yr (sd 0%, 10%, 15%, 20%).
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
from numpy.polynomial.hermite import hermgauss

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

from benchmarks.phylodeep_bridge import load_fig3_benchmark
from benchmarks.phylodeep_track_a import confusion_and_accuracy, regression_metrics
from benchmarks.phylodeep_track_b import MODEL_NAMES
from benchmarks.refine_viral_track_b import load_viral_joint_model
from benchmarks.viral_adaptive_inference import (
    _expand_event_batch,
    _expand_timetree_batch,
    _sample_defensive_student_t_in_box,
    _weighted_quantile,
    box_around_mass,
    sobol_in_box,
    wall_mass_box,
)
from timetreelm.phylodynamics import (
    PHYLODEEP_FRACTION_SS_BOUNDS,
    PHYLODEEP_INCUBATION_RATIO_BOUNDS,
    PHYLODEEP_R0_BOUNDS,
    PHYLODEEP_SAMPLING_PROBA_BOUNDS,
    PHYLODEEP_X_TRANSMISSION_BOUNDS,
    bd_unlabeled_timetree_log_density,
    tree_to_newick,
)
from timetreelm.timetree import Timetree, collate_timetrees, newick_to_timetree, parse_newick
from timetreelm.timetree_model import TimetreeLM
from timetreelm.tokenizer import collate_events
from timetreelm.training import resolve_device

# Free dimensionless-plus-rho coordinates when rho is unknown:
#   BD:   (R_0, rho)
#   BDEI: (R_0, inc_ratio, rho)
#   BDSS: (R_0, x_transmission, fraction_ss, rho)
INVERTED_BOUNDS: dict[str, tuple[tuple[float, float], ...]] = {
    "BD": (PHYLODEEP_R0_BOUNDS, PHYLODEEP_SAMPLING_PROBA_BOUNDS),
    "BDEI": (
        PHYLODEEP_R0_BOUNDS,
        PHYLODEEP_INCUBATION_RATIO_BOUNDS,
        PHYLODEEP_SAMPLING_PROBA_BOUNDS,
    ),
    "BDSS": (
        PHYLODEEP_R0_BOUNDS,
        PHYLODEEP_X_TRANSMISSION_BOUNDS,
        PHYLODEEP_FRACTION_SS_BOUNDS,
        PHYLODEEP_SAMPLING_PROBA_BOUNDS,
    ),
}

INVERTED_NAMES: dict[str, tuple[str, ...]] = {
    "BD": ("R_0", "sampling_proba"),
    "BDEI": ("R_0", "inc_ratio", "sampling_proba"),
    "BDSS": ("R_0", "x_transmission", "fraction_ss", "sampling_proba"),
}

# Stage counts (n_dense, n_local, n_final) tuned for d in {2, 3, 4}
INVERTED_STAGE_COUNTS: dict[str, tuple[int, int, int]] = {
    "BD": (128, 128, 512),
    "BDEI": (256, 256, 768),
    "BDSS": (512, 384, 1024),
}

_GH_NODES_7, _GH_WEIGHTS_7 = hermgauss(7)
_GH_LOG_WEIGHTS_7 = np.log(_GH_WEIGHTS_7 / math.sqrt(math.pi))


def _pack_full_theta_unknown_rho(
    model_name: str, free_pts: np.ndarray, tau_val: float
) -> np.ndarray:
    """Pack free_pts=(..., rho) and scalar tau into full model theta tensor."""
    n_pts = free_pts.shape[0]
    if model_name == "BD":
        # (R_0, tau, rho)
        out = np.empty((n_pts, 3), dtype=np.float64)
        out[:, 0] = free_pts[:, 0]
        out[:, 1] = tau_val
        out[:, 2] = free_pts[:, 1]
        return out
    if model_name == "BDEI":
        # (R_0, tau, inc_ratio, rho)
        out = np.empty((n_pts, 4), dtype=np.float64)
        out[:, 0] = free_pts[:, 0]
        out[:, 1] = tau_val
        out[:, 2] = free_pts[:, 1]
        out[:, 3] = free_pts[:, 2]
        return out
    if model_name == "BDSS":
        # (R_0, tau, x_transmission, fraction_ss, rho)
        out = np.empty((n_pts, 5), dtype=np.float64)
        out[:, 0] = free_pts[:, 0]
        out[:, 1] = tau_val
        out[:, 2] = free_pts[:, 1]
        out[:, 3] = free_pts[:, 2]
        out[:, 4] = free_pts[:, 3]
        return out
    raise ValueError(f"Unknown model {model_name}")


def _pack_shape_theta_unknown_rho(model_name: str, free_pts: np.ndarray) -> np.ndarray:
    """For all viral models, shape theta is literally free_pts = (dimless..., rho)."""
    return np.asarray(free_pts, dtype=np.float64)


class InvertedViralEvaluator:
    """Evaluate log p(T | eta, rho) marginalizing tau under point-mass or log-normal clinical prior."""

    def __init__(
        self,
        model_name: str,
        joint_model: TimetreeLM,
        timetree: Timetree,
        *,
        chunk_size: int = 256,
    ) -> None:
        self.model_name = model_name
        self.joint_model = joint_model
        self.timetree = timetree
        self.device = joint_model.shape_model.current_device()
        self.chunk_size = chunk_size
        self.ev_batch_1 = collate_events([timetree.seq]).to(self.device)
        self.tt_batch_1 = collate_timetrees(
            [timetree],
            include_root_stem=joint_model.timing_model.config.include_root_stem,
        ).to(self.device)

    @torch.inference_mode()
    def eval_shape(self, free_pts: np.ndarray) -> np.ndarray:
        n_pts = free_pts.shape[0]
        shape_th = _pack_shape_theta_unknown_rho(self.model_name, free_pts)
        out = np.empty(n_pts, dtype=np.float64)
        for s0 in range(0, n_pts, self.chunk_size):
            s1 = min(n_pts, s0 + self.chunk_size)
            eb = _expand_event_batch(self.ev_batch_1, s1 - s0)
            th_t = torch.as_tensor(shape_th[s0:s1], dtype=torch.float32, device=self.device)
            out[s0:s1] = self.joint_model.shape_model(eb, th_t).detach().cpu().numpy()
        return out

    @torch.inference_mode()
    def eval_marginal_tau(
        self,
        free_pts: np.ndarray,
        *,
        tau_center: float,
        tau_log_sd: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Evaluate shape + timing log-likelihood integrated over tau prior.

        If tau_log_sd <= 0: exact point mass at tau = tau_center.
        If tau_log_sd > 0: log(tau) ~ N(log(tau_center), tau_log_sd^2) integrated via
        9-point Gauss-Hermite quadrature, reusing encoded shape state across all 9 tau nodes.
        """
        n_pts = free_pts.shape[0]
        shape_ll = self.eval_shape(free_pts)

        if tau_log_sd <= 0.0:
            tau_grid = np.array([tau_center], dtype=np.float64)
            log_w = np.array([0.0], dtype=np.float64)
        else:
            log_taus = math.log(tau_center) + math.sqrt(2.0) * tau_log_sd * _GH_NODES_7
            tau_grid = np.exp(log_taus)
            log_w = _GH_LOG_WEIGHTS_7

        n_tau = len(tau_grid)
        timing_mat = np.empty((n_pts, n_tau), dtype=np.float64)

        for s0 in range(0, n_pts, self.chunk_size):
            s1 = min(n_pts, s0 + self.chunk_size)
            c = s1 - s0
            tb = _expand_timetree_batch(self.tt_batch_1, c)
            # Encode condition + shape once per chunk using dummy tau = tau_center.
            full_dummy = _pack_full_theta_unknown_rho(self.model_name, free_pts[s0:s1], tau_center)
            th_t = torch.as_tensor(full_dummy, dtype=torch.float32, device=self.device)
            encoded = self.joint_model.timing_model.encode_condition_and_shape(tb, th_t)
            for k, tau_k in enumerate(tau_grid):
                tau_t = torch.full((c,), float(tau_k), dtype=torch.float32, device=self.device)
                lp_k = self.joint_model.timing_model.forward_from_encoded(tb, encoded, tau_t)
                timing_mat[s0:s1, k] = lp_k.detach().cpu().numpy()

        # Marginalize tau: log sum_k w_k exp(timing_mat[:, k])
        weighted = timing_mat + log_w[None, :]
        max_w = np.max(weighted, axis=1)
        timing_ll = max_w + np.log(np.sum(np.exp(weighted - max_w[:, None]), axis=1))
        total_ll = shape_ll + timing_ll

        # Conditional posterior mean of tau at each free_pt
        post_tau_w = np.exp(weighted - timing_ll[:, None])
        tau_mean_cond = post_tau_w @ tau_grid
        return {
            "total_ll": total_ll,
            "shape_ll": shape_ll,
            "timing_ll": timing_ll,
            "tau_mean_cond": tau_mean_cond,
            "tau_grid": tau_grid,
            "log_tau_post_weights": weighted - timing_ll[:, None],
        }


def eval_exact_stadler_bd_unknown_rho(
    timetree: Timetree,
    free_pts: np.ndarray,
    *,
    tau_center: float,
    tau_log_sd: float = 0.0,
) -> dict[str, np.ndarray]:
    """Exact analytical unlabeled Stadler BD log-density for (R_0, rho) under clinical tau prior."""
    ev_t = timetree.event_times()
    events = timetree.seq.events
    if tau_log_sd <= 0.0:
        tau_grid = np.array([tau_center], dtype=np.float64)
        log_w = np.array([0.0], dtype=np.float64)
    else:
        tau_grid = np.exp(math.log(tau_center) + math.sqrt(2.0) * tau_log_sd * _GH_NODES_7)
        log_w = _GH_LOG_WEIGHTS_7

    n_pts = free_pts.shape[0]
    n_tau = len(tau_grid)
    mat = np.empty((n_pts, n_tau), dtype=np.float64)
    for i in range(n_pts):
        r0 = float(free_pts[i, 0])
        rho = float(free_pts[i, 1])
        for k, tau_k in enumerate(tau_grid):
            gamma = 1.0 / float(tau_k)
            lam = r0 * gamma
            mat[i, k] = bd_unlabeled_timetree_log_density(
                ev_t, events, lam=lam, gamma=gamma, sampling_proba=rho
            )
    weighted = mat + log_w[None, :]
    max_w = np.max(weighted, axis=1)
    total_ll = max_w + np.log(np.sum(np.exp(weighted - max_w[:, None]), axis=1))
    return {"total_ll": total_ll}


def refine_inverted_posterior(
    model_name: str,
    eval_fn,
    *,
    stage_counts: tuple[int, int, int] | None = None,
    log_drop: float = 15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """3-stage fp32 Sobol box refinement + defensive Student-t5 QMC IS over (dimless..., rho)."""
    bounds = INVERTED_BOUNDS[model_name]
    names = INVERTED_NAMES[model_name]
    lo0 = np.array([b[0] for b in bounds], dtype=np.float64)
    hi0 = np.array([b[1] for b in bounds], dtype=np.float64)
    log_v0 = float(np.sum(np.log(hi0 - lo0)))
    n_dense, n_local, n_final = stage_counts or INVERTED_STAGE_COUNTS[model_name]

    # Stage 0: global scrambled Sobol
    pts0 = sobol_in_box(lo0, hi0, n_dense, seed=seed)
    res0 = eval_fn(pts0)
    ll0 = res0["total_ll"]

    # Stage 1: axis-aligned active box
    lo1, hi1 = box_around_mass(pts0, ll0, lo0, hi0, log_drop=log_drop)
    pts1 = sobol_in_box(lo1, hi1, n_local, seed=seed + 1009)
    res1 = eval_fn(pts1)
    ll1 = res1["total_ll"]

    # Stage 2: defensive QMC Student-t5 + uniform-box IS inside active box
    lo2, hi2 = box_around_mass(pts1, ll1, lo0, hi0, log_drop=log_drop)
    log_v2 = float(np.sum(np.log(hi2 - lo2)))
    w1 = np.exp(ll1 - float(np.max(ll1)))
    w1 /= float(np.sum(w1))
    mu1 = np.sum(w1[:, None] * pts1, axis=0)
    diff1 = pts1 - mu1[None, :]
    cov1 = (diff1 * w1[:, None]).T @ diff1
    pts2, log_eta_weights, _ = _sample_defensive_student_t_in_box(
        lo2, hi2, mu1, cov1, n_final, log_v0, alpha=0.25, df=5.0, seed=seed + 2027
    )
    res2 = eval_fn(pts2)
    ll2 = res2["total_ll"]

    # Importance weights: log_eta_weights = -log_v0 - log_q_box - log(n_final)
    log_iw = ll2 + log_eta_weights
    m_iw = float(np.max(log_iw))
    log_evidence = m_iw + math.log(float(np.sum(np.exp(log_iw - m_iw))))
    w = np.exp(log_iw - m_iw)
    w /= float(np.sum(w))
    ess = float(1.0 / np.sum(w * w))
    wm = wall_mass_box(pts2, ll2, lo2, hi2, lo0, hi0, log_eta_weights=log_eta_weights)

    means = [float(np.sum(w * pts2[:, j])) for j in range(pts2.shape[1])]
    medians = [float(_weighted_quantile(pts2[:, j], w, 0.5)) for j in range(pts2.shape[1])]
    ci_05 = [float(_weighted_quantile(pts2[:, j], w, 0.05)) for j in range(pts2.shape[1])]
    ci_95 = [float(_weighted_quantile(pts2[:, j], w, 0.95)) for j in range(pts2.shape[1])]
    ci_025 = [float(_weighted_quantile(pts2[:, j], w, 0.025)) for j in range(pts2.shape[1])]
    ci_975 = [float(_weighted_quantile(pts2[:, j], w, 0.975)) for j in range(pts2.shape[1])]
    map_idx = int(np.argmax(ll2))
    map_pt = [float(pts2[map_idx, j]) for j in range(pts2.shape[1])]

    return {
        "model": model_name,
        "param_names": list(names),
        "log_evidence": float(log_evidence),
        "ess": ess,
        "wall_mass": wm,
        "mean": means,
        "median": medians,
        "map": map_pt,
        "ci_05": ci_05,
        "ci_95": ci_95,
        "ci_025": ci_025,
        "ci_975": ci_975,
        "box_lo": lo2.tolist(),
        "box_hi": hi2.tolist(),
        "log_v_ratio": float(log_v2 - log_v0),
    }


def load_zurich_derounded(tree_path: Path, jitter_hw: float = 0.005, seed: int = 100) -> Timetree:
    raw_nwk = tree_path.read_text().strip()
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
    return newick_to_timetree(nwk_j, include_root_stem=True, rng=np.random.default_rng(seed + 1000))


def _summarize_fig3_regime(
    fig3: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute 3-way accuracy and per-model parameter recovery (including unknown rho)."""
    true_labels = [r["true_model"] for r in records]
    pred_labels = [r["pred_model"] for r in records]
    ms = confusion_and_accuracy(true_labels, pred_labels)

    param_summary: dict[str, Any] = {}
    for m in MODEL_NAMES:
        sub = [r for r in records if r["true_model"] == m]
        tgt = fig3[m]["target"].iloc[: len(sub)]
        names = INVERTED_NAMES[m]
        param_summary[m] = {}
        col_map = {
            "R_0": "R_nought",
            "sampling_proba": "sampling_proba",
            "x_transmission": "x_transmission",
            "fraction_ss": "fraction_1",
        }
        for j, pname in enumerate(names):
            if pname == "inc_ratio":
                y_true = (
                    tgt["incubation_time"].to_numpy(dtype=np.float64)
                    / tgt["infectious_time"].to_numpy(dtype=np.float64)
                )
            else:
                y_true = tgt[col_map[pname]].to_numpy(dtype=np.float64)
            y_mean = np.array([r["posteriors"][m]["mean"][j] for r in sub], dtype=np.float64)
            y_med = np.array([r["posteriors"][m]["median"][j] for r in sub], dtype=np.float64)
            lo90 = np.array([r["posteriors"][m]["ci_05"][j] for r in sub], dtype=np.float64)
            hi90 = np.array([r["posteriors"][m]["ci_95"][j] for r in sub], dtype=np.float64)
            cov90 = float(np.mean((y_true >= lo90) & (y_true <= hi90)))
            m_stats = regression_metrics(y_true, y_mean)
            m_stats["median_mre"] = float(np.mean(np.abs(y_med - y_true) / np.maximum(np.abs(y_true), 1e-12)))
            m_stats["ci90_coverage"] = cov90
            m_stats["y_true"] = y_true.tolist()
            m_stats["y_pred_mean"] = y_mean.tolist()
            m_stats["y_pred_median"] = y_med.tolist()
            m_stats["ci_05"] = lo90.tolist()
            m_stats["ci_95"] = hi90.tolist()
            param_summary[m][pname] = m_stats

    ess_vals = [r["posteriors"][r["true_model"]]["ess"] for r in records]
    wm_vals = [r["posteriors"][r["true_model"]]["wall_mass"] for r in records]
    return {
        "n_trees": len(records),
        "model_selection": ms,
        "parameter_recovery": param_summary,
        "diagnostics": {
            "min_ess": float(np.min(ess_vals)),
            "median_ess": float(np.median(ess_vals)),
            "max_wall_mass": float(np.max(wm_vals)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Option 1: Zero-retraining viral inference inversion.")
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
        default=EXP_REPO_ROOT / "results" / "viral_inference_inversion" / "inference_inversion_summary.json",
    )
    parser.add_argument("--n-ensemble", type=int, default=5)
    parser.add_argument("--max-trees-per-model", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--regimes",
        type=str,
        default="known_tau,clinical_tau_sd10,zurich",
        help="Comma-separated subset of {known_tau, clinical_tau_sd10, zurich}",
    )
    args = parser.parse_args()
    active_regimes = {r.strip() for r in args.regimes.split(",") if r.strip()}

    device = resolve_device(None)
    print(f"[Inference Inversion] device={device}, track_a={args.track_a_dir}, track_b={args.track_b_dir}", flush=True)
    t0 = time.perf_counter()

    joint_models = {
        m: load_viral_joint_model(
            m, args.track_a_dir, args.track_b_dir, n_ensemble=args.n_ensemble, device=device
        )
        for m in MODEL_NAMES
    }

    fig3 = load_fig3_benchmark()
    n_per = args.max_trees_per_model
    # Build flat list of (true_model, idx, tt, true_tau, true_rho)
    items: list[tuple[str, int, Timetree, float, float]] = []
    for m in MODEL_NAMES:
        tgt = fig3[m]["target"]
        tau_col = "infectious_time" if m == "BDEI" else "infectious_period"
        for i in range(n_per):
            tt = newick_to_timetree(fig3[m]["newicks"][i], include_root_stem=True)
            items.append(
                (
                    m,
                    i,
                    tt,
                    float(tgt[tau_col].iloc[i]),
                    float(tgt["sampling_proba"].iloc[i]),
                )
            )

    summary: dict[str, Any] = {
        "meta": {
            "n_ensemble": args.n_ensemble,
            "precision": "float32",
            "rho_prior": list(PHYLODEEP_SAMPLING_PROBA_BOUNDS),
            "stage_counts": {k: list(v) for k, v in INVERTED_STAGE_COUNTS.items()},
            "n_trees_per_model": n_per,
        },
        "fig3_regimes": {},
        "exact_stadler_bd_check": {},
        "zurich_hiv1_unknown_rho": {},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Regimes on Fig_3: exact known tau (sd=0) and +-10% clinical log-normal prior (sd=0.10)
    for rname, tau_sd in [("known_tau", 0.0), ("clinical_tau_sd10", 0.10)]:
        if rname not in active_regimes:
            continue
        t_r = time.perf_counter()
        print(f"\n=== Fig_3 Regime: {rname} (tau_log_sd={tau_sd}) ===", flush=True)
        recs: list[dict[str, Any]] = []
        exact_bd_recs: list[dict[str, Any]] = []

        for g_idx, (true_m, idx, tt, true_tau, true_rho) in enumerate(items):
            posts: dict[str, Any] = {}
            for m_idx, m in enumerate(MODEL_NAMES):
                ev = InvertedViralEvaluator(m, joint_models[m], tt, chunk_size=args.chunk_size)
                posts[m] = refine_inverted_posterior(
                    m,
                    lambda pts, _ev=ev, _tc=true_tau, _sd=tau_sd: _ev.eval_marginal_tau(
                        pts, tau_center=_tc, tau_log_sd=_sd
                    ),
                    seed=10000 + 1000 * m_idx + g_idx,
                )
            pred_m = max(MODEL_NAMES, key=lambda mm: posts[mm]["log_evidence"])
            recs.append(
                {
                    "true_model": true_m,
                    "idx": idx,
                    "true_tau": true_tau,
                    "true_rho": true_rho,
                    "pred_model": pred_m,
                    "posteriors": posts,
                }
            )
            if true_m == "BD":
                exact_bd = refine_inverted_posterior(
                    "BD",
                    lambda pts, _tt=tt, _tc=true_tau, _sd=tau_sd: eval_exact_stadler_bd_unknown_rho(
                        _tt, pts, tau_center=_tc, tau_log_sd=_sd
                    ),
                    seed=90000 + g_idx,
                )
                exact_bd_recs.append(exact_bd)

            if (g_idx + 1) % 30 == 0 or g_idx + 1 == len(items):
                acc_so_far = np.mean([r["pred_model"] == r["true_model"] for r in recs])
                print(
                    f"  [{rname}] {g_idx + 1}/{len(items)} trees | running 3-way acc={100*acc_so_far:.1f}% "
                    f"| elapsed={time.perf_counter() - t_r:.1f}s",
                    flush=True,
                )

        reg_sum = _summarize_fig3_regime(fig3, recs)
        reg_sum["elapsed_s"] = float(time.perf_counter() - t_r)
        summary["fig3_regimes"][rname] = reg_sum

        # Exact Stadler BD comparison
        bd_tgt = fig3["BD"]["target"].iloc[:n_per]
        bd_check: dict[str, Any] = {}
        for j, (pname, col) in enumerate([("R_0", "R_nought"), ("sampling_proba", "sampling_proba")]):
            yt = bd_tgt[col].to_numpy(dtype=np.float64)
            ye = np.array([r["mean"][j] for r in exact_bd_recs], dtype=np.float64)
            yn = np.array([r["posteriors"]["BD"]["mean"][j] for r in recs if r["true_model"] == "BD"])
            lo_e = np.array([r["ci_05"][j] for r in exact_bd_recs])
            hi_e = np.array([r["ci_95"][j] for r in exact_bd_recs])
            st = regression_metrics(yt, ye)
            st["ci90_coverage"] = float(np.mean((yt >= lo_e) & (yt <= hi_e)))
            st["corr_neural_vs_exact"] = float(np.corrcoef(yn, ye)[0, 1])
            st["mae_neural_vs_exact"] = float(np.mean(np.abs(yn - ye)))
            bd_check[pname] = st
        summary["exact_stadler_bd_check"][rname] = bd_check

        print(
            f"  --> [{rname}] 3-way acc={100*reg_sum['model_selection']['accuracy']:.1f}% | "
            f"BD rho r={reg_sum['parameter_recovery']['BD']['sampling_proba']['r']:.3f} (exact {bd_check['sampling_proba']['r']:.3f}, corr={bd_check['sampling_proba']['corr_neural_vs_exact']:.4f}) | "
            f"BDEI rho r={reg_sum['parameter_recovery']['BDEI']['sampling_proba']['r']:.3f} | "
            f"BDSS rho r={reg_sum['parameter_recovery']['BDSS']['sampling_proba']['r']:.3f} | "
            f"minESS={reg_sum['diagnostics']['min_ess']:.1f}",
            flush=True,
        )
        args.out.write_text(json.dumps(summary, indent=2))

    # Empirical Zurich HIV-1 cluster with UNKNOWN rho + clinical infectious-period priors
    if "zurich" in active_regimes:
        print("\n=== Empirical Zurich HIV-1 (unknown rho, clinical 1/gamma priors) ===", flush=True)
        zurich_tts = [load_zurich_derounded(args.zurich_tree, jitter_hw=0.005, seed=100 + r) for r in range(5)]
        zurich_configs = [
            ("fixed_tau_9p4", 9.4, 0.0),
            ("clinical_tau_9p4_sd10", 9.4, 0.10),
            ("clinical_tau_9p4_sd20", 9.4, 0.20),
            ("clinical_tau_8p0_sd15", 8.0, 0.15),
        ]
        for cname, tau_c, tau_sd in zurich_configs:
            t_z = time.perf_counter()
            by_model: dict[str, Any] = {}
            for m_idx, m in enumerate(MODEL_NAMES):
                reps = []
                for r_idx, tt in enumerate(zurich_tts):
                    ev = InvertedViralEvaluator(m, joint_models[m], tt, chunk_size=args.chunk_size)
                    reps.append(
                        refine_inverted_posterior(
                            m,
                            lambda pts, _ev=ev, _tc=tau_c, _sd=tau_sd: _ev.eval_marginal_tau(
                                pts, tau_center=_tc, tau_log_sd=_sd
                            ),
                            seed=70000 + 100 * m_idx + r_idx,
                        )
                    )
                agg: dict[str, Any] = {
                    "n_replicates": len(reps),
                    "param_names": reps[0]["param_names"],
                    "log_evidence": float(np.mean([r["log_evidence"] for r in reps])),
                    "log_evidence_sd": float(np.std([r["log_evidence"] for r in reps])),
                    "min_ess": float(min(r["ess"] for r in reps)),
                    "max_wall_mass": float(max(r["wall_mass"] for r in reps)),
                }
                for k in ("mean", "median", "map", "ci_05", "ci_95", "ci_025", "ci_975"):
                    agg[k] = np.mean([r[k] for r in reps], axis=0).tolist()
                by_model[m] = agg

            bf_bd = by_model["BDSS"]["log_evidence"] - by_model["BD"]["log_evidence"]
            bf_bdei = by_model["BDSS"]["log_evidence"] - by_model["BDEI"]["log_evidence"]
            bdss = by_model["BDSS"]
            summary["zurich_hiv1_unknown_rho"][cname] = {
                "tau_center_yr": tau_c,
                "tau_log_sd": tau_sd,
                "logBF_BDSS_vs_BD": float(bf_bd),
                "logBF_BDSS_vs_BDEI": float(bf_bdei),
                "models": by_model,
                "elapsed_s": float(time.perf_counter() - t_z),
            }
            print(
                f"  [{cname:22s}] logBF(BDSS/BD)={bf_bd:+.2f}, (BDSS/BDEI)={bf_bdei:+.2f} | "
                f"BDSS rho={bdss['median'][3]:.3f} [{bdss['ci_025'][3]:.3f}, {bdss['ci_975'][3]:.3f}], "
                f"R0={bdss['median'][0]:.2f} [{bdss['ci_025'][0]:.2f}, {bdss['ci_975'][0]:.2f}], "
                f"Xss={bdss['median'][1]:.2f}, fss={bdss['median'][2]:.3f}",
                flush=True,
            )

    summary["total_elapsed_s"] = float(time.perf_counter() - t0)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\n[Inference Inversion] Done in {summary['total_elapsed_s']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

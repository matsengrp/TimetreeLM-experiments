"""Compute 2D profile log-likelihood surface in physical (rho, R_0) space (profiling out tau in [1, 10])
for both exact Stadler BD and frozen 5-member TimetreeLM BD (strictly fp32), plus exact Schur-complement
2D Fisher eigenvectors showing the Louca-Pennell unidentifiable congruence axis vs. identifiable axis.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from timetreelm.conditional import EnsembleConditionalPointer
from timetreelm.phylodynamics import bd_unlabeled_timetree_log_density, simulate_bd
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree import collate_timetrees, prepare_timetree_example, simulated_to_timetree
from timetreelm.timetree_model import EnsembleTimingDecoder, load_timing_checkpoint
from timetreelm.tokenizer import collate_events, prepare_event_example

VIRAL_A_BASE = REPO_ROOT / "results/phylodeep_track_a_sable/checkpoints"
VIRAL_B_BASE = REPO_ROOT / "results/phylodeep_track_b_sable/checkpoints"
OUT_PATH = EXP_REPO_ROOT / "results" / "universality_identifiability_power" / "congruence_2d_profile.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def _resolve_ckpt_dir(path: Path) -> Path:
    return path / "checkpoints" if (path / "checkpoints").is_dir() else path


def load_ens(
    device: torch.device,
    *,
    viral_a_ckpt_dir: Path = VIRAL_A_BASE,
    viral_b_ckpt_dir: Path = VIRAL_B_BASE,
):
    s_m = []
    t_m = []
    for k in range(5):
        sm, _ = load_conditional_checkpoint(viral_a_ckpt_dir / f"BD_shape_ens{k}.pt", device=device)
        tm, _ = load_timing_checkpoint(viral_b_ckpt_dir / f"BD_timing_ens{k}.pt", device=device)
        s_m.append(sm.to(device=device, dtype=torch.float32).eval())
        t_m.append(tm.to(device=device, dtype=torch.float32).eval())
    return (
        EnsembleConditionalPointer(s_m).to(device=device, dtype=torch.float32).eval(),
        EnsembleTimingDecoder(t_m).to(device=device, dtype=torch.float32).eval(),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute 2D profile log-likelihood surface in physical (rho, R_0) space."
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
        default=OUT_PATH,
        help="Output JSON path.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    viral_a_ckpt = _resolve_ckpt_dir(args.track_a_dir)
    viral_b_ckpt = _resolve_ckpt_dir(args.track_b_dir)
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bd_shape, bd_timing = load_ens(
        device, viral_a_ckpt_dir=viral_a_ckpt, viral_b_ckpt_dir=viral_b_ckpt
    )

    # True base point matching Study 1
    r0_base, tau_base, rho_base = 2.5, 5.0, 0.25
    gam_base = 1.0 / tau_base
    lam_base = r0_base * gam_base
    psi_base = rho_base * gam_base
    A = lam_base - gam_base      # 0.30
    B = lam_base * psi_base      # 0.025

    def cong_r0_tau(rho_p: float) -> tuple[float, float]:
        lam_p = 0.5 * (A + math.sqrt(A * A + 4.0 * B / rho_p))
        gam_p = lam_p - A
        return lam_p / gam_p, 1.0 / gam_p

    # Simulate 20 trees of n = 300 (same seed family)
    rng = np.random.default_rng(101)
    n_trees, n_tips = 20, 300
    sim_trees = [simulate_bd(r0_base, tau_base, rho_base, n_tips, rng=rng) for _ in range(n_trees)]
    tts = [simulated_to_timetree(st) for st in sim_trees]

    # 21 x 21 grid in (rho, R0) x 25 log-spaced tau in [1.2, 10.0]
    rho_grid = np.linspace(0.05, 0.65, 21)
    r0_grid = np.linspace(1.20, 4.60, 21)
    tau_grid = np.geomspace(1.2, 10.0, 25)
    n_r, n_r0, n_tau = len(rho_grid), len(r0_grid), len(tau_grid)

    # Shape only depends on (R0, rho): 21 x 21 = 441 points!
    rr_rho, rr_r0 = np.meshgrid(rho_grid, r0_grid, indexing="ij")
    shape_pts = np.column_stack([rr_r0.ravel(), rr_rho.ravel()])  # (441, 2)

    # Joint timing grid: (441 * 25, 3) = (11025, 3)
    th_timing = np.empty((len(shape_pts) * n_tau, 3), dtype=np.float64)
    th_timing[:, 0] = np.repeat(shape_pts[:, 0], n_tau)
    th_timing[:, 1] = np.tile(tau_grid, len(shape_pts))
    th_timing[:, 2] = np.repeat(shape_pts[:, 1], n_tau)

    # Mean log-likelihood over the 20 trees at every (rho, R0, tau), then profile over tau
    sum_neural_3d = np.zeros((n_r * n_r0, n_tau), dtype=np.float64)
    sum_exact_3d = np.zeros((n_r * n_r0, n_tau), dtype=np.float64)

    for idx, (st, tt) in enumerate(zip(sim_trees, tts)):
        s_ex = prepare_event_example(tt.seq, depth_norm=bd_shape.config.depth_norm)
        t_ex = prepare_timetree_example(tt, include_root_stem=True, depth_norm=bd_timing.config.depth_norm)

        s_ll = np.empty(len(shape_pts), dtype=np.float64)
        for st_i in range(0, len(shape_pts), 128):
            en_i = min(st_i + 128, len(shape_pts))
            sb = collate_events([s_ex] * (en_i - st_i), dtype=torch.float32).to(device)
            ts = torch.tensor(shape_pts[st_i:en_i], device=device, dtype=torch.float32)
            s_ll[st_i:en_i] = bd_shape(sb, ts).double().cpu().numpy()

        t_ll = np.empty(len(th_timing), dtype=np.float64)
        for st_i in range(0, len(th_timing), 512):
            en_i = min(st_i + 512, len(th_timing))
            tb = collate_timetrees([t_ex] * (en_i - st_i), dtype=torch.float32).to(device)
            tf = torch.tensor(th_timing[st_i:en_i], device=device, dtype=torch.float32)
            t_ll[st_i:en_i] = bd_timing(tb, tf).double().cpu().numpy()

        sum_neural_3d += s_ll[:, None] + t_ll.reshape(len(shape_pts), n_tau)

        # Exact Stadler BD on the exact same 3D grid
        ex_ll = np.empty(len(th_timing), dtype=np.float64)
        for k, (r0_k, tau_k, rho_k) in enumerate(th_timing):
            ex_ll[k] = bd_unlabeled_timetree_log_density(
                st.event_times, st.seq.events, lam=r0_k / tau_k, gamma=1.0 / tau_k, sampling_proba=rho_k, condition_on_n=True
            )
        sum_exact_3d += ex_ll.reshape(len(shape_pts), n_tau)
        if (idx + 1) % 5 == 0:
            print(f"  Evaluated {idx + 1}/{n_trees} trees ({time.perf_counter() - t0:.1f}s)", flush=True)

    mean_neural_prof = np.max(sum_neural_3d / n_trees, axis=1).reshape(n_r, n_r0)
    mean_exact_prof = np.max(sum_exact_3d / n_trees, axis=1).reshape(n_r, n_r0)
    # Shift so peak = 0
    mean_neural_prof -= float(np.max(mean_neural_prof))
    mean_exact_prof -= float(np.max(mean_exact_prof))

    # Analytical congruence curve across rho_grid
    rho_fine = np.linspace(0.05, 0.65, 100)
    r0_fine = [cong_r0_tau(float(rp))[0] for rp in rho_fine]
    tau_fine = [cong_r0_tau(float(rp))[1] for rp in rho_fine]

    out = {
        "base": [r0_base, tau_base, rho_base],
        "n_trees": n_trees,
        "n_tips": n_tips,
        "rho_grid": rho_grid.tolist(),
        "r0_grid": r0_grid.tolist(),
        "neural_profile_delta_ll": mean_neural_prof.tolist(),
        "exact_profile_delta_ll": mean_exact_prof.tolist(),
        "cong_curve_rho": rho_fine.tolist(),
        "cong_curve_r0": r0_fine,
        "cong_curve_tau": tau_fine,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved 2D profile surface in {out['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

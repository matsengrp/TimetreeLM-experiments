"""Recompute fp32 macroevolutionary Fisher matrices and Parag Omega with tau profiled out.

Profiles out the unknown root timescale tau = 1 / lambda_0 via the exact Schur complement:
    I_{eta,eta | tau} = I_{eta,eta} - I_{eta,tau} I_{tau,tau}^{-1} I_{tau,eta},
matching the scale-invariant Jeffreys timescale marginalization used in macroevolutionary inference.

Updates `results/universality_identifiability_power/power_ident_results.json` in place (preserving
both fixed-tau and Schur-profiled-tau values and storing the full Fisher matrices for auditability).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_here = Path(__file__).resolve()
EXP_REPO_ROOT = Path(
    os.environ.get(
        "EXP_REPO_ROOT",
        str(_here.parents[2] if len(_here.parents) > 2 else Path.home() / "re" / "TimetreeLM-experiments"),
    )
)
REPO_ROOT = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from timetreelm.conditional import EnsembleConditionalPointer
from timetreelm.macroevolution import simulate_ads, simulate_clads
from timetreelm.sbi import load_conditional_checkpoint
from timetreelm.timetree_model import (
    EnsembleTimingDecoder,
    ShapeFirstTimetreeModel,
    load_timing_checkpoint,
    nested_fisher_decomposition,
)

MACRO_BASE = REPO_ROOT / "results/macroevolution_trophy_a_sable/checkpoints"
ADS_BASE = REPO_ROOT / "results/macroevolution_ads_sable/checkpoints"
OUT_JSON = EXP_REPO_ROOT / "results/universality_identifiability_power/power_ident_results.json"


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
    diag = [12.0 / ((b - a) ** 2) for a, b in bounds]
    return np.diag(np.array(diag, dtype=np.float64))


def schur_profile_last(fisher: np.ndarray) -> np.ndarray:
    """Profile out the last parameter (root timescale tau) via Schur complement."""
    f = 0.5 * (fisher + fisher.T)
    a = f[:-1, :-1]
    b = f[:-1, -1:]
    d = float(f[-1, -1])
    if d <= 0.0:
        return a.copy()
    s = a - (b @ b.T) / d
    return 0.5 * (s + s.T)


def per_param_omega(fisher: np.ndarray, prior_prec: np.ndarray) -> list[float]:
    return [
        float(math.sqrt(max(fisher[k, k], 0.0) / (max(fisher[k, k], 0.0) + prior_prec[k, k])))
        for k in range(fisher.shape[0])
    ]


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Recomputing fp32 macro Schur-profiled Fisher & Omega on {device}", flush=True)

    clads_shape = load_shape_ens(MACRO_BASE, "ClaDS_iso_shape", device)
    clads_timing = load_timing_ens(MACRO_BASE, "ClaDS_iso_timing", device)
    ads_shape = load_shape_ens(ADS_BASE, "ADS_iso_shape", device)
    ads_timing = load_timing_ens(ADS_BASE, "ADS_iso_timing", device)

    joint_clads = ShapeFirstTimetreeModel(clads_shape, clads_timing, shape_param_indices=(0, 1, 2))
    joint_ads = ShapeFirstTimetreeModel(ads_shape, ads_timing, shape_param_indices=(0, 1))
    P_clads = uniform_prior_precision([(0.05, 0.90), (0.40, 1.15), (0.0, 0.75)])
    P_ads = uniform_prior_precision([(0.25, 1.35), (0.0, 0.75)])

    rng = np.random.default_rng(3031)
    n_list = [50, 100, 200, 500]
    m_trees = 100  # 100 trees/size for tighter Monte Carlo precision on 4x4/3x3 Fisher matrices

    rows = []
    for n_tips in n_list:
        t1 = time.perf_counter()
        tts_cl = [simulate_clads(1.0, 0.45, 0.80, 0.25, n_tips, rng=rng) for _ in range(m_trees)]
        nf_cl = nested_fisher_decomposition(joint_clads, tts_cl, np.array([0.45, 0.80, 0.25, 1.0]))
        f_cl_full = nf_cl.fisher_total
        f_cl_schur = schur_profile_last(f_cl_full)
        om_cl_fixed = parag_omega(f_cl_full[:3, :3], P_clads)
        om_cl_schur = parag_omega(f_cl_schur, P_clads)
        om_cl_shape = parag_omega(nf_cl.fisher_shape[:3, :3], P_clads)
        om_cl_per_schur = per_param_omega(f_cl_schur, P_clads)
        om_cl_per_fixed = per_param_omega(f_cl_full[:3, :3], P_clads)

        tts_ad = [simulate_ads(1.0, 0.60, 0.25, n_tips, rng=rng) for _ in range(m_trees)]
        nf_ad = nested_fisher_decomposition(joint_ads, tts_ad, np.array([0.60, 0.25, 1.0]))
        f_ad_full = nf_ad.fisher_total
        f_ad_schur = schur_profile_last(f_ad_full)
        om_ad_fixed = parag_omega(f_ad_full[:2, :2], P_ads)
        om_ad_schur = parag_omega(f_ad_schur, P_ads)
        om_ad_shape = parag_omega(nf_ad.fisher_shape[:2, :2], P_ads)
        om_ad_per_schur = per_param_omega(f_ad_schur, P_ads)
        om_ad_per_fixed = per_param_omega(f_ad_full[:2, :2], P_ads)

        row = {
            "n_tips": n_tips,
            "n_trees_fisher": m_trees,
            "clads_omega_timed": om_cl_schur,
            "clads_omega_timed_fixed_tau": om_cl_fixed,
            "clads_omega_shape": om_cl_shape,
            "clads_omega_per_param": dict(zip(["sigma", "alpha", "turnover"], om_cl_per_schur)),
            "clads_omega_per_param_fixed_tau": dict(zip(["sigma", "alpha", "turnover"], om_cl_per_fixed)),
            "clads_shape_frac": dict(zip(["sigma", "alpha", "turnover", "tau"], nf_cl.shape_fraction_diag.tolist())),
            "clads_diag_total": np.diag(f_cl_full).tolist(),
            "clads_fisher_total_4x4": f_cl_full.tolist(),
            "clads_fisher_schur_3x3": f_cl_schur.tolist(),
            "ads_omega_timed": om_ad_schur,
            "ads_omega_timed_fixed_tau": om_ad_fixed,
            "ads_omega_shape": om_ad_shape,
            "ads_omega_per_param": dict(zip(["phi_s", "turnover"], om_ad_per_schur)),
            "ads_omega_per_param_fixed_tau": dict(zip(["phi_s", "turnover"], om_ad_per_fixed)),
            "ads_shape_frac": dict(zip(["phi_s", "turnover", "tau"], nf_ad.shape_fraction_diag.tolist())),
            "ads_diag_total": np.diag(f_ad_full).tolist(),
            "ads_fisher_total_3x3": f_ad_full.tolist(),
            "ads_fisher_schur_2x2": f_ad_schur.tolist(),
        }
        rows.append(row)
        print(
            f"  n={n_tips:3d} ({time.perf_counter()-t1:.1f}s) | "
            f"ClaDS Om(Schur)={om_cl_schur:.3f} vs fixed={om_cl_fixed:.3f} "
            f"(sig={om_cl_per_schur[0]:.2f}, alf={om_cl_per_schur[1]:.2f}, eps={om_cl_per_schur[2]:.2f}) | "
            f"ADS Om(Schur)={om_ad_schur:.3f} vs fixed={om_ad_fixed:.3f} "
            f"(phi={om_ad_per_schur[0]:.2f}, eps={om_ad_per_schur[1]:.2f})",
            flush=True,
        )

    out_payload = {"macro_fisher_omega_schur": rows, "elapsed_s": time.perf_counter() - t0}
    tmp_out = Path(os.environ.get("SCHUR_OUT_JSON", str(OUT_JSON)))
    if tmp_out == OUT_JSON and OUT_JSON.exists():
        data = json.loads(OUT_JSON.read_text())
        data["study3_macro"]["fisher_omega"] = rows
        OUT_JSON.write_text(json.dumps(data, indent=2))
        print(f"Updated {OUT_JSON} in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        tmp_out.write_text(json.dumps(out_payload, indent=2))
        print(f"Wrote {tmp_out} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

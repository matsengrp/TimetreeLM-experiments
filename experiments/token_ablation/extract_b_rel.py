"""Extract learned relative-bias curves b_rel((i-j)/m, D_{i-1,j}; theta) and
attention-vs-bias decomposition diagnostics from trained 5-member TimetreeLM checkpoints.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="") in float32.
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
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
EXP_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path.home() / "re" / "TimetreeLM-experiments"
DEFAULT_OUT_JSON = EXP_REPO_ROOT / "results" / "token_ablation" / "b_rel_curves.json"


def _setup_timetreelm_path() -> Path:
    repo_root = Path(
        os.environ.get(
            "TIMETREELM_ROOT",
            os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM")),
        )
    )
    sys.path.insert(0, str(repo_root / "src"))
    sys.path.insert(0, str(repo_root))
    return repo_root


@torch.no_grad()
def eval_b_rel_grid(
    model: torch.nn.Module,
    theta: list[float],
    n_tips: int,
    lags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate b_rel(lag, D=1) and b_rel(lag, D=2) for a single conditional member."""
    device = torch.device("cpu")
    th = torch.tensor([theta], dtype=torch.float32, device=device)
    log_n = torch.tensor([math.log(float(n_tips))], dtype=torch.float32, device=device)
    cond = model.cond_encoder(th, log_n)  # (1, d_cond)

    lag_t = torch.tensor(lags, dtype=torch.float32, device=device).unsqueeze(0)  # (1, G)
    g_len = lag_t.shape[1]
    cond_exp = cond.unsqueeze(1).unsqueeze(2).expand(1, g_len, 2, -1)  # (1, G, 2, d_cond)
    d1 = torch.ones_like(lag_t)
    d2 = torch.full_like(lag_t, 2.0)
    pair_feats = torch.stack(
        [torch.stack([lag_t, d1], dim=-1), torch.stack([lag_t, d2], dim=-1)],
        dim=2,
    )  # (1, G, 2, 2)
    inp = torch.cat([pair_feats, cond_exp], dim=-1)  # (1, G, 2, 2 + d_cond)
    ph = model.pointer_head
    table = ph.rel_out(F.gelu(ph.rel_in(inp))).squeeze(-1).squeeze(0)  # (G, 2)
    b_d1 = table[:, 0].cpu().numpy().astype(np.float64)
    b_d2 = table[:, 1].cpu().numpy().astype(np.float64)
    return b_d1, b_d2


@torch.no_grad()
def compute_entanglement_diagnostic(
    members: list[torch.nn.Module],
    theta: list[float],
    seqs: list[Any],
    n_lag_bins: int = 20,
) -> dict[str, Any]:
    """Compare step-centered b_rel vs q^T k / sqrt(d_key) on real simulated trees."""
    from timetreelm.tokenizer import collate_events

    depth_norm = members[0].config.depth_norm
    batch = collate_events(seqs, depth_norm=depth_norm)
    bsz, seq_len = batch.open_before.shape[0], batch.open_before.shape[1]
    active = (batch.open_before > 0) & batch.step_mask.unsqueeze(-1)  # (B, L, L)
    th = torch.tensor(theta, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
    log_n = torch.log(batch.n_tips.to(torch.float32))

    # Normalized lags (i-j)/m for active entries: i = t+1, j = col, so delta = t - j + 1
    t_idx = torch.arange(seq_len).unsqueeze(1)
    j_idx = torch.arange(seq_len).unsqueeze(0)
    deltas = (t_idx - j_idx + 1).clamp_min(1).to(torch.float32)  # (L, L)
    lag_mat = deltas.unsqueeze(0) / batch.m_sizes.to(torch.float32).view(bsz, 1, 1)  # (B, L, L)
    d_mat = batch.open_before  # (B, L, L)

    member_stats: list[dict[str, float]] = []
    # Also accumulate ensemble-averaged binned curves of b_rel_c, attn_c, total_c by (lag_bin, D)
    edges = np.linspace(0.0, 1.0, n_lag_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sums = {
        k: {d: np.zeros(n_lag_bins, dtype=np.float64) for d in (1, 2)}
        for k in ("brel_c", "attn_c", "total_c")
    }
    cnts = {d: np.zeros(n_lag_bins, dtype=np.int64) for d in (1, 2)}

    act_f = active.to(torch.float64)
    n_act = act_f.sum(dim=-1, keepdim=True).clamp_min(1.0)  # (B, L, 1)
    # Only evaluate steps with >= 2 active parents (otherwise softmax is trivial)
    nontriv = active & (n_act > 1.5)
    mask_np = nontriv.numpy()
    lag_np = lag_mat.numpy()[mask_np]
    d_np = d_mat.numpy()[mask_np]
    bin_idx = np.clip(np.searchsorted(edges, lag_np, side="right") - 1, 0, n_lag_bins - 1)

    for m_idx, model in enumerate(members):
        cond = model.cond_encoder(th, log_n)
        x = model.input_proj(batch.tokens)
        for blk in model.blocks:
            x = blk(x, cond)
        hidden = model.final_norm(x)

        ph = model.pointer_head
        steps = torch.arange(1, seq_len + 1, dtype=torch.float32)
        step_frac = steps.unsqueeze(0) / batch.m_sizes.to(torch.float32).unsqueeze(1)
        n_open_frac = batch.n_open_before.to(torch.float32) / batch.n_tips.to(torch.float32).unsqueeze(1)
        log_n_seq = log_n.unsqueeze(1).expand(bsz, seq_len)
        cond_seq = cond.unsqueeze(1).expand(bsz, seq_len, -1)
        q_in = torch.cat(
            [hidden, cond_seq, step_frac.unsqueeze(-1), n_open_frac.unsqueeze(-1), log_n_seq.unsqueeze(-1)],
            dim=-1,
        )
        q = ph.q_proj(q_in)
        k = ph.k_proj(hidden)
        attn = (torch.matmul(q, k.transpose(-2, -1)) * ph.scale).to(torch.float64)
        brel = ph._relative_bias_full(batch.open_before.to(torch.float32), batch.m_sizes, cond).to(torch.float64)

        # Center each term over active j at each step i (removes softmax gauge)
        attn_mean = (attn * act_f).sum(dim=-1, keepdim=True) / n_act
        brel_mean = (brel * act_f).sum(dim=-1, keepdim=True) / n_act
        attn_c = (attn - attn_mean).numpy()[mask_np]
        brel_c = (brel - brel_mean).numpy()[mask_np]
        total_c = attn_c + brel_c

        std_a = float(np.std(attn_c))
        std_b = float(np.std(brel_c))
        std_t = float(np.std(total_c))
        corr_bt = float(np.corrcoef(brel_c, total_c)[0, 1]) if std_b > 1e-12 and std_t > 1e-12 else 0.0
        corr_ab = float(np.corrcoef(attn_c, brel_c)[0, 1]) if std_a > 1e-12 and std_b > 1e-12 else 0.0
        corr_at = float(np.corrcoef(attn_c, total_c)[0, 1]) if std_a > 1e-12 and std_t > 1e-12 else 0.0
        member_stats.append(
            {
                "std_brel": std_b,
                "std_attn": std_a,
                "std_total": std_t,
                "corr_brel_total": corr_bt,
                "corr_attn_total": corr_at,
                "corr_attn_brel": corr_ab,
                "var_ratio_brel_to_total": (std_b**2) / max(std_t**2, 1e-12),
            }
        )

        for d_val in (1, 2):
            sel = d_np == d_val
            if np.any(sel):
                b_sel = bin_idx[sel]
                np.add.at(sums["brel_c"][d_val], b_sel, brel_c[sel])
                np.add.at(sums["attn_c"][d_val], b_sel, attn_c[sel])
                np.add.at(sums["total_c"][d_val], b_sel, total_c[sel])
                if m_idx == 0:
                    np.add.at(cnts[d_val], b_sel, 1)

    n_ens = len(members)
    binned: dict[str, Any] = {"bin_centers": centers.tolist()}
    for k in ("brel_c", "attn_c", "total_c"):
        binned[k] = {}
        for d_val in (1, 2):
            denom = np.maximum(cnts[d_val] * n_ens, 1)
            arr = np.where(cnts[d_val] > 0, sums[k][d_val] / denom, np.nan)
            binned[k][f"D{d_val}"] = [None if np.isnan(v) else float(v) for v in arr]
    binned["counts"] = {f"D{d_val}": cnts[d_val].tolist() for d_val in (1, 2)}

    agg = {
        key: float(np.mean([ms[key] for ms in member_stats]))
        for key in member_stats[0].keys()
    }
    return {"mean_stats": agg, "per_member": member_stats, "binned": binned}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract b_rel((i-j)/m, D) curves from 5-member sable checkpoints.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--n-tips", type=int, default=200)
    parser.add_argument("--n-grid", type=int, default=100)
    parser.add_argument("--n-diag-trees", type=int, default=20)
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo_root = _setup_timetreelm_path()

    from timetreelm.macroevolution import simulate_ads, simulate_clads, simulate_protracted
    from timetreelm.phylodynamics import simulate_bd, simulate_bdei, simulate_bdss
    from timetreelm.sbi import load_conditional_checkpoint
    from timetreelm.timetree import simulated_to_timetree

    device = torch.device("cpu")
    lags = np.linspace(1.0 / args.n_tips, 1.0, args.n_grid)

    viral_base = repo_root / "results/phylodeep_track_a_sable/checkpoints"
    macro_base = repo_root / "results/macroevolution_trophy_a_sable/checkpoints"
    ads_base = repo_root / "results/macroevolution_ads_sable/checkpoints"

    model_specs = {
        "ADS": {
            "ckpt_dir": ads_base,
            "prefix": "ADS_iso_shape",
            "theta_names": ["phi_s", "turnover"],
            "regimes": {
                "phi_0.40_to_0.20": [0.40, 0.20],
                "phi_0.50_to_0.20": [0.50, 0.20],
                "phi_1.00_to_0.20": [1.00, 0.20],
                "phi_1.25_to_0.20": [1.25, 0.20],
                "phi_0.50_to_0.00": [0.50, 0.00],
                "phi_0.50_to_0.50": [0.50, 0.50],
            },
            "diag_regimes": ["phi_0.40_to_0.20", "phi_1.25_to_0.20"],
        },
        "BDEI": {
            "ckpt_dir": viral_base,
            "prefix": "BDEI_shape",
            "theta_names": ["R0", "inc_ratio", "rho"],
            "regimes": {
                "R2.5_inc0.3_rho0.25": [2.5, 0.3, 0.25],
                "R2.5_inc1.5_rho0.25": [2.5, 1.5, 0.25],
                "R2.5_inc4.0_rho0.25": [2.5, 4.0, 0.25],
                "R2.5_inc4.0_rho0.50": [2.5, 4.0, 0.50],
            },
            "diag_regimes": ["R2.5_inc4.0_rho0.25"],
        },
        "BDSS": {
            "ckpt_dir": viral_base,
            "prefix": "BDSS_shape",
            "theta_names": ["R0", "x_tr", "f_ss", "rho"],
            "regimes": {
                "R2.5_x3.5_f0.15_rho0.25": [2.5, 3.5, 0.15, 0.25],
                "R2.5_x8.0_f0.10_rho0.25": [2.5, 8.0, 0.10, 0.25],
                "R2.5_x9.0_f0.06_rho0.25": [2.5, 9.0, 0.06, 0.25],
            },
            "diag_regimes": ["R2.5_x8.0_f0.10_rho0.25"],
        },
        "ClaDS": {
            "ckpt_dir": macro_base,
            "prefix": "ClaDS_iso_shape",
            "theta_names": ["sigma", "alpha", "turnover"],
            "regimes": {
                "sig0.10_a0.95_to0.20": [0.10, 0.95, 0.20],
                "sig0.45_a0.85_to0.20": [0.45, 0.85, 0.20],
                "sig0.75_a0.85_to0.20": [0.75, 0.85, 0.20],
            },
            "diag_regimes": ["sig0.45_a0.85_to0.20", "sig0.75_a0.85_to0.20"],
        },
        "Protracted": {
            "ckpt_dir": macro_base,
            "prefix": "Protracted_iso_shape",
            "theta_names": ["turnover", "comp_ratio"],
            "regimes": {
                "to0.20_comp0.25": [0.20, 0.25],
                "to0.20_comp1.00": [0.20, 1.00],
                "to0.20_comp2.00": [0.20, 2.00],
            },
            "diag_regimes": ["to0.20_comp0.25"],
        },
        "BD": {
            "ckpt_dir": viral_base,
            "prefix": "BD_shape",
            "theta_names": ["R0", "rho"],
            "regimes": {
                "R2.5_rho0.25": [2.5, 0.25],
                "R4.0_rho0.50": [4.0, 0.50],
            },
            "diag_regimes": ["R2.5_rho0.25"],
        },
    }

    rng = np.random.default_rng(2026)

    def sim_trees(model_name: str, theta: list[float], n_trees: int) -> list[Any]:
        seqs = []
        for _ in range(n_trees):
            if model_name == "ADS":
                phi_s, to = theta
                seqs.append(simulate_ads(1.0, phi_s, to, args.n_tips, rng=rng).seq)
            elif model_name == "BDEI":
                r0, inc, rho = theta
                seqs.append(simulated_to_timetree(simulate_bdei(r0, 4.0, inc, rho, args.n_tips, rng=rng)).seq)
            elif model_name == "BDSS":
                r0, xtr, fss, rho = theta
                seqs.append(simulated_to_timetree(simulate_bdss(r0, 4.0, xtr, fss, rho, args.n_tips, rng=rng)).seq)
            elif model_name == "ClaDS":
                sig, alp, to = theta
                seqs.append(simulate_clads(1.0, sig, alp, to, args.n_tips, rng=rng).seq)
            elif model_name == "Protracted":
                to, comp = theta
                seqs.append(simulate_protracted(1.0, to, comp, args.n_tips, rng=rng).seq)
            elif model_name == "BD":
                r0, rho = theta
                seqs.append(simulated_to_timetree(simulate_bd(r0, 4.0, rho, args.n_tips, rng=rng)).seq)
            else:
                raise ValueError(model_name)
        return seqs

    def _r(arr: np.ndarray, ndigits: int = 5) -> list[Any]:
        return np.round(arr, ndigits).tolist()

    out: dict[str, Any] = {
        "n_tips": args.n_tips,
        "lags": _r(lags, 5),
        "models": {},
    }

    for model_name, spec in model_specs.items():
        members = []
        for k in range(5):
            ckpt = spec["ckpt_dir"] / f"{spec['prefix']}_ens{k}.pt"
            m, _ = load_conditional_checkpoint(ckpt, device=device)
            m.to(device=device, dtype=torch.float32).eval()
            members.append(m)

        m_entry: dict[str, Any] = {
            "theta_names": spec["theta_names"],
            "n_ensemble": len(members),
            "regimes": {},
            "diagnostics": {},
        }

        print(f"\n=== {model_name} ===")
        for rname, theta in spec["regimes"].items():
            d1_list = []
            d2_list = []
            for m in members:
                b1, b2 = eval_b_rel_grid(m, theta, args.n_tips, lags)
                d1_list.append(b1)
                d2_list.append(b2)
            d1_arr = np.stack(d1_list, axis=0)  # (5, G)
            d2_arr = np.stack(d2_list, axis=0)  # (5, G)

            # Also compute mean-centered curves (removing per-member additive softmax gauge)
            # Gauge reference: average of (mean(b1) + mean(b2)) / 2 per member
            gauge = 0.5 * (d1_arr.mean(axis=1, keepdims=True) + d2_arr.mean(axis=1, keepdims=True))
            d1_c = d1_arr - gauge
            d2_c = d2_arr - gauge
            diff_d2_minus_d1 = d2_arr - d1_arr

            m_entry["regimes"][rname] = {
                "theta": theta,
                "raw_D1_members": _r(d1_arr),
                "raw_D2_members": _r(d2_arr),
                "centered_D1_mean": _r(d1_c.mean(axis=0)),
                "centered_D1_sd": _r(d1_c.std(axis=0, ddof=1)),
                "centered_D2_mean": _r(d2_c.mean(axis=0)),
                "centered_D2_sd": _r(d2_c.std(axis=0, ddof=1)),
                "diff_D2_minus_D1_mean": _r(diff_d2_minus_d1.mean(axis=0)),
                "diff_D2_minus_D1_sd": _r(diff_d2_minus_d1.std(axis=0, ddof=1)),
            }
            print(
                f"  {rname:26s} | "
                f"raw D2[0]={d2_arr[:,0].mean():+.3f}±{d2_arr[:,0].std(ddof=1):.3f}, "
                f"D2[-1]={d2_arr[:,-1].mean():+.3f}±{d2_arr[:,-1].std(ddof=1):.3f} | "
                f"D1[0]={d1_arr[:,0].mean():+.3f}±{d1_arr[:,0].std(ddof=1):.3f}, "
                f"D1[-1]={d1_arr[:,-1].mean():+.3f}±{d1_arr[:,-1].std(ddof=1):.3f} | "
                f"(D2-D1)[0]={diff_d2_minus_d1[:,0].mean():+.3f}±{diff_d2_minus_d1[:,0].std(ddof=1):.3f}"
            )

        for rname in spec["diag_regimes"]:
            theta = spec["regimes"][rname]
            seqs = sim_trees(model_name, theta, args.n_diag_trees)
            diag = compute_entanglement_diagnostic(members, theta, seqs)
            m_entry["diagnostics"][rname] = diag
            ms = diag["mean_stats"]
            print(
                f"  [DIAG {rname}] std(brel)={ms['std_brel']:.3f}, std(attn)={ms['std_attn']:.3f}, "
                f"std(tot)={ms['std_total']:.3f} | corr(brel,tot)={ms['corr_brel_total']:+.3f}, "
                f"corr(attn,tot)={ms['corr_attn_total']:+.3f}, corr(attn,brel)={ms['corr_attn_brel']:+.3f}"
            )

        out["models"][model_name] = m_entry

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, separators=(",", ":")))
    print(f"\nSaved {args.out_json} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()

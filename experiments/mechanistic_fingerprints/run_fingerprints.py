"""Compute and plot 2D mechanistic neutral-deviation and model-contrast residual fingerprints.

Evaluates trained fp32 5-member TimetreeLM ranked-shape ensembles on 100 simulated trees
per regime (n = 200 leaves) across:
  Row 1 (Viral phylodynamics, rho = 0.25):
    - BD neutral control (R0 = 2.5): flat white (~0 everywhere, Theorem 1)
    - BDEI vs. neutral (R0 = 2.5, gamma/eps_inc = 2.0): early donor enrichment + late exposed-tip depletion
    - BDSS vs. neutral (R0 = 2.5, X_SS = 7.0, f_SS = 0.10): broad superspreader wedge + ancestral depletion
    - BDSS vs. best-fit BDEI residual: log(q_BDSS / q_BDEI(eta_hat_MLE)) on BDSS trees
  Row 2 (Macroevolution, matched mean normalized Colless imbalance):
    - ClaDS vs. neutral (sigma = 0.41, alpha = 0.85, eps = 0.20): deep ancestral depletion of persistent slow clades
    - ADS vs. neutral (phi_s = 0.40, eps = 0.20): sharp age-only newborn-speciation ribbon along diagonal
    - ClaDS vs. best-fit ADS residual: log(q_ClaDS / q_ADS(eta_hat_MLE)) on ClaDS trees

Usage:
    CUDA_VISIBLE_DEVICES="" python experiments/mechanistic_fingerprints/run_fingerprints.py
    python experiments/mechanistic_fingerprints/run_fingerprints.py --plot-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_here = Path(__file__).resolve()
EXP_REPO_ROOT = _here.parents[2] if len(_here.parents) > 2 else Path.home() / "re" / "timetreelm-experiments"
DEFAULT_OUT_DIR = EXP_REPO_ROOT / "results" / "mechanistic_fingerprints"
DEFAULT_FIG_PATH = (
    EXP_REPO_ROOT.parent.parent / "writing" / "farmrats2-tex" / "figures" / "mechanistic_fingerprints.pdf"
)

ARIAL_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "STIXGeneral:italic",
    "mathtext.fallback": "stixsans",
    "font.size": 9.4,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def run_computation(out_dir: Path, n_trees: int = 100, n_tips: int = 200, n_bins: int = 36) -> None:
    import torch

    repo_root = Path(os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "farmrats2")))
    sys.path.insert(0, str(repo_root / "src"))
    sys.path.insert(0, str(repo_root))

    from farmrats2.conditional import EnsembleConditionalPointer
    from farmrats2.macroevolution import colless_index, simulate_ads, simulate_clads
    from farmrats2.phylodynamics import simulate_bd, simulate_bdei, simulate_bdss
    from farmrats2.sbi import load_conditional_checkpoint
    from farmrats2.timetree import simulated_to_timetree
    from farmrats2.tokenizer import collate_events

    viral_base = repo_root / "results/phylodeep_track_a_sable/checkpoints"
    macro_base = repo_root / "results/macroevolution_trophy_a_sable/checkpoints"
    ads_base = repo_root / "results/macroevolution_ads_sable/checkpoints"

    def load_shape_ens(ckpt_dir: Path, prefix: str, device: torch.device, n_ens: int = 5) -> EnsembleConditionalPointer:
        members = []
        for k in range(n_ens):
            m, _ = load_conditional_checkpoint(ckpt_dir / f"{prefix}_ens{k}.pt", device=device)
            m.to(device=device, dtype=torch.float32).eval()
            members.append(m)
        return EnsembleConditionalPointer(members).to(device=device, dtype=torch.float32).eval()

    @torch.no_grad()
    def total_shape_ll(model: EnsembleConditionalPointer, eta: np.ndarray, seqs: list) -> float:
        th = torch.tensor(eta, dtype=torch.float32).unsqueeze(0).expand(len(seqs), -1)
        return float(model.log_prob(seqs, th).sum().item())

    @torch.no_grad()
    def compute_binned_log_ratio(
        model_num: EnsembleConditionalPointer,
        eta_num: np.ndarray,
        seqs: list,
        *,
        model_den: EnsembleConditionalPointer | None = None,
        eta_den: np.ndarray | None = None,
        batch_size: int = 20,
    ) -> tuple[np.ndarray, np.ndarray]:
        sum_grid = np.zeros((n_bins, n_bins), dtype=np.float64)
        cnt_grid = np.zeros((n_bins, n_bins), dtype=np.int64)
        depth_norm = model_num.members[0].config.depth_norm

        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            batch = collate_events(chunk, depth_norm=depth_norm)
            bsz = batch.batch_size
            th_num = torch.tensor(eta_num, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
            lp_num, _ = model_num.forward_distributions(batch, th_num)
            active = (batch.open_before > 0) & batch.step_mask.unsqueeze(-1)
            safe_num = torch.where(active, lp_num.to(torch.float64), torch.full_like(lp_num, -1e30, dtype=torch.float64))
            log_q_num = torch.log_softmax(safe_num, dim=-1)

            if model_den is None:
                d_f64 = batch.open_before.to(torch.float64)
                n_f64 = batch.n_open_before.to(torch.float64).unsqueeze(-1).clamp_min(1.0)
                log_q_den = torch.where(
                    active, torch.log(d_f64.clamp_min(1.0)) - torch.log(n_f64), torch.zeros_like(d_f64)
                )
            else:
                th_den = torch.tensor(eta_den, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
                lp_den, _ = model_den.forward_distributions(batch, th_den)
                safe_den = torch.where(
                    active, lp_den.to(torch.float64), torch.full_like(lp_den, -1e30, dtype=torch.float64)
                )
                log_q_den = torch.log_softmax(safe_den, dim=-1)

            diff = torch.where(active, log_q_num - log_q_den, torch.zeros_like(log_q_num)).numpy()
            act_np = active.numpy()
            m_sizes = batch.m_sizes.numpy()

            for b in range(bsz):
                m = int(m_sizes[b])
                lb = m - 1
                ii, jj = np.nonzero(act_np[b, :lb, :lb])
                if len(ii) == 0:
                    continue
                vals = diff[b, ii, jj]
                bi = np.clip(((ii + 1) / m * n_bins).astype(np.int64), 0, n_bins - 1)
                bj = np.clip((jj / m * n_bins).astype(np.int64), 0, n_bins - 1)
                np.add.at(sum_grid, (bi, bj), vals)
                np.add.at(cnt_grid, (bi, bj), 1)

        mean_grid = np.full((n_bins, n_bins), np.nan, dtype=np.float64)
        ok = cnt_grid > 0
        mean_grid[ok] = sum_grid[ok] / cnt_grid[ok]
        return mean_grid, cnt_grid

    t0 = time.perf_counter()
    device = torch.device("cpu")
    rng = np.random.default_rng(2026)

    # ---- Viral phylodynamics (n = 200, rho = 0.25) ----
    print(f"Loading viral ensembles and simulating {n_trees} trees/model (n={n_tips})...", flush=True)
    bd_ens = load_shape_ens(viral_base, "BD_shape", device)
    bdei_ens = load_shape_ens(viral_base, "BDEI_shape", device)
    bdss_ens = load_shape_ens(viral_base, "BDSS_shape", device)

    eta_bd = np.array([2.5, 0.25])
    eta_bdei = np.array([2.5, 2.0, 0.25])
    eta_bdss = np.array([2.5, 7.0, 0.10, 0.25])

    bd_seqs = [simulated_to_timetree(simulate_bd(2.5, 4.0, 0.25, n_tips, rng=rng)).seq for _ in range(n_trees)]
    bdei_seqs = [simulated_to_timetree(simulate_bdei(2.5, 4.0, 8.0, 0.25, n_tips, rng=rng)).seq for _ in range(n_trees)]
    bdss_seqs = [simulated_to_timetree(simulate_bdss(2.5, 4.0, 7.0, 0.10, 0.25, n_tips, rng=rng)).seq for _ in range(n_trees)]

    # Fine 2D MLE fit of BDEI (R0, inc_ratio | rho=0.25) to BDSS trees (using first 40 trees for speed, then verify)
    best_bdei_ll, best_bdei_eta = -1e18, None
    for r0_g in np.linspace(1.4, 3.6, 12):
        for inc_g in np.geomspace(0.25, 4.0, 13):
            ll = total_shape_ll(bdei_ens, np.array([r0_g, inc_g, 0.25]), bdss_seqs[:30])
            if ll > best_bdei_ll:
                best_bdei_ll, best_bdei_eta = ll, np.array([float(r0_g), float(inc_g), 0.25])
    ll_bdss_on_bdss = total_shape_ll(bdss_ens, eta_bdss, bdss_seqs) / n_trees
    ll_bestbdei_on_bdss = total_shape_ll(bdei_ens, best_bdei_eta, bdss_seqs) / n_trees
    print(
        f"  Best-fit BDEI on BDSS: R0={best_bdei_eta[0]:.2f}, inc_ratio={best_bdei_eta[1]:.2f} | "
        f"mean ΔLL(BDSS - best BDEI) = {ll_bdss_on_bdss - ll_bestbdei_on_bdss:+.2f} nats/tree",
        flush=True,
    )

    bd_nd, bd_cnt = compute_binned_log_ratio(bd_ens, eta_bd, bd_seqs)
    bdei_nd, bdei_cnt = compute_binned_log_ratio(bdei_ens, eta_bdei, bdei_seqs)
    bdss_nd, bdss_cnt = compute_binned_log_ratio(bdss_ens, eta_bdss, bdss_seqs)
    bdss_vs_bestbdei, bvb_cnt = compute_binned_log_ratio(
        bdss_ens, eta_bdss, bdss_seqs, model_den=bdei_ens, eta_den=best_bdei_eta
    )

    # ---- Macroevolution (n = 200, matched mean normalized Colless) ----
    print(f"Loading macro ensembles and matching Colless imbalance (n={n_tips})...", flush=True)
    clads_ens = load_shape_ens(macro_base, "ClaDS_iso_shape", device)
    ads_ens = load_shape_ens(ads_base, "ADS_iso_shape", device)

    eta_ads = np.array([0.40, 0.20])
    ads_tts = [simulate_ads(1.0, 0.40, 0.20, n_tips, rng=rng) for _ in range(n_trees)]
    ads_seqs = [tt.seq for tt in ads_tts]
    ads_col_arr = np.array([colless_index(s) for s in ads_seqs], dtype=np.float64)

    # Match ClaDS sigma to ADS mean Colless
    best_sig, best_diff, clads_seqs, clads_col_arr = 0.41, 1e9, None, None
    for sig_cand in [0.38, 0.40, 0.41, 0.42, 0.44]:
        cand_seqs = [simulate_clads(1.0, sig_cand, 0.85, 0.20, n_tips, rng=rng).seq for _ in range(n_trees)]
        c_arr = np.array([colless_index(s) for s in cand_seqs], dtype=np.float64)
        print(
            f"  ClaDS sigma={sig_cand:.2f}: Colless={c_arr.mean():.4f}±{c_arr.std():.4f} "
            f"(target ADS={ads_col_arr.mean():.4f}±{ads_col_arr.std():.4f})",
            flush=True,
        )
        if abs(c_arr.mean() - ads_col_arr.mean()) < best_diff:
            best_diff, best_sig, clads_seqs, clads_col_arr = abs(c_arr.mean() - ads_col_arr.mean()), sig_cand, cand_seqs, c_arr

    eta_clads = np.array([best_sig, 0.85, 0.20])

    # Fine 2D MLE fit of ADS (phi_s, eps) to ClaDS trees
    best_ads_ll, best_ads_eta = -1e18, None
    for phi_g in np.linspace(0.30, 0.90, 13):
        for eps_g in np.linspace(0.0, 0.70, 8):
            ll = total_shape_ll(ads_ens, np.array([phi_g, eps_g]), clads_seqs[:30])
            if ll > best_ads_ll:
                best_ads_ll, best_ads_eta = ll, np.array([float(phi_g), float(eps_g)])
    ll_clads_on_clads = total_shape_ll(clads_ens, eta_clads, clads_seqs) / n_trees
    ll_bestads_on_clads = total_shape_ll(ads_ens, best_ads_eta, clads_seqs) / n_trees
    print(
        f"  Best-fit ADS on ClaDS: phi_s={best_ads_eta[0]:.2f}, eps={best_ads_eta[1]:.2f} | "
        f"mean ΔLL(ClaDS - best ADS) = {ll_clads_on_clads - ll_bestads_on_clads:+.2f} nats/tree",
        flush=True,
    )

    clads_nd, clads_cnt = compute_binned_log_ratio(clads_ens, eta_clads, clads_seqs)
    ads_nd, ads_cnt = compute_binned_log_ratio(ads_ens, eta_ads, ads_seqs)
    clads_vs_bestads, cva_cnt = compute_binned_log_ratio(
        clads_ens, eta_clads, clads_seqs, model_den=ads_ens, eta_den=best_ads_eta
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "fingerprints_grids.npz",
        bd_nd=bd_nd, bd_cnt=bd_cnt,
        bdei_nd=bdei_nd, bdei_cnt=bdei_cnt,
        bdss_nd=bdss_nd, bdss_cnt=bdss_cnt,
        bdss_vs_bestbdei=bdss_vs_bestbdei, bvb_cnt=bvb_cnt,
        clads_nd=clads_nd, clads_cnt=clads_cnt,
        ads_nd=ads_nd, ads_cnt=ads_cnt,
        clads_vs_bestads=clads_vs_bestads, cva_cnt=cva_cnt,
    )
    meta = {
        "n_trees": n_trees,
        "n_tips": n_tips,
        "n_bins": n_bins,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "viral": {
            "bd_max_abs_nd": float(np.nanmax(np.abs(bd_nd))),
            "bdei_eta": eta_bdei.tolist(),
            "bdei_max_abs_nd": float(np.nanmax(np.abs(bdei_nd))),
            "bdss_eta": eta_bdss.tolist(),
            "bdss_max_abs_nd": float(np.nanmax(np.abs(bdss_nd))),
            "best_fit_bdei_on_bdss_eta": best_bdei_eta.tolist(),
            "mean_delta_ll_bdss_minus_best_bdei": float(ll_bdss_on_bdss - ll_bestbdei_on_bdss),
            "bdss_vs_bestbdei_max_abs": float(np.nanmax(np.abs(bdss_vs_bestbdei))),
        },
        "macro": {
            "clads_eta": eta_clads.tolist(),
            "clads_colless_mean": float(clads_col_arr.mean()),
            "clads_colless_sd": float(clads_col_arr.std()),
            "ads_eta": eta_ads.tolist(),
            "ads_colless_mean": float(ads_col_arr.mean()),
            "ads_colless_sd": float(ads_col_arr.std()),
            "best_fit_ads_on_clads_eta": best_ads_eta.tolist(),
            "mean_delta_ll_clads_minus_best_ads": float(ll_clads_on_clads - ll_bestads_on_clads),
            "clads_max_abs_nd": float(np.nanmax(np.abs(clads_nd))),
            "ads_max_abs_nd": float(np.nanmax(np.abs(ads_nd))),
            "clads_vs_bestads_max_abs": float(np.nanmax(np.abs(clads_vs_bestads))),
        },
    }
    (out_dir / "fingerprints_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved results to {out_dir} in {meta['elapsed_sec']:.1f}s", flush=True)


def render_figure(out_dir: Path, out_fig: Path) -> None:
    plt.rcParams.update(ARIAL_RC)
    d = np.load(out_dir / "fingerprints_grids.npz")
    meta = json.loads((out_dir / "fingerprints_meta.json").read_text())

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(
        2, 3, figsize=(10.6, 6.55), gridspec_kw={"hspace": 0.40, "wspace": 0.22}
    )

    # ---- Row 1: Viral phylodynamics ----
    v_mats = [d["bdei_nd"], d["bdss_nd"], d["bdss_vs_bestbdei"]]
    inc_hat = meta["viral"]["best_fit_bdei_on_bdss_eta"][1]
    r0_hat = meta["viral"]["best_fit_bdei_on_bdss_eta"][0]
    v_ttls = [
        "(a) Viral BDEI vs. neutral",
        "(b) Viral BDSS vs. neutral",
        "(c) BDSS vs. best-fit BDEI",
    ]
    vmax_v = float(np.nanpercentile(np.abs(np.concatenate([m[np.isfinite(m)] for m in v_mats])), 99.2))
    vmax_v = max(round(vmax_v, 2), 0.35)

    for idx, (ax, mat, ttl) in enumerate(zip(axes[0], v_mats, v_ttls, strict=True)):
        im0 = ax.imshow(
            mat, origin="upper", cmap=cmap, vmin=-vmax_v, vmax=vmax_v,
            extent=[0.0, 1.0, 1.0, 0.0], interpolation="nearest",
        )
        ax.set_title(ttl, pad=7)
        ax.set_xlabel("Parent depth $j / m$")
        if idx == 0:
            ax.set_ylabel("Event depth $i / m$")
        else:
            ax.set_yticklabels([])
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Crisp mechanistic callouts in empty upper-right triangles (Row 1)
    axes[0, 0].text(
        0.95, 0.93, "Exposed refractory:\nthin donor ridge +\nlate tip depletion",
        transform=axes[0, 0].transAxes, ha="right", va="top", fontsize=7.6, color="#125540",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef8f4", edgecolor="#66b89c", lw=0.7),
    )
    axes[0, 0].annotate("", xy=(0.35, 0.35), xytext=(0.56, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))
    axes[0, 0].annotate("", xy=(0.87, 0.87), xytext=(0.78, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.95))

    axes[0, 1].text(
        0.95, 0.93, "Superspreading:\nbroad burst wedge +\nancestral depletion",
        transform=axes[0, 1].transAxes, ha="right", va="top", fontsize=7.6, color="#483d8b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f3f2fa", edgecolor="#9e9ac8", lw=0.7),
    )
    axes[0, 1].annotate("", xy=(0.45, 0.49), xytext=(0.64, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))

    axes[0, 2].text(
        0.95, 0.93,
        f"Best-fit BDEI MLE\n($R_0$={r0_hat:.1f}, $\\gamma/\\varepsilon_{{\\mathrm{{inc}}}}$={inc_hat:.1f})\nmisses bursts & tips",
        transform=axes[0, 2].transAxes, ha="right", va="top", fontsize=7.4, color="#2b2b2b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f9fc", edgecolor="#bfc6d0", lw=0.7),
    )
    axes[0, 2].annotate("", xy=(0.40, 0.47), xytext=(0.58, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))
    axes[0, 2].annotate("", xy=(0.90, 0.91), xytext=(0.79, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))

    cbar0 = fig.colorbar(im0, ax=axes[0].ravel().tolist(), fraction=0.021, pad=0.018)
    cbar0.set_ticks([-0.3, -0.15, 0.0, 0.15, 0.3])
    cbar0.set_ticklabels(["$-0.30$", "$-0.15$", "0", "$+0.15$", "$+0.30$"])
    cbar0.set_label(r"Log-ratio $\log(q_1 / q_2)$")

    # ---- Row 2: Matched-Colless Macroevolution ----
    m_mats = [d["clads_nd"], d["ads_nd"], d["clads_vs_bestads"]]
    cl_sig = meta["macro"]["clads_eta"][0]
    cl_col = meta["macro"]["clads_colless_mean"]
    ad_col = meta["macro"]["ads_colless_mean"]
    ad_phi_hat = meta["macro"]["best_fit_ads_on_clads_eta"][0]
    m_ttls = [
        f"(d) ClaDS vs. neutral (Colless {cl_col:.3f})",
        f"(e) ADS vs. neutral (Colless {ad_col:.3f})",
        "(f) ClaDS vs. best-fit ADS",
    ]
    vmax_m = float(np.nanpercentile(np.abs(np.concatenate([m[np.isfinite(m)] for m in m_mats])), 98.5))
    vmax_m = max(round(vmax_m, 1), 2.2)

    for idx, (ax, mat, ttl) in enumerate(zip(axes[1], m_mats, m_ttls, strict=True)):
        im1 = ax.imshow(
            mat, origin="upper", cmap=cmap, vmin=-vmax_m, vmax=vmax_m,
            extent=[0.0, 1.0, 1.0, 0.0], interpolation="nearest",
        )
        ax.set_title(ttl, pad=7)
        ax.set_xlabel("Parent depth $j / m$")
        if idx == 0:
            ax.set_ylabel("Event depth $i / m$")
        else:
            ax.set_yticklabels([])
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Crisp mechanistic callouts in empty upper-right triangles (Row 2)
    axes[1, 0].text(
        0.95, 0.93,
        f"Heritable rates ($\\sigma$={cl_sig:.2f}):\nearly slow clades stay\ndepleted permanently",
        transform=axes[1, 0].transAxes, ha="right", va="top", fontsize=7.6, color="#1f4e8c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef4fb", edgecolor="#7ea6d6", lw=0.7),
    )
    axes[1, 0].annotate("", xy=(0.15, 0.80), xytext=(0.54, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.95))

    axes[1, 1].text(
        0.95, 0.93,
        "Age-dependent ($\\phi_s$=0.40):\nsharp newborn ribbon;\nresets on every split",
        transform=axes[1, 1].transAxes, ha="right", va="top", fontsize=7.6, color="#a64300",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3ea", edgecolor="#e69b66", lw=0.7),
    )
    axes[1, 1].annotate("", xy=(0.62, 0.63), xytext=(0.72, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))

    axes[1, 2].text(
        0.95, 0.93,
        f"Best-fit ADS MLE ($\\phi_s$={ad_phi_hat:.2f})\nover-predicts newborns,\nmisses slow clades",
        transform=axes[1, 2].transAxes, ha="right", va="top", fontsize=7.4, color="#2b2b2b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f9fc", edgecolor="#bfc6d0", lw=0.7),
    )
    axes[1, 2].annotate("", xy=(0.17, 0.82), xytext=(0.52, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.95))
    axes[1, 2].annotate("", xy=(0.68, 0.68), xytext=(0.75, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.95))

    cbar1 = fig.colorbar(im1, ax=axes[1].ravel().tolist(), fraction=0.021, pad=0.018)
    cbar1.set_ticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    cbar1.set_ticklabels(["$-2.0$", "$-1.0$", "0", "$+1.0$", "$+2.0$"])
    cbar1.set_label(r"Log-ratio $\log(q_1 / q_2)$")

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved publication Figure 6 to {out_fig}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and plot 2D mechanistic tree-shape fingerprints.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-fig", type=Path, default=DEFAULT_FIG_PATH)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--n-trees", type=int, default=100)
    args = parser.parse_args()

    if not args.plot_only:
        run_computation(args.out_dir, n_trees=args.n_trees)
    render_figure(args.out_dir, args.out_fig)


if __name__ == "__main__":
    main()

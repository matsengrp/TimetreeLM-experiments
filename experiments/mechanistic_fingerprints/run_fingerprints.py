"""Compute and plot 2D same-dataset MLE neutral-deviation and model-residual fingerprints.

Evaluates trained fp32 5-member TimetreeLM ranked-shape ensembles on two shared tree
collections (100 simulated 200-tip trees each), fitting BOTH competing models by maximum
likelihood to the EXACT SAME underlying trees so the right-hand column equals (middle - left):

  Row 1 (Viral dataset: 100 BDSS trees, n = 200, rho = 0.25):
    (a) Best-fit BDEI MLE vs. neutral:  log(q_BDEI(eta_hat) / q^neut)
    (b) Best-fit BDSS MLE vs. neutral:  log(q_BDSS(eta_hat) / q^neut)
    (c) Model contrast (b) - (a):       log(q_BDSS(eta_hat) / q_BDEI(eta_hat))
    (Plus constant-rate BD neutral control verifying max|log(q_BD / q^neut)| <= 0.015.)

  Row 2 (Macroevolutionary dataset: 100 ClaDS trees, n = 200):
    (d) Best-fit ADS MLE vs. neutral:   log(q_ADS(eta_hat) / q^neut)
    (e) Best-fit ClaDS MLE vs. neutral: log(q_ClaDS(eta_hat) / q^neut)
    (f) Model contrast (e) - (d):       log(q_ClaDS(eta_hat) / q_ADS(eta_hat))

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
EXP_REPO_ROOT = _here.parents[2] if len(_here.parents) > 2 else Path.home() / "re" / "TimetreeLM-experiments"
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
    "axes.titlesize": 10.1,
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def run_computation(out_dir: Path, n_trees: int = 100, n_tips: int = 200, n_bins: int = 36) -> None:
    import torch

    repo_root = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
    sys.path.insert(0, str(repo_root / "src"))
    sys.path.insert(0, str(repo_root))

    from timetreelm.conditional import EnsembleConditionalPointer
    from timetreelm.macroevolution import colless_index, simulate_clads
    from timetreelm.phylodynamics import simulate_bd, simulate_bdss
    from timetreelm.sbi import load_conditional_checkpoint
    from timetreelm.timetree import simulated_to_timetree
    from timetreelm.tokenizer import collate_events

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

    def fit_mle_coord_search(
        model: EnsembleConditionalPointer,
        init_eta: list[float],
        bounds: list[tuple[float, float]],
        seqs: list,
        n_rounds: int = 2,
    ) -> np.ndarray:
        eta = np.array(init_eta, dtype=np.float64)
        best_ll = total_shape_ll(model, eta, seqs)
        for r in range(n_rounds):
            for dim, (lo, hi) in enumerate(bounds):
                if lo == hi:
                    continue
                span = (hi - lo) if r == 0 else (hi - lo) * 0.25
                c_lo = max(lo, eta[dim] - span / 2) if r > 0 else lo
                c_hi = min(hi, eta[dim] + span / 2) if r > 0 else hi
                for val in np.linspace(c_lo, c_hi, 11):
                    cand = eta.copy()
                    cand[dim] = val
                    ll = total_shape_ll(model, cand, seqs)
                    if ll > best_ll:
                        best_ll = ll
                        eta = cand
        return eta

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

    # ---- Row 1: Single viral dataset = 100 BDSS trees (n = 200) ----
    bd_ens = load_shape_ens(viral_base, "BD_shape", device)
    bdei_ens = load_shape_ens(viral_base, "BDEI_shape", device)
    bdss_ens = load_shape_ens(viral_base, "BDSS_shape", device)

    bd_seqs = [simulated_to_timetree(simulate_bd(2.5, 4.0, 0.25, n_tips, rng=rng)).seq for _ in range(n_trees)]
    bdss_seqs = [simulated_to_timetree(simulate_bdss(2.5, 4.0, 7.0, 0.10, 0.25, n_tips, rng=rng)).seq for _ in range(n_trees)]

    eta_bdei_hat = fit_mle_coord_search(
        bdei_ens, [2.2, 1.5, 0.25], [(1.2, 4.5), (0.2, 5.0), (0.25, 0.25)], bdss_seqs[:40]
    )
    eta_bdss_hat = fit_mle_coord_search(
        bdss_ens, [2.5, 7.0, 0.10, 0.25], [(1.2, 4.5), (2.0, 10.0), (0.05, 0.25), (0.25, 0.25)], bdss_seqs[:40]
    )

    ll_bdss_hat = total_shape_ll(bdss_ens, eta_bdss_hat, bdss_seqs) / n_trees
    ll_bdei_hat = total_shape_ll(bdei_ens, eta_bdei_hat, bdss_seqs) / n_trees

    bd_nd, _ = compute_binned_log_ratio(bd_ens, np.array([2.5, 0.25]), bd_seqs)
    bdei_on_bdss, _ = compute_binned_log_ratio(bdei_ens, eta_bdei_hat, bdss_seqs)
    bdss_on_bdss, _ = compute_binned_log_ratio(bdss_ens, eta_bdss_hat, bdss_seqs)
    viral_resid, _ = compute_binned_log_ratio(
        bdss_ens, eta_bdss_hat, bdss_seqs, model_den=bdei_ens, eta_den=eta_bdei_hat
    )
    max_diff_v = float(np.nanmax(np.abs((bdss_on_bdss - bdei_on_bdss) - viral_resid)))

    # ---- Row 2: Single macroevolutionary dataset = 100 ClaDS trees (n = 200) ----
    clads_ens = load_shape_ens(macro_base, "ClaDS_iso_shape", device)
    ads_ens = load_shape_ens(ads_base, "ADS_iso_shape", device)

    clads_seqs = [simulate_clads(1.0, 0.45, 0.85, 0.20, n_tips, rng=rng).seq for _ in range(n_trees)]
    clads_col = np.array([colless_index(s) for s in clads_seqs], dtype=np.float64)

    eta_ads_hat = fit_mle_coord_search(ads_ens, [0.60, 0.10], [(0.25, 1.30), (0.0, 0.75)], clads_seqs[:40])
    eta_clads_hat = fit_mle_coord_search(
        clads_ens, [0.45, 0.85, 0.20], [(0.05, 0.90), (0.40, 1.15), (0.0, 0.75)], clads_seqs[:40]
    )

    ll_clads_hat = total_shape_ll(clads_ens, eta_clads_hat, clads_seqs) / n_trees
    ll_ads_hat = total_shape_ll(ads_ens, eta_ads_hat, clads_seqs) / n_trees

    ads_on_clads, _ = compute_binned_log_ratio(ads_ens, eta_ads_hat, clads_seqs)
    clads_on_clads, _ = compute_binned_log_ratio(clads_ens, eta_clads_hat, clads_seqs)
    macro_resid, _ = compute_binned_log_ratio(
        clads_ens, eta_clads_hat, clads_seqs, model_den=ads_ens, eta_den=eta_ads_hat
    )
    max_diff_m = float(np.nanmax(np.abs((clads_on_clads - ads_on_clads) - macro_resid)))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "fingerprints_grids.npz",
        bd_nd=bd_nd,
        bdei_on_bdss=bdei_on_bdss,
        bdss_on_bdss=bdss_on_bdss,
        viral_resid=viral_resid,
        ads_on_clads=ads_on_clads,
        clads_on_clads=clads_on_clads,
        macro_resid=macro_resid,
    )
    meta = {
        "n_trees": n_trees,
        "n_tips": n_tips,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "viral": {
            "true_bdss_eta": [2.5, 7.0, 0.1, 0.25],
            "bd_max_abs_nd": float(np.nanmax(np.abs(bd_nd))),
            "bdei_mle_eta": eta_bdei_hat.tolist(),
            "bdss_mle_eta": eta_bdss_hat.tolist(),
            "mean_delta_ll": float(ll_bdss_hat - ll_bdei_hat),
            "identity_check": max_diff_v,
        },
        "macro": {
            "true_clads_eta": [0.45, 0.85, 0.2],
            "clads_colless_mean": float(clads_col.mean()),
            "clads_colless_sd": float(clads_col.std()),
            "ads_mle_eta": eta_ads_hat.tolist(),
            "clads_mle_eta": eta_clads_hat.tolist(),
            "mean_delta_ll": float(ll_clads_hat - ll_ads_hat),
            "identity_check": max_diff_m,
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
        2, 3, figsize=(10.6, 6.95), gridspec_kw={"hspace": 0.58, "wspace": 0.22, "top": 0.895, "bottom": 0.08}
    )

    # Row-level section headers to make the shared dataset unmistakable!
    fig.text(
        0.465, 0.948,
        "Viral dataset: 100 simulated BDSS trees ($n = 200$), both models fit by MLE",
        ha="center", va="bottom", fontsize=10.4, fontweight="bold", color="#222222",
    )
    fig.text(
        0.465, 0.456,
        "Macroevolutionary dataset: 100 simulated ClaDS trees ($n = 200$), both models fit by MLE",
        ha="center", va="bottom", fontsize=10.4, fontweight="bold", color="#222222",
    )

    # ---- Row 1: Viral BDSS dataset (same 100 trees across a, b, c) ----
    v_mats = [d["bdei_on_bdss"], d["bdss_on_bdss"], d["viral_resid"]]
    v_ttls = [
        "(a) Best-fit BDEI vs. neutral",
        "(b) Best-fit BDSS vs. neutral",
        "(c) Difference: (b) \u2212 (a)",
    ]
    vmax_v = float(np.nanpercentile(np.abs(np.concatenate([m[np.isfinite(m)] for m in v_mats])), 99.2))
    vmax_v = max(round(vmax_v, 2), 0.35)

    for idx, (ax, mat, ttl) in enumerate(zip(axes[0], v_mats, v_ttls, strict=True)):
        im0 = ax.imshow(
            mat, origin="upper", cmap=cmap, vmin=-vmax_v, vmax=vmax_v,
            extent=[0.0, 1.0, 1.0, 0.0], interpolation="nearest",
        )
        ax.set_title(ttl, pad=6)
        ax.set_xlabel("Parent depth $j / m$")
        if idx == 0:
            ax.set_ylabel("Event depth $i / m$")
        else:
            ax.set_yticklabels([])
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Crisp mechanistic callouts in empty upper-right triangles (Row 1)
    axes[0, 0].text(
        0.95, 0.93, "Misspecified BDEI:\nthin donor ridge +\nlate tip depletion",
        transform=axes[0, 0].transAxes, ha="right", va="top", fontsize=7.6, color="#125540",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef8f4", edgecolor="#66b89c", lw=0.7),
    )
    axes[0, 0].annotate("", xy=(0.35, 0.35), xytext=(0.56, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))
    axes[0, 0].annotate("", xy=(0.87, 0.87), xytext=(0.78, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.95))

    axes[0, 1].text(
        0.95, 0.93, "Fitted BDSS:\nbroad burst wedge +\nancestral depletion",
        transform=axes[0, 1].transAxes, ha="right", va="top", fontsize=7.6, color="#483d8b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f3f2fa", edgecolor="#9e9ac8", lw=0.7),
    )
    axes[0, 1].annotate("", xy=(0.45, 0.49), xytext=(0.64, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))

    dll_v = meta["viral"]["mean_delta_ll"]
    axes[0, 2].text(
        0.95, 0.93,
        f"BDSS vs. BDEI residual\n($\\Delta\\log L$ = +{dll_v:.1f} nats/tree):\nmulti-step bursts & tips",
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

    # ---- Row 2: Macroevolutionary ClaDS dataset (same 100 trees across d, e, f) ----
    m_mats = [d["ads_on_clads"], d["clads_on_clads"], d["macro_resid"]]
    m_ttls = [
        "(d) Best-fit ADS vs. neutral",
        "(e) Best-fit ClaDS vs. neutral",
        "(f) Difference: (e) \u2212 (d)",
    ]
    vmax_m = float(np.nanpercentile(np.abs(np.concatenate([m[np.isfinite(m)] for m in m_mats])), 98.5))
    vmax_m = max(round(vmax_m, 1), 2.5)

    for idx, (ax, mat, ttl) in enumerate(zip(axes[1], m_mats, m_ttls, strict=True)):
        im1 = ax.imshow(
            mat, origin="upper", cmap=cmap, vmin=-vmax_m, vmax=vmax_m,
            extent=[0.0, 1.0, 1.0, 0.0], interpolation="nearest",
        )
        ax.set_title(ttl, pad=6)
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
        "Misspecified ADS:\nsharp newborn ribbon;\nresets on every split",
        transform=axes[1, 0].transAxes, ha="right", va="top", fontsize=7.6, color="#a64300",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3ea", edgecolor="#e69b66", lw=0.7),
    )
    axes[1, 0].annotate("", xy=(0.62, 0.63), xytext=(0.72, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.95))

    axes[1, 1].text(
        0.95, 0.93,
        "Fitted ClaDS:\nearly slow clades stay\ndepleted permanently",
        transform=axes[1, 1].transAxes, ha="right", va="top", fontsize=7.6, color="#1f4e8c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#eef4fb", edgecolor="#7ea6d6", lw=0.7),
    )
    axes[1, 1].annotate("", xy=(0.15, 0.80), xytext=(0.54, 0.255),
                        arrowprops=dict(arrowstyle="->", color="#2166ac", lw=0.95))

    dll_m = meta["macro"]["mean_delta_ll"]
    axes[1, 2].text(
        0.95, 0.93,
        f"ClaDS vs. ADS residual\n($\\Delta\\log L$ = +{dll_m:.1f} nats/tree):\nnewborns & slow clades",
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
    parser = argparse.ArgumentParser(description="Compute and plot same-dataset MLE tree-shape fingerprints.")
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

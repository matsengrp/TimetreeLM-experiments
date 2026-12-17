"""Train 40-epoch BCR BioProject TimetreeLM models and render Figure 4 (neutral_deviation.pdf).

Reproduces `results/bcr_heatmaps/bcr_3panel_meta.json`, `results/bcr_heatmaps/bcr_3panel_grids.npz`,
and `figures/neutral_deviation.pdf` (truncated to shared populated rank range 0..35).

Usage:
    python experiments/bcr_heatmaps/run_3panel.py --plot-only
    python experiments/bcr_heatmaps/run_3panel.py --data-dir /path/to/bcr_csvs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARIAL_RC = {
    "font.size": 10.5,
    "axes.titlesize": 11.4,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "font.family": "Arial",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial",
    "mathtext.fallback": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
plt.rcParams.update(ARIAL_RC)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "bcr_heatmaps"
DEFAULT_FIG_PATH = REPO_ROOT.parent.parent / "writing" / "farmrats2-tex" / "figures" / "neutral_deviation.pdf"


def render_figure(npz_path: Path, out_fig: Path, max_rank_inclusive: int = 35, min_cnt: int = 10) -> None:
    d = np.load(npz_path)
    R = max_rank_inclusive + 1  # ranks 0..35 -> 36 cells
    pairs = [
        (d["jaffe_nd"], d["jaffe_cnt"], "(a) Jaffe"),
        (d["noisy_nd"], d["noisy_cnt"], "(b) Tang PRJNA591804"),
        (d["clean_nd"], d["clean_cnt"], "(c) Tang PRJNA381394"),
    ]
    mats = []
    for nd, cnt, _ in pairs:
        arr = nd[:R, :R].copy()
        arr[cnt[:R, :R] < min_cnt] = np.nan
        mats.append(arr)

    vmax = float(np.nanpercentile(np.abs(np.concatenate([m[np.isfinite(m)] for m in mats])), 99))
    vmax = max(vmax, 2.5)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35), sharey=True)
    for idx, (ax, mat, (_, _, ttl)) in enumerate(zip(axes, mats, pairs, strict=True)):
        im = ax.imshow(mat, origin="upper", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(ttl, pad=7)
        ax.set_xlabel("Parent rank $j$")
        if idx == 0:
            ax.set_ylabel("Event step $i$")
        ax.set_xlim(-0.5, R - 0.5)
        ax.set_ylim(R - 0.5, -0.5)

    # Clear in-panel cues in the empty upper-right triangles (j > i)
    axes[0].text(
        0.95, 0.93, "Clean baseline\n(recent enriched)",
        transform=axes[0].transAxes, ha="right", va="top", fontsize=8.4, color="#2b2b2b",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f7f9fc", edgecolor="#c9ced6", lw=0.7),
    )
    axes[0].annotate(
        "", xy=(16, 17), xytext=(24.5, 7.2),
        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.05),
    )

    axes[1].text(
        0.95, 0.93, "Sequencing-error\npolytomy trough",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=8.4, color="#9e1b22", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fdeaea", edgecolor="#d68a8e", lw=0.75),
    )
    axes[1].annotate(
        "", xy=(10.5, 20.5), xytext=(22.0, 7.2),
        arrowprops=dict(arrowstyle="->", color="#9e1b22", lw=1.1),
    )

    axes[2].text(
        0.95, 0.93, "Artifact absent;\nmatches Jaffe",
        transform=axes[2].transAxes, ha="right", va="top", fontsize=8.4, color="#127054", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#e6f5ef", edgecolor="#66b89c", lw=0.75),
    )

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cbar.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cbar.set_ticklabels(["$-3$", "$-2$", "$-1$", "0 (neutral)", "$+1$", "$+2$", "$+3$"])
    cbar.set_label(r"Neutral deviation $\log(q_\phi / q^{\mathrm{neut}})$")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3-panel neutral-deviation figure (ranks 0..{max_rank_inclusive}) to {out_fig}", flush=True)


def train_and_save(data_dir: Path, out_dir: Path) -> None:
    import pandas as pd

    from timetreelm.diagnostics import compute_diagnostic_grids
    from timetreelm.model import FarmratsPointer, PointerConfig
    from timetreelm.training import TrainConfig, evaluate_nll, train_pointer_model
    from timetreelm.tree import newick_to_events

    def load_and_train(df: pd.DataFrame, label: str, seed: int) -> tuple:
        rng = np.random.default_rng(seed)
        seqs = []
        for nwk in df["newick"].tolist():
            seq = newick_to_events(nwk, clip_root_name="naive", rng=rng)
            if 3 <= seq.n_tips <= 50:
                seqs.append(seq)
        perm = rng.permutation(len(seqs))
        n_train = int(0.8 * len(seqs))
        train_s = [seqs[i] for i in perm[:n_train]]
        test_s = [seqs[i] for i in perm[n_train:]]
        model = FarmratsPointer(
            PointerConfig(isochronous=False, d_model=64, num_heads=4, num_layers=3, dropout=0.05)
        )
        t0 = time.perf_counter()
        res = train_pointer_model(
            model,
            train_s,
            val_data=None,
            config=TrainConfig(
                epochs=40,
                batch_size=128,
                lr=3e-3,
                scheduler="cosine",
                restore_best=False,
                seed=seed,
                device="cuda",
            ),
        )
        # No validation set: score the final-epoch model, so the test set never selects a checkpoint.
        test_nll = evaluate_nll(model, test_s, device="cuda")
        print(
            f"[{label}] n_total={len(seqs)} (test={len(test_s)}) | test_nll={test_nll:.3f} | {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        grids = compute_diagnostic_grids(model.eval(), test_s, batch_size=128)
        return grids, test_nll, len(seqs), len(test_s)

    df_jaffe = pd.read_csv(data_dir / "wyatt-10x-1p5m_fs-all-UnmutInv_paired-merged_trees_2024-11-22.csv")
    df_tang = pd.read_csv(data_dir / "tang-deepshm-prod-UnmutInv_igh_trees_2024-08-08.csv")
    is_b = df_tang["sample_id"].str.startswith("B")
    df_tang_clean = df_tang[is_b].reset_index(drop=True)
    df_tang_noisy = df_tang[~is_b].reset_index(drop=True)

    g_jaffe, nll_j, nt_j, nv_j = load_and_train(df_jaffe, "Jaffe", seed=10)
    g_noisy, nll_n, nt_n, nv_n = load_and_train(df_tang_noisy, "Tang PRJNA591804", seed=11)
    g_clean, nll_c, nt_c, nv_c = load_and_train(df_tang_clean, "Tang PRJNA381394", seed=12)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "bcr_3panel_grids.npz",
        jaffe_nd=g_jaffe.mean_neutral_log_ratio,
        jaffe_cnt=g_jaffe.active_counts,
        noisy_nd=g_noisy.mean_neutral_log_ratio,
        noisy_cnt=g_noisy.active_counts,
        clean_nd=g_clean.mean_neutral_log_ratio,
        clean_cnt=g_clean.active_counts,
    )
    meta = {
        "jaffe": {"n_total": nt_j, "n_test": nv_j, "test_nll": nll_j},
        "tang_PRJNA591804": {"n_total": nt_n, "n_test": nv_n, "test_nll": nll_n},
        "tang_PRJNA381394": {"n_total": nt_c, "n_test": nv_c, "test_nll": nll_c},
    }
    (out_dir / "bcr_3panel_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="BCR 3-panel neutral-deviation training and plotting")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with Jaffe & Tang CSVs")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-fig", type=Path, default=DEFAULT_FIG_PATH)
    parser.add_argument("--plot-only", action="store_true", help="Render figure from saved bcr_3panel_grids.npz")
    args = parser.parse_args()

    if not args.plot_only:
        if args.data_dir is None:
            raise SystemExit("Provide --data-dir or pass --plot-only to render from committed grids.")
        train_and_save(args.data_dir, args.out_dir)

    render_figure(args.out_dir / "bcr_3panel_grids.npz", args.out_fig, max_rank_inclusive=35, min_cnt=10)


if __name__ == "__main__":
    main()

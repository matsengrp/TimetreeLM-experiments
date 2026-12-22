#!/usr/bin/env python3
"""Generate publication-quality candidate panels and full Figure 3 mockups for Options 1 & 2.

Reads committed JSON summaries in ~/re/TimetreeLM-experiments/results/ and writes four PDFs
to ~/writing/farmrats2-tex/notes/fig3a_candidates/ (without touching main figures/):
  1. fig3_candidate_option1_inversion.pdf   (full 3-panel Fig 3 with Option 1 in panel a)
  2. fig3_candidate_option2_ood.pdf         (full 3-panel Fig 3 with Option 2 in panel a)
  3. option1_inference_inversion_detail.pdf (2-panel deep dive for Option 1)
  4. option2_ood_typicality_detail.pdf      (2-panel deep dive for Option 2)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

RESULTS_ROOT = Path.home() / "re" / "TimetreeLM-experiments" / "results"
OUT_DIR = Path.home() / "writing" / "farmrats2-tex" / "notes" / "fig3a_candidates"

ARIAL_RC = {
    "font.size": 10.5,
    "axes.titlesize": 11.4,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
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

# Shared palette matching Figs. 3b, 3c, 5b
COL_BD = "#1b9e77"
COL_BDEI = "#c03a65"
COL_BDSS = "#7570b3"
COL_TIMING = "#386cb0"
COL_ORANGE = "#d95f02"
COL_SLATE = "#55606e"


def _clean_axes(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, which="major", axis=grid_axis, alpha=0.22, lw=0.6)
        ax.grid(False, which="minor")
    else:
        ax.grid(False, which="both")


def _draw_existing_panel_b_kl(ax: plt.Axes, track_a: dict) -> None:
    a4 = track_a["A4_kl_localization"]
    z = np.asarray(a4["BDEI_vs_BD"]["bin_centers"])
    bdei_off = np.asarray(a4["BDEI_vs_BD"]["kl_offdiag_by_bin"])
    bdei_tot = np.asarray(a4["BDEI_vs_BD"]["kl_total_by_bin"])
    bdss_off = np.asarray(a4["BDSS_vs_BD"]["kl_offdiag_by_bin"])
    bdss_tot = np.asarray(a4["BDSS_vs_BD"]["kl_total_by_bin"])
    bd_ctrl_off = np.asarray(a4["BD_vs_Neutral"]["kl_offdiag_by_bin"])

    bdei_tot_nats = a4["BDEI_vs_BD"]["mean_tree_kl_total"]
    bdei_off_pct = 100.0 * a4["BDEI_vs_BD"]["offdiag_fraction"]
    bdss_tot_nats = a4["BDSS_vs_BD"]["mean_tree_kl_total"]
    bdss_off_pct = 100.0 * a4["BDSS_vs_BD"]["offdiag_fraction"]
    bd_ctrl_pct = 100.0 * a4["BD_vs_Neutral"]["offdiag_fraction"]

    ax.plot(z, bdei_tot, color=COL_BDEI, lw=2.2, label=f"BDEI $\\|$ BD total ({bdei_tot_nats:.1f} nats)")
    ax.plot(z, bdei_off, color=COL_BDEI, lw=1.4, ls="--", label=f"BDEI parent ({bdei_off_pct:.1f}%)")
    ax.fill_between(z, 0, bdei_off, color=COL_BDEI, alpha=0.14)
    ax.plot(z, bdss_tot, color=COL_BDSS, lw=2.2, label=f"BDSS $\\|$ BD total ({bdss_tot_nats:.1f} nats)")
    ax.plot(z, bdss_off, color=COL_BDSS, lw=1.4, ls="--", label=f"BDSS parent ({bdss_off_pct:.1f}%)")
    ax.fill_between(z, 0, bdss_off, color=COL_BDSS, alpha=0.14)
    ax.plot(z, bd_ctrl_off, color="#333333", lw=1.5, ls=":", label=f"BD $\\|$ Neut parent ({bd_ctrl_pct:.1f}%)")
    ax.annotate(
        "BDEI: dashed $\\approx$ solid\n(97% parent choice)",
        xy=(0.40, 0.056),
        xytext=(0.51, 0.065),
        fontsize=7.0,
        color="#8f2146",
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COL_BDEI, lw=0.9),
    )
    ax.annotate(
        "BDSS: gap = event\ntype (47%)",
        xy=(0.42, 0.027),
        xytext=(0.61, 0.044),
        fontsize=6.9,
        color="#544e8c",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=COL_BDSS, lw=0.9),
    )
    ax.text(
        0.04,
        0.0024,
        "Control: BD parent = 0 (exchangeable)",
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="#333333",
        style="italic",
    )
    ax.set_xlabel("Normalized Event Depth $i / m$")
    ax.set_ylabel("Mean KL per Event (nats)")
    ax.set_title("(b) Per-Event KL Localization", pad=8)
    _clean_axes(ax, grid_axis="y")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", loc="upper right", fontsize=7.4)


def _draw_existing_panel_c_fisher(ax: plt.Axes, track_b: dict) -> None:
    b3 = track_b["B3_nested_fisher"]
    rows = [
        ("BD", "R_0", "BD: $R_0$"),
        ("BD", "infectious_period", "BD: $1/\\gamma$"),
        ("BDEI", "R_0", "BDEI: $R_0$"),
        ("BDEI", "inc_ratio", "BDEI: $\\gamma/\\varepsilon_{\\mathrm{inc}}$"),
        ("BDEI", "infectious_period", "BDEI: $1/\\gamma$"),
        ("BDSS", "R_0", "BDSS: $R_0$"),
        ("BDSS", "x_transmission", "BDSS: $X_{\\mathrm{SS}}$"),
        ("BDSS", "fraction_ss", "BDSS: $f_{\\mathrm{SS}}$"),
        ("BDSS", "infectious_period", "BDSS: $1/\\gamma$"),
    ]
    ylbls, sh_vals, tm_vals = [], [], []
    for m, pname, lbl in rows:
        idx = b3[m]["param_names"].index(pname)
        ylbls.append(lbl)
        sh_vals.append(100.0 * b3[m]["shape_fraction"][idx])
        tm_vals.append(100.0 * b3[m]["timing_fraction"][idx])
    y = np.arange(len(ylbls))
    ax.barh(y, sh_vals, color=COL_BD, alpha=0.90, label="Shape $\\mathcal{I}_{\\mathrm{shape}}$")
    ax.barh(y, tm_vals, left=sh_vals, color=COL_TIMING, alpha=0.90, label="Timing $\\mathcal{I}_{\\mathrm{timing}}$")
    for idx, (sp, tp) in enumerate(zip(sh_vals, tm_vals, strict=True)):
        if sp >= 14.0:
            ax.text(sp / 2.0, idx, f"{sp:.0f}%", va="center", ha="center", color="white", fontsize=8.4, fontweight="bold")
        if tp >= 14.0:
            ax.text(sp + tp / 2.0, idx, f"{tp:.0f}%", va="center", ha="center", color="white", fontsize=8.4, fontweight="bold")
    for sep in (1.5, 4.5):
        ax.axhline(sep, color="#444444", lw=0.7, ls=":", alpha=0.55)
    ax.set_yticks(y, ylbls)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Empirical Fisher Info (%)")
    ax.set_title("(c) Nested Shape-vs.-Timing Fisher", pad=22)
    _clean_axes(ax, grid_axis="")
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=2,
        fontsize=8.6,
        handlelength=1.3,
        columnspacing=1.0,
        borderaxespad=0.1,
    )


def _draw_option1_rho_scatter(ax: plt.Axes, inv: dict, *, regime: str = "clinical_tau_sd10", title: str) -> None:
    reg = inv["fig3_regimes"][regime]
    pr = reg["parameter_recovery"]
    for m, col, marker in [("BD", COL_BD, "o"), ("BDEI", COL_BDEI, "^"), ("BDSS", COL_BDSS, "s")]:
        st = pr[m]["sampling_proba"]
        ax.scatter(
            st["y_true"],
            st["y_pred_mean"],
            s=22,
            alpha=0.72,
            color=col,
            marker=marker,
            edgecolor="white",
            lw=0.35,
            label=f"{m} ($r={st['r']:.3f}$)",
            zorder=3,
        )
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1.2, alpha=0.8, zorder=2)

    # Empirical Zurich HIV-1 overlay (clinical +-10% prior around 9.4 yr vs cohort estimate 0.25)
    z_cfg = inv["zurich_hiv1_unknown_rho"]["clinical_tau_9p4_sd10"]["models"]["BDSS"]
    z_med = z_cfg["median"][3]
    z_lo = z_cfg["ci_025"][3]
    z_hi = z_cfg["ci_975"][3]
    ax.errorbar(
        [0.25],
        [z_med],
        yerr=[[z_med - z_lo], [z_hi - z_med]],
        fmt="*",
        ms=11.0,
        color="#e6a800",
        mec="#333333",
        mew=0.8,
        ecolor="#333333",
        elinewidth=1.35,
        capsize=3.2,
        zorder=6,
    )
    ax.annotate(
        f"Zurich HIV-1\n$\\hat{{\\rho}}={z_med:.2f}$ [{z_lo:.2f}, {z_hi:.2f}]",
        xy=(0.25, z_hi + 0.015),
        xytext=(0.03, 0.70),
        fontsize=7.3,
        fontweight="bold",
        color="#6e4f00",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff9e6", edgecolor="#d4a017", lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#6e4f00", lw=0.95, connectionstyle="arc3,rad=-0.15"),
        zorder=7,
    )

    acc = 100.0 * reg["model_selection"]["accuracy"]
    exact_corr = inv["exact_stadler_bd_check"][regime]["sampling_proba"]["corr_neural_vs_exact"]
    ax.text(
        0.97,
        0.04,
        f"Zero retraining ($\\pm 10\\%$ $1/\\gamma$ prior)\n3-way acc: {acc:.1f}%\nBD vs. exact Stadler: $r={exact_corr:.4f}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        color="#1d3557",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#eef4fb", edgecolor=COL_TIMING, lw=0.75, alpha=0.94),
    )

    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlabel("True (or Cohort) Sampling Fraction $\\rho$")
    ax.set_ylabel("Inferred Sampling Fraction $\\hat{\\rho}$")
    ax.set_title(title, pad=8)
    _clean_axes(ax, grid_axis="both")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", loc="upper left", fontsize=7.3)


def _draw_option2_2d_typicality(ax: plt.Axes, ood: dict, pd_ood: dict, *, title: str) -> None:
    # 2D (d_shape, d_timing) with square-root scale so both the 95% quarter-circle and Zurich raw are crisp!
    groups = ood["groups"]
    id_ds = np.array([r["d_shape"] for r in groups["in_dist_fig3"]])
    id_dt = np.array([r["d_timing"] for r in groups["in_dist_fig3"]])

    # 95% nominal null quarter-circle: d_joint^2 = d_shape^2 + d_timing^2 <= chi2_{6, 0.95}
    r95 = math.sqrt(12.591587243743977)
    ang = np.linspace(0.0, math.pi / 2.0, 200)
    cx = r95 * np.cos(ang)
    cy = r95 * np.sin(ang)
    ax.fill(
        np.concatenate([[0.0], cx, [0.0]]),
        np.concatenate([[0.0], cy, [0.0]]),
        color="#e9f5ef",
        alpha=0.65,
        zorder=1,
    )
    ax.plot(cx, cy, color="#127054", ls="--", lw=1.35, zorder=2)

    ax.scatter(
        id_ds,
        id_dt,
        s=15,
        color="#6c7a89",
        alpha=0.42,
        edgecolor="none",
        label="In-dist. (96% in)",
        zorder=3,
    )

    styles = [
        ("ood_bd_skyline", "BD Skyline ($R_0(t)$)", COL_ORANGE, "^", 28),
        ("ood_heritable_fitness", "Heritable fitness", COL_BDSS, "s", 26),
        ("ood_relaxed_clock", "Relaxed clock", COL_BDEI, "D", 24),
    ]
    for gname, lbl, col, mk, sz in styles:
        ds = np.array([r["d_shape"] for r in groups[gname]])
        dt = np.array([r["d_timing"] for r in groups[gname]])
        ax.scatter(
            ds,
            dt,
            s=sz,
            color=col,
            marker=mk,
            alpha=0.78,
            edgecolor="white",
            lw=0.35,
            label=lbl,
            zorder=4,
        )

    # Empirical Zurich HIV-1 raw -> de-rounded arrow
    zr = groups["zurich_raw"][0]
    zd_ds = float(np.mean([r["d_shape"] for r in groups["zurich_derounded"]]))
    zd_dt = float(np.mean([r["d_timing"] for r in groups["zurich_derounded"]]))
    ax.scatter([zr["d_shape"]], [zr["d_timing"]], s=95, marker="*", color="#e6a800", edgecolor="#222222", lw=0.8, zorder=7)
    ax.scatter([zd_ds], [zd_dt], s=85, marker="*", color="#2ca02c", edgecolor="#222222", lw=0.8, zorder=7)
    ax.annotate(
        "",
        xy=(zd_ds, zd_dt + 0.9),
        xytext=(zr["d_shape"], zr["d_timing"] - 1.2),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.3),
        zorder=6,
    )
    ax.text(
        zr["d_shape"] + 0.65,
        zr["d_timing"] - 0.5,
        "Zurich raw\n(18 ties)",
        fontsize=7.2,
        fontweight="bold",
        color="#7a5800",
        va="center",
        ha="left",
    )
    ax.text(
        zd_ds + 0.65,
        zd_dt,
        "Zurich\nde-rounded",
        fontsize=7.2,
        fontweight="bold",
        color="#1a6e1a",
        va="center",
        ha="left",
    )

    # Use square-root axis scaling so both the 95% region (0..3.55) and outliers (to 30) read effortlessly
    ax.set_xscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0.0)), lambda x: x * x))
    ax.set_yscale("function", functions=(lambda x: np.sqrt(np.maximum(x, 0.0)), lambda x: x * x))
    ax.set_xticks([0, 1, 3.55, 8, 15, 25])
    ax.set_xticklabels(["0", "1", "3.5", "8", "15", "25"])
    ax.set_yticks([0, 1, 3.55, 8, 15, 30])
    ax.set_yticklabels(["0", "1", "3.5", "8", "15", "30"])
    ax.set_xlim(0.0, 26.0)
    ax.set_ylim(0.0, 35.0)

    ax.text(0.22, 0.08, "95% typical", fontsize=7.3, fontweight="bold", color="#127054", ha="left", va="bottom")
    ax.text(
        0.97,
        0.04,
        "OOD AUROC (3 shifts)\nTimetreeLM: 0.94–0.98\nPhyloDeep: 0.33–0.79",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#1d3557",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#eef4fb", edgecolor=COL_TIMING, lw=0.75, alpha=0.94),
    )

    ax.set_xlabel("Shape Typicality Distance $d_{\\mathrm{shape}}$ ($\\sqrt{\\text{scale}}$)")
    ax.set_ylabel("Timing Typicality Distance $d_{\\mathrm{timing}}$ ($\\sqrt{\\text{scale}}$)")
    ax.set_title(title, pad=8)
    _clean_axes(ax, grid_axis="both")
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#cccccc",
        loc="upper left",
        fontsize=6.9,
        handletextpad=0.35,
        borderpad=0.32,
        labelspacing=0.3,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    track_a = json.loads(
        (RESULTS_ROOT / "viral_phylodynamics" / "sable_30k_ens5" / "track_a_summary.json").read_text()
    )
    track_b = json.loads(
        (RESULTS_ROOT / "viral_phylodynamics" / "sable_30k_ens5" / "track_b_summary.json").read_text()
    )
    inv = json.loads(
        (RESULTS_ROOT / "viral_inference_inversion" / "inference_inversion_summary.json").read_text()
    )
    pd_wr = json.loads(
        (RESULTS_ROOT / "viral_inference_inversion" / "phylodeep_wrong_rho.json").read_text()
    )
    ood = json.loads(
        (RESULTS_ROOT / "viral_ood_typicality" / "ood_typicality_summary.json").read_text()
    )
    pd_ood = json.loads(
        (RESULTS_ROOT / "viral_ood_typicality" / "phylodeep_ood_preds.json").read_text()
    )

    # 1. Full Figure 3 Candidate — Option 1 (Inference Inversion)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65))
    _draw_option1_rho_scatter(axes[0], inv, regime="clinical_tau_sd10", title="(a) Zero-Retraining Inference Inversion")
    _draw_existing_panel_b_kl(axes[1], track_a)
    _draw_existing_panel_c_fisher(axes[2], track_b)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig3_candidate_option1_inversion.pdf")
    plt.close(fig)

    # 2. Full Figure 3 Candidate — Option 2 (2D OOD Typicality)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.65))
    _draw_option2_2d_typicality(axes[0], ood, pd_ood, title="(a) 2D Out-of-Model Typicality")
    _draw_existing_panel_b_kl(axes[1], track_a)
    _draw_existing_panel_c_fisher(axes[2], track_b)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig3_candidate_option2_ood.pdf")
    plt.close(fig)

    # 3. Standalone 2-panel Deep Dive — Option 1
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    _draw_option1_rho_scatter(axes[0], inv, regime="clinical_tau_sd10", title="(a) Inferring Unknown $\\rho$ ($\\pm 10\\%$ $1/\\gamma$ Prior)")

    # Panel (b): R_0 MRE under unknown rho: TimetreeLM inverted vs PhyloDeep guessed rho
    models = ["BD", "BDEI", "BDSS"]
    x = np.arange(len(models))
    w = 0.19
    tt_known_tau = [inv["fig3_regimes"]["known_tau"]["parameter_recovery"][m]["R_0"]["mre"] for m in models]
    tt_clin_tau = [inv["fig3_regimes"]["clinical_tau_sd10"]["parameter_recovery"][m]["R_0"]["mre"] for m in models]
    cnn_mid = [pd_wr["scenarios"]["midpoint_0p5"]["CNN_CBLV"]["parameter_recovery"][m]["R_0"]["mre"] for m in models]
    cnn_half = [pd_wr["scenarios"]["half_rho"]["CNN_CBLV"]["parameter_recovery"][m]["R_0"]["mre"] for m in models]

    axes[1].bar(x - 1.5 * w, tt_known_tau, width=w, color=COL_BD, alpha=0.92, label="TimetreeLM (known $1/\\gamma$, $\\rho$ unknown)")
    axes[1].bar(x - 0.5 * w, tt_clin_tau, width=w, color=COL_TIMING, alpha=0.92, label="TimetreeLM ($\\pm 10\\%$ $1/\\gamma$, $\\rho$ unknown)")
    axes[1].bar(x + 0.5 * w, cnn_half, width=w, color=COL_ORANGE, alpha=0.90, label="PhyloDeep CNN ($\\hat{\\rho} = 0.5\\rho$)")
    axes[1].bar(x + 1.5 * w, cnn_mid, width=w, color=COL_SLATE, alpha=0.88, label="PhyloDeep CNN ($\\hat{\\rho} = 0.50$)")
    for bars, col in [
        (axes[1].containers[0], "#127054"),
        (axes[1].containers[1], "#224477"),
        (axes[1].containers[2], "#993d00"),
        (axes[1].containers[3], "#333333"),
    ]:
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)
    axes[1].set_xticks(x, models)
    axes[1].set_ylim(0, 0.31)
    axes[1].set_ylabel("$R_0$ Mean Relative Error (lower is better)")
    axes[1].set_title("(b) $R_0$ Error When $\\rho$ Is Unknown", pad=30)
    _clean_axes(axes[1], grid_axis="y")
    axes[1].legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=2,
        fontsize=7.3,
        columnspacing=0.9,
        handlelength=1.2,
    )
    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "option1_inference_inversion_detail.pdf")
    plt.close(fig)

    # 4. Standalone 2-panel Deep Dive — Option 2
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.95))
    _draw_option2_2d_typicality(axes[0], ood, pd_ood, title="(a) 2D Shape-vs.-Timing Martingale Typicality")

    ood_keys = ["ood_bd_skyline", "ood_relaxed_clock", "ood_heritable_fitness", "ood_semi_markov", "all_ood_pooled"]
    ood_lbls = ["BD Skyline\n($R_0(t)$)", "Relaxed\nClock", "Heritable\nFitness", "Semi-\nMarkov", "Pooled\n(all 200)"]
    x2 = np.arange(len(ood_keys))
    w2 = 0.26
    tt_auc = [ood["ood_auroc"][k]["d_joint_auroc"] for k in ood_keys]
    cnn_auc = [pd_ood["ood_auroc"]["CNN_CBLV"][k]["one_minus_maxp_auroc"] for k in ood_keys]
    ffnn_auc = [pd_ood["ood_auroc"]["FFNN_SS"][k]["one_minus_maxp_auroc"] for k in ood_keys]

    axes[1].axhline(0.50, color="#444444", ls="--", lw=1.1, zorder=1)
    axes[1].text(1.55, 0.518, "Random chance (0.50)", ha="center", va="bottom", fontsize=7.4, color="#444444", style="italic")
    b1 = axes[1].bar(x2 - w2, tt_auc, width=w2, color=COL_BD, alpha=0.92, label="TimetreeLM ($d_{\\mathrm{joint}}$)", zorder=3)
    b2 = axes[1].bar(x2, cnn_auc, width=w2, color=COL_ORANGE, alpha=0.90, label="PhyloDeep CNN", zorder=3)
    b3 = axes[1].bar(x2 + w2, ffnn_auc, width=w2, color=COL_SLATE, alpha=0.88, label="PhyloDeep FFNN", zorder=3)
    for bars, col in [(b1, "#127054"), (b2, "#993d00"), (b3, "#333333")]:
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
    axes[1].set_xticks(x2, ood_lbls)
    axes[1].set_ylim(0, 1.09)
    axes[1].set_ylabel("OOD Detection AUROC (vs. 300 Fig_3 trees)")
    axes[1].set_title("(b) OOD Detection vs. Silent Overconfidence", pad=22)
    _clean_axes(axes[1], grid_axis="y")
    axes[1].legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
        fontsize=7.6,
        columnspacing=0.9,
        handlelength=1.2,
    )
    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "option2_ood_typicality_detail.pdf")
    plt.close(fig)

    print(f"Wrote 4 candidate PDFs to {OUT_DIR}")


if __name__ == "__main__":
    main()

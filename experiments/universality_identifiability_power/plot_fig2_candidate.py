#!/usr/bin/env python3
"""Generate Candidate Figure 2 (1x2):
  (a) Near-Exact Neyman-Pearson Ceiling (BD) [unchanged from power_ident_results.json]
  (b) Local Identifiability Axis: Strictly Likelihood-Free Weibull-Dwell Semi-Markov BD
      (from weibull_speed_bd_congruence.json, strictly fp32 5-member TimetreeLM ensemble)

Renders genuine Arial (pdf.fonttype=42) matching plot_universality_figure_2x2.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = EXP_REPO_ROOT / "results" / "universality_identifiability_power"

C_TEAL = "#1b9e77"
C_ORANGE = "#d95f02"
C_RED = "#c44e52"
SEQ_N = {
    100: "#9ecae1",
    200: "#4292c6",
    350: "#2171b5",
    500: "#08306b",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "mathtext.cal": "STIXGeneral:italic",
            "mathtext.fallback": "stixsans",
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.8,
            "grid.color": "#dddddd",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def format_ratio(r: float) -> str:
    return f"{int(round(r))}\\times"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Candidate Figure 2 (NP ceiling + Semi-Markov BD congruence).")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--congruence-json",
        type=Path,
        default=RESULTS_DIR / "weibull_speed_bd_congruence.json",
    )
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=RESULTS_DIR / "figures" / "validation_ceiling_congruence_candidate.pdf",
    )
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args()

    configure_matplotlib()

    res = json.loads((args.results_dir / "power_ident_results.json").read_text())
    wb = json.loads(args.congruence_json.read_text())

    fig2 = plt.figure(figsize=(9.0, 3.45))
    gs2 = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.34, 1.0],
        wspace=0.22,
        left=0.075,
        right=0.93,
        top=0.90,
        bottom=0.145,
    )

    # -------------------------------------------------------------------------
    # (a) Near-Exact Neyman-Pearson Ceiling (BD)
    # -------------------------------------------------------------------------
    ax_a = fig2.add_subplot(gs2[0, 0])
    s2_rows = res["study2_np_efficiency"]["rows"]
    labels_n = {
        100: r"$n{=}100$ (unseen)",
        200: r"$n{=}200$",
        350: r"$n{=}350$",
        500: r"$n{=}500$",
    }
    markers_eta = {0.05: "o", 0.10: "s", 0.15: "D", 0.25: "^"}
    labels_eta = {
        0.05: r"$\eta{=}5\%$",
        0.10: r"$\eta{=}10\%$",
        0.15: r"$\eta{=}15\%$",
        0.25: r"$\eta{=}25\%$",
    }

    diag = np.linspace(0.68, 1.02, 200)
    ax_a.fill_between(diag, diag - 0.01, diag + 0.01, color="#e8f3ee", alpha=0.65, zorder=1)
    ax_a.plot(diag, diag, "--", color="#222222", lw=1.35, zorder=2)
    ax_a.text(
        0.752,
        0.773,
        r"Exact ceiling ($y = x$)",
        fontsize=7.0,
        color="#222222",
        rotation=30.5,
        ha="left",
        va="bottom",
        fontweight="bold",
    )

    for r in s2_rows:
        n_val = r["n_tips"]
        eta_val = round(r["eta"], 2)
        ax_a.scatter(
            r["auc_exact"],
            r["auc_neural"],
            color=SEQ_N[n_val],
            marker=markers_eta[eta_val],
            s=52,
            edgecolor="#1a1a1a",
            linewidth=0.65,
            zorder=4,
        )

    n_handles = [
        Line2D(
            [0],
            [0],
            ls="none",
            marker="o",
            ms=6.2,
            markerfacecolor=SEQ_N[nv],
            markeredgecolor="#1a1a1a",
            markeredgewidth=0.6,
            label=labels_n[nv],
        )
        for nv in [100, 200, 350, 500]
    ]
    eta_handles = [
        Line2D(
            [0],
            [0],
            ls="none",
            marker=markers_eta[ev],
            ms=5.8,
            markerfacecolor="#cccccc",
            markeredgecolor="#1a1a1a",
            markeredgewidth=0.7,
            label=labels_eta[ev],
        )
        for ev in [0.05, 0.10, 0.15, 0.25]
    ]
    leg_n = ax_a.legend(
        handles=n_handles,
        title="Tip count",
        title_fontsize=6.7,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.01),
        fontsize=6.5,
        frameon=True,
        framealpha=0.94,
        borderpad=0.30,
        handletextpad=0.4,
    )
    ax_a.add_artist(leg_n)
    ax_a.legend(
        handles=eta_handles,
        title=r"$R_0$ shift",
        title_fontsize=6.7,
        loc="lower right",
        bbox_to_anchor=(0.68, 0.01),
        fontsize=6.5,
        frameon=True,
        framealpha=0.94,
        borderpad=0.30,
        handletextpad=0.4,
    )

    max_dauc = max(abs(r["auc_exact"] - r["auc_neural"]) for r in s2_rows)
    r_lr_min = min(r["lr_corr"] for r in s2_rows)
    r_lr_max = max(r["lr_corr"] for r in s2_rows)
    ax_a.text(
        0.03,
        0.96,
        "All 16 $(n, \\eta)$ cells\n"
        + rf"Max $|\Delta\mathrm{{AUC}}| = {max_dauc:.3f}$"
        + "\n"
        + rf"$r(\mathrm{{LR}}_{{\mathrm{{exact}}}}, \mathrm{{LR}}_{{\mathrm{{neural}}}}) = {r_lr_min:.3f}$"
        + f"\u2013{r_lr_max:.3f}",
        transform=ax_a.transAxes,
        fontsize=6.85,
        va="top",
        ha="left",
        color="#0d5c45",
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.32", fc="#eef8f4", ec=C_TEAL, alpha=0.96, lw=0.85),
    )

    ax_a.set_xlim(0.69, 1.018)
    ax_a.set_ylim(0.69, 1.018)
    ax_a.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_a.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_a.set_xlabel("Exact Stadler NP LRT ROC AUC")
    ax_a.set_ylabel("TimetreeLM ROC AUC")
    ax_a.set_title("(a) Near-Exact Neyman\u2013Pearson Ceiling (BD)")
    ax_a.grid(True, alpha=0.5, zorder=0)

    # -------------------------------------------------------------------------
    # (b) Local Identifiability Axis: Likelihood-Free Semi-Markov BD Congruence
    # -------------------------------------------------------------------------
    ax_b = fig2.add_subplot(gs2[0, 1])
    p2d = wb["profile_2d"]
    rho_g = np.array(p2d["rho_grid"], dtype=np.float64)
    r0_g = np.array(p2d["r0_grid"], dtype=np.float64)
    Z_plot = np.array(p2d["neural_profile_delta_ll"], dtype=np.float64).T  # [i_r0, i_rho]

    levels = np.linspace(-24, 0, 25)
    Z_clip = np.clip(Z_plot, -24.0, 0.0)
    cf = ax_b.contourf(rho_g, r0_g, Z_clip, levels=levels, cmap="YlGnBu_r", extend="min")
    cs = ax_b.contour(
        rho_g,
        r0_g,
        Z_plot,
        levels=[-20, -10, -4, -1],
        colors="#2b3d4f",
        linewidths=0.65,
        alpha=0.65,
    )
    ax_b.clabel(cs, fmt="%d", fontsize=6.5, inline=True, inline_spacing=3)

    crho = np.array(p2d["cong_curve_rho"], dtype=np.float64)
    cr0 = np.array(p2d["cong_curve_r0"], dtype=np.float64)
    mask_c = (crho >= rho_g.min()) & (crho <= rho_g.max()) & (cr0 >= 1.38) & (cr0 <= 4.18)
    ax_b.plot(
        crho[mask_c],
        cr0[mask_c],
        "--",
        color="#111111",
        lw=1.7,
        zorder=4,
        label=r"Exact congruence $\mathcal{C}$",
    )

    r00, _tau0, rho0, _q0 = wb["base"]
    ax_b.scatter(
        [rho0],
        [r00],
        marker="*",
        s=120,
        color=C_ORANGE,
        edgecolor="black",
        linewidth=0.7,
        zorder=6,
        label=r"True $\theta_0$ ($\rho{=}0.25, R_0{=}2.5$)",
    )

    geom = wb["fisher"]["geometry_total_train_scales"]
    s_r0, _s_tau, s_rho = geom["scales_3d"]
    D2 = np.diag([s_rho, s_r0])
    v_min = D2 @ np.array(geom["profile_2d_vmin_std"], dtype=np.float64)
    if v_min[0] < 0:
        v_min = -v_min
    v_max = D2 @ np.array(geom["profile_2d_vmax_std"], dtype=np.float64)
    if v_max[0] < 0:
        v_max = -v_max

    s_cong = 0.16 / v_min[0]
    ax_b.annotate(
        "",
        xy=(rho0 + s_cong * v_min[0], r00 + s_cong * v_min[1]),
        xytext=(rho0 - 0.56 * s_cong * v_min[0], r00 - 0.56 * s_cong * v_min[1]),
        arrowprops=dict(arrowstyle="<->", color=C_RED, lw=2.1, mutation_scale=11),
        zorder=5,
    )
    s_ident = 0.11 / abs(v_max[0])
    ax_b.annotate(
        "",
        xy=(rho0 + s_ident * v_max[0], r00 + s_ident * v_max[1]),
        xytext=(rho0 - s_ident * v_max[0], r00 - s_ident * v_max[1]),
        arrowprops=dict(arrowstyle="<->", color="#0d6e4f", lw=2.1, mutation_scale=11),
        zorder=5,
    )

    ang_deg = geom["profile_2d_std_angle_deg"]
    curv_ratio = geom["profile_2d_curvature_ratio"]
    tip_cong = (rho0 + 0.95 * s_cong * v_min[0], r00 + 0.95 * s_cong * v_min[1])
    tip_ident = (rho0 + 0.80 * s_ident * v_max[0], r00 + 0.80 * s_ident * v_max[1])

    ax_b.annotate(
        "Non-identifiable axis\n" + rf"(within ${ang_deg:.1f}^\circ$ of exact $\mathcal{{C}}$)",
        xy=tip_cong,
        xytext=(0.355, 3.90),
        fontsize=6.6,
        color="#9e1b22",
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, alpha=0.94, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95),
        zorder=7,
    )
    ax_b.annotate(
        "Identifiable axis\n" + rf"(${format_ratio(curv_ratio)}$ steeper)",
        xy=tip_ident,
        xytext=(0.635, 2.38),
        fontsize=6.6,
        color="#0d6e4f",
        fontweight="bold",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, alpha=0.94, lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#0d6e4f", lw=0.95),
        zorder=7,
    )

    ax_b.set_xlim(rho_g.min(), rho_g.max())
    ax_b.set_ylim(1.38, 4.18)
    ax_b.set_aspect(s_rho / s_r0, adjustable="box")
    ax_b.set_anchor("W")

    ax_b.set_xlabel(r"Sampling probability $\rho$")
    ax_b.set_ylabel(r"Basic reproduction number $R_0$")
    ax_b.set_title("(b) Likelihood-Free Congruence (Semi-Markov BD)")
    ax_b.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93, borderpad=0.28)

    fig2.canvas.draw()
    pos_b = ax_b.get_position()
    cax = fig2.add_axes([pos_b.x1 + 0.012, pos_b.y0, 0.016, pos_b.height])
    cbar = fig2.colorbar(cf, cax=cax)
    cbar.set_label(r"Profile $\Delta\log L$ (nats, $\tau$ profiled)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)
    cbar.set_ticks([-24, -18, -12, -6, 0])

    args.out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(args.out_pdf, bbox_inches="tight", dpi=300)
    if args.out_png is not None:
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        fig2.savefig(args.out_png, bbox_inches="tight", dpi=240)
    plt.close(fig2)
    print(f"Saved candidate Figure 2 PDF -> {args.out_pdf}")
    if args.out_png is not None:
        print(f"Saved candidate Figure 2 PNG -> {args.out_png}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate publication-ready 1x2 main-text figures:
  figures/validation_ceiling_congruence.pdf  (Fig. 2: Exact NP ceiling & BD congruence)
  figures/power_fisher_audit.pdf             (Fig. 5: Amortized Bayesian power & Fisher audit)
and 1x2 Supplementary Figure (Propositions S2-S4 expressivity bounds):
  figures/expressivity_bounds_supp.pdf
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = EXP_REPO_ROOT / "results" / "universality_identifiability_power"

_parser = argparse.ArgumentParser(description="Generate Figure 6 and Supplementary Expressivity Bounds Figure.")
_parser.add_argument(
    "--results-dir",
    type=Path,
    default=RESULTS_DIR,
    help="Directory containing input JSON summaries.",
)
_parser.add_argument(
    "--out-dir",
    type=Path,
    default=RESULTS_DIR / "figures",
    help="Output directory for generated PDF figures.",
)
_args, _ = _parser.parse_known_args()
_args.out_dir.mkdir(parents=True, exist_ok=True)

SCRATCH = _args.results_dir
OUT_FIG2 = _args.out_dir / "validation_ceiling_congruence.pdf"
OUT_FIG5 = _args.out_dir / "power_fisher_audit.pdf"
OUT_SUPP = _args.out_dir / "expressivity_bounds_supp.pdf"

a1b = json.loads((SCRATCH / "exp_a1b_results.json").read_text())
a2 = json.loads((SCRATCH / "exp_a2_results.json").read_text())
c2 = json.loads((SCRATCH / "congruence_2d_profile.json").read_text())
res = json.loads((SCRATCH / "power_ident_results.json").read_text())

C_TEAL = "#1b9e77"    # Identifiable / clock-free shape green accents
C_MAGENTA = "#c03a65" # BDEI (matching Fig. 3b, distinct from shape green)
C_BLUE = "#386cb0"    # ClaDS (consistent across c & d)
C_ORANGE = "#d95f02"  # ADS (consistent across c & d)
C_PURPLE = "#7570b3"  # BDSS (consistent across c & d)
C_CHARCOAL = "#444444"  # Pairwise ClaDS vs. ADS contrast
C_RED = "#c44e52"     # Non-identifiable congruence floor / axis
C_GRAY = "#555555"

# Sequential 4-step slate-blue palette for quantitative tip count n in Panel (a)
SEQ_N = {
    100: "#9ecae1",
    200: "#4292c6",
    350: "#2171b5",
    500: "#08306b",
}

plt.rcParams.update({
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
})

# =========================================================================
# FIGURE 2 (1x2): Exact Neyman-Pearson Ceiling & BD Congruence Geometry
# =========================================================================
fig2 = plt.figure(figsize=(9.0, 3.45))
gs2 = gridspec.GridSpec(
    1, 2,
    width_ratios=[1.34, 1.0],
    wspace=0.22,
    left=0.075,
    right=0.93,
    top=0.90,
    bottom=0.145,
)

# -------------------------------------------------------------------------
# (a) Near-Exact Neyman-Pearson Ceiling (BD): y = x Exact-vs.-Neural Parity
# -------------------------------------------------------------------------
ax_a = fig2.add_subplot(gs2[0, 0])
s2_rows = res["study2_np_efficiency"]["rows"]
labels_n = {100: r"$n{=}100$ (unseen)", 200: r"$n{=}200$", 350: r"$n{=}350$", 500: r"$n{=}500$"}
markers_eta = {0.05: "o", 0.10: "s", 0.15: "D", 0.25: "^"}
labels_eta = {0.05: r"$\eta{=}5\%$", 0.10: r"$\eta{=}10\%$", 0.15: r"$\eta{=}15\%$", 0.25: r"$\eta{=}25\%$"}

# Exact ceiling reference line y = x
diag = np.linspace(0.68, 1.02, 200)
ax_a.fill_between(diag, diag - 0.01, diag + 0.01, color="#e8f3ee", alpha=0.65, zorder=1)
ax_a.plot(diag, diag, "--", color="#222222", lw=1.35, zorder=2)
ax_a.text(0.752, 0.773, r"Exact ceiling ($y = x$)", fontsize=7.0, color="#222222",
          rotation=30.5, ha="left", va="bottom", fontweight="bold")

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

# Clean split legends: tip count (sequential colors) & effect size (marker shapes)
n_handles = [
    Line2D([0], [0], ls="none", marker="o", ms=6.2, markerfacecolor=SEQ_N[nv],
           markeredgecolor="#1a1a1a", markeredgewidth=0.6, label=labels_n[nv])
    for nv in [100, 200, 350, 500]
]
eta_handles = [
    Line2D([0], [0], ls="none", marker=markers_eta[ev], ms=5.8, markerfacecolor="#cccccc",
           markeredgecolor="#1a1a1a", markeredgewidth=0.7, label=labels_eta[ev])
    for ev in [0.05, 0.10, 0.15, 0.25]
]
leg_n = ax_a.legend(handles=n_handles, title="Tip count", title_fontsize=6.7,
                    loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=6.5,
                    frameon=True, framealpha=0.94, borderpad=0.30, handletextpad=0.4)
ax_a.add_artist(leg_n)
ax_a.legend(handles=eta_handles, title=r"$R_0$ shift", title_fontsize=6.7,
            loc="lower right", bbox_to_anchor=(0.68, 0.01), fontsize=6.5,
            frameon=True, framealpha=0.94, borderpad=0.30, handletextpad=0.4)

max_dauc = max(abs(r["auc_exact"] - r["auc_neural"]) for r in s2_rows)
r_lr_min = min(r["lr_corr"] for r in s2_rows)
r_lr_max = max(r["lr_corr"] for r in s2_rows)
ax_a.text(0.03, 0.96,
          "All 16 $(n, \\eta)$ cells\n"
          + rf"Max $|\Delta\mathrm{{AUC}}| = {max_dauc:.3f}$" + "\n"
          + rf"$r(\mathrm{{LR}}_{{\mathrm{{exact}}}}, \mathrm{{LR}}_{{\mathrm{{neural}}}}) = {r_lr_min:.3f}$"
          + f"\u2013{r_lr_max:.3f}",
          transform=ax_a.transAxes, fontsize=6.85, va="top", ha="left", color="#0d5c45",
          linespacing=1.32,
          bbox=dict(boxstyle="round,pad=0.32", fc="#eef8f4", ec=C_TEAL, alpha=0.96, lw=0.85))

ax_a.set_xlim(0.69, 1.018)
ax_a.set_ylim(0.69, 1.018)
ax_a.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
ax_a.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
ax_a.set_xlabel("Exact Stadler NP LRT ROC AUC")
ax_a.set_ylabel("TimetreeLM ROC AUC")
ax_a.set_title("(a) Near-Exact Neyman\u2013Pearson Ceiling (BD)")
ax_a.grid(True, alpha=0.5, zorder=0)

# -------------------------------------------------------------------------
# (b) Local Identifiability Axis: Louca-Pennell Congruence (90-deg prior-box)
# -------------------------------------------------------------------------
ax_b = fig2.add_subplot(gs2[0, 1])
rho_g = np.array(c2["rho_grid"])
r0_g = np.array(c2["r0_grid"])
Z_plot = np.array(c2["neural_profile_delta_ll"]).T  # [i_r0, i_rho]

levels = np.linspace(-24, 0, 25)
Z_clip = np.clip(Z_plot, -24.0, 0.0)
cf = ax_b.contourf(rho_g, r0_g, Z_clip, levels=levels, cmap="YlGnBu_r", extend="min")
cs = ax_b.contour(rho_g, r0_g, Z_plot, levels=[-20, -10, -4, -1], colors="#2b3d4f",
                  linewidths=0.65, alpha=0.65)
ax_b.clabel(cs, fmt="%d", fontsize=6.5, inline=True, inline_spacing=3)

crho = np.array(c2["cong_curve_rho"])
cr0 = np.array(c2["cong_curve_r0"])
mask_c = (crho >= rho_g.min()) & (crho <= rho_g.max()) & (cr0 >= 1.38) & (cr0 <= 4.18)
ax_b.plot(crho[mask_c], cr0[mask_c], "--", color="#111111", lw=1.7, zorder=4,
          label=r"Exact Stadler curve $\mathcal{C}$")

rho0, r00 = 0.25, 2.5
ax_b.scatter([rho0], [r00], marker="*", s=120, color=C_ORANGE, edgecolor="black",
             linewidth=0.7, zorder=6, label=r"True $\theta_0$ ($\rho{=}0.25, R_0{=}2.5$)")

Fn = np.array(res["study1_congruence_bd"]["fisher_neural"])
s_r0, s_tau, s_rho = 4.0, 9.0, 0.99
S3 = np.diag([s_r0, s_tau, s_rho])
Fn_std = S3 @ Fn @ S3
idx_rr = [2, 0]
Sn_std = Fn_std[np.ix_(idx_rr, idx_rr)] - np.outer(Fn_std[idx_rr, 1], Fn_std[1, idx_rr]) / Fn_std[1, 1]
ev_n, vec_n = np.linalg.eigh(Sn_std)
D2 = np.diag([s_rho, s_r0])
v_min = D2 @ vec_n[:, 0]
if v_min[0] < 0:
    v_min = -v_min
v_max = D2 @ vec_n[:, 1]
if v_max[0] < 0:
    v_max = -v_max

s_cong = 0.16 / v_min[0]
ax_b.annotate("", xy=(rho0 + s_cong * v_min[0], r00 + s_cong * v_min[1]),
              xytext=(rho0 - 0.56 * s_cong * v_min[0], r00 - 0.56 * s_cong * v_min[1]),
              arrowprops=dict(arrowstyle="<->", color=C_RED, lw=2.1, mutation_scale=11), zorder=5)
s_ident = 0.11 / abs(v_max[0])
ax_b.annotate("", xy=(rho0 + s_ident * v_max[0], r00 + s_ident * v_max[1]),
              xytext=(rho0 - s_ident * v_max[0], r00 - s_ident * v_max[1]),
              arrowprops=dict(arrowstyle="<->", color="#0d6e4f", lw=2.1, mutation_scale=11), zorder=5)

ax_b.annotate("Non-identifiable axis\n" + r"(within $0.5^\circ$ of exact $\mathcal{C}$)",
              xy=(0.405, 3.14), xytext=(0.355, 3.90),
              fontsize=6.6, color="#9e1b22", fontweight="bold", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, alpha=0.94, lw=0.8),
              arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95), zorder=7)
ax_b.annotate("Identifiable axis\n" + r"($1{,}700\times$ steeper)",
              xy=(0.355, 2.09), xytext=(0.635, 2.34),
              fontsize=6.6, color="#0d6e4f", fontweight="bold", ha="right", va="center",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, alpha=0.94, lw=0.8),
              arrowprops=dict(arrowstyle="->", color="#0d6e4f", lw=0.95), zorder=7)

ax_b.set_xlim(rho_g.min(), rho_g.max())
ax_b.set_ylim(1.38, 4.18)
ax_b.set_aspect(s_rho / s_r0, adjustable="box")
ax_b.set_anchor("W")  # Left-align plot box in column so zero gully between (a) and (b)!

ax_b.set_xlabel(r"Sampling probability $\rho$")
ax_b.set_ylabel(r"Basic reproduction number $R_0$")
ax_b.set_title("(b) Local Identifiability Axis: BD Congruence")
ax_b.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93, borderpad=0.28)

fig2.canvas.draw()
pos_b = ax_b.get_position()
cax = fig2.add_axes([pos_b.x1 + 0.012, pos_b.y0, 0.016, pos_b.height])
cbar = fig2.colorbar(cf, cax=cax)
cbar.set_label(r"Profile $\Delta\log L$ (nats, $\tau$ profiled)", fontsize=7.8)
cbar.ax.tick_params(labelsize=7.2)
cbar.set_ticks([-24, -18, -12, -6, 0])

OUT_FIG2.parent.mkdir(parents=True, exist_ok=True)
fig2.savefig(OUT_FIG2, bbox_inches="tight", dpi=300)
plt.close(fig2)
print(f"Saved {OUT_FIG2}")

# =========================================================================
# FIGURE 5 (1x2): Amortized Bayesian Power Analysis & Neural Fisher Audit
# =========================================================================
fig5 = plt.figure(figsize=(9.0, 3.45))
gs5 = gridspec.GridSpec(
    1, 2,
    width_ratios=[1.08, 1.0],
    wspace=0.23,
    left=0.075,
    right=0.985,
    top=0.90,
    bottom=0.145,
)

# -------------------------------------------------------------------------
# (a) Amortized Bayesian Power Analysis (shared model palette with Panel b)
# -------------------------------------------------------------------------
ax_c = fig5.add_subplot(gs5[0, 0])
ns_m = [50, 100, 200, 500]
clads_030_t = [r["pow_cal05_timed"]*100 for r in res["study3_macro"]["clads_power"] if abs(r["sigma"]-0.30)<1e-6]
clads_030_s = [r["pow_cal05_shape"]*100 for r in res["study3_macro"]["clads_power"] if abs(r["sigma"]-0.30)<1e-6]
clads_045_t = [r["pow_cal05_timed"]*100 for r in res["study3_macro"]["clads_power"] if abs(r["sigma"]-0.45)<1e-6]
ads_065_t   = [r["pow_cal05_timed"]*100 for r in res["study3_macro"]["ads_power"] if abs(r["phi_s"]-0.65)<1e-6]
cva_t       = [r["acc_timed"]*100 for r in res["study3_macro"]["clads_vs_ads"]]
ns_v = [200, 350, 500]
bdss_35_t   = [r["pow_cal05_timed"]*100 for r in res["study4_viral"]["bdss_power"] if abs(r["x_ss"]-3.5)<1e-6]

# Global model grammar: ClaDS = Blue squares, ADS = Orange triangles,
# BDSS = Purple diamonds, ClaDS vs. ADS = Charcoal crosses
ax_c.plot(ns_m, clads_045_t, "-s", color="#1f4e8c", lw=1.9, ms=5.4, markeredgecolor="white", markeredgewidth=0.5,
          zorder=5, label=r"ClaDS ($\sigma{=}0.45$) vs. CRBD")
ax_c.plot(ns_m, clads_030_t, "-s", color=C_BLUE, lw=1.7, ms=5.0, markerfacecolor="white", markeredgewidth=1.4,
          zorder=4, label=r"ClaDS ($\sigma{=}0.30$) vs. CRBD")
ax_c.plot(ns_m, clads_030_s, "--s", color=C_BLUE, lw=1.25, ms=4.5, markerfacecolor="white", markeredgewidth=1.1, alpha=0.82,
          zorder=3, label=r"ClaDS ($\sigma{=}0.30$, shape only)")
ax_c.plot(ns_m, ads_065_t, "-^", color=C_ORANGE, lw=1.8, ms=5.5, markeredgecolor="white", markeredgewidth=0.5,
          zorder=5, label=r"ADS ($\phi_s{=}0.65$) vs. CRBD")
ax_c.plot(ns_v, bdss_35_t, "-D", color=C_PURPLE, lw=1.75, ms=5.0, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"BDSS ($X_{\mathrm{SS}}{=}3.5$) vs. BD")
ax_c.plot(ns_m, cva_t, "-.P", color=C_CHARCOAL, lw=1.45, ms=5.0, markeredgecolor="white", markeredgewidth=0.4,
          zorder=4, label="ClaDS vs. ADS (2-way acc.)")

ax_c.axhspan(80, 106, color="#e6f5ef", alpha=0.45, zorder=0)
ax_c.axhline(80, color=C_TEAL, ls=":", lw=1.0, alpha=0.85, zorder=1)
ax_c.text(508, 81.4, r"Well-powered ($\geq 80\%$)", fontsize=6.7, color="#127054", ha="right", va="bottom")

ax_c.set_xlim(30, 520)
ax_c.set_ylim(25, 106)
ax_c.set_xticks([50, 100, 200, 350, 500])
ax_c.set_xlabel(r"Number of tips $n$")
ax_c.set_ylabel("Power (5% FPR) / accuracy (%)")
ax_c.set_title("(a) Full-Tree Bayesian Power Analysis")
ax_c.grid(True, alpha=0.5)
ax_c.legend(loc="lower right", ncol=1, fontsize=6.6, frameon=True, framealpha=0.94, borderpad=0.32, handlelength=1.9)

# -------------------------------------------------------------------------
# (b) Data-vs.-Prior Precision Across Models (Parag Omega vs. n)
# -------------------------------------------------------------------------
ax_d = fig5.add_subplot(gs5[0, 1])
ns_m_om = [r["n_tips"] for r in res["study3_macro"]["fisher_omega"]]
om_clads = [r["clads_omega_timed"] for r in res["study3_macro"]["fisher_omega"]]
om_ads   = [r["ads_omega_timed"] for r in res["study3_macro"]["fisher_omega"]]

ns_v_om = [r["n_tips"] for r in res["study4_viral"]["fisher_omega"]]
om_bdei = [r["bdei_omega_3d"] for r in res["study4_viral"]["fisher_omega"]]
om_bdss = [r["bdss_omega_4d"] for r in res["study4_viral"]["fisher_omega"]]

om_bd2d_ne = res["study1_congruence_bd"]["omega_2d_neural"]
om_bd2d_ex = res["study1_congruence_bd"]["omega_2d_exact"]
om_bd3d_ne = res["study1_congruence_bd"]["omega_3d_neural"]
om_bd3d_ex = res["study1_congruence_bd"]["omega_3d_exact"]

thresh = 1.0 / np.sqrt(2.0)
ax_d.axhspan(thresh, 1.06, color="#e6f5ef", alpha=0.55, zorder=0)
ax_d.axhspan(0.22, thresh, color="#fff6e6", alpha=0.55, zorder=0)
ax_d.axhspan(-0.04, 0.22, color="#fdeaea", alpha=0.55, zorder=0)
ax_d.axhline(thresh, color=C_TEAL, ls="--", lw=1.0, zorder=1)
ax_d.text(44, thresh + 0.016, r"Data $>$ Prior ($\Omega{=}1/\sqrt{2}$)",
          fontsize=6.6, color="#127054", ha="left", va="bottom")

ax_d.plot(ns_v_om, om_bdei, "-o", color=C_MAGENTA, lw=1.85, ms=5.2, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"BDEI 3D (known $\rho$)")
ax_d.plot(ns_m_om, om_ads, "-^", color=C_ORANGE, lw=1.75, ms=5.0, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"ADS 2D ($\tau$ prof., $\rho{=}1$)")
ax_d.plot(ns_m_om, om_clads, "-s", color=C_BLUE, lw=1.75, ms=4.8, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"ClaDS 3D ($\tau$ prof., $\rho{=}1$)")
ax_d.plot(ns_v_om, om_bdss, "-D", color=C_PURPLE, lw=1.65, ms=4.6, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"BDSS 4D (known $\rho$)")

ax_d.annotate(
    "ClaDS & ADS: extinction $\\varepsilon$ prior-sensitive\n" + r"(heterogeneity $\Omega \geq 0.92$ by $n{=}50$)",
    xy=(148, 0.458), xytext=(44, 0.60),
    fontsize=6.2, color="#7a4c00", ha="left", va="center",
    arrowprops=dict(arrowstyle="->", color="#9c6200", lw=0.85),
)

ax_d.scatter([300], [om_bd2d_ne], marker="o", s=44, color="#117733", edgecolor="black", lw=0.7, zorder=5)
ax_d.scatter([300], [om_bd2d_ex], marker="*", s=64, color="black", zorder=6)
ax_d.annotate(rf"BD 2D (known $\rho$): {om_bd2d_ne:.2f}" + "\n" + rf"(exact {om_bd2d_ex:.2f} $\star$)",
              xy=(296, om_bd2d_ne), xytext=(44, 0.85),
              fontsize=6.4, color="#115522", fontweight="bold",
              arrowprops=dict(arrowstyle="->", color="#117733", lw=0.85))

ax_d.scatter([300], [om_bd3d_ne], marker="o", s=44, color=C_RED, edgecolor="black", lw=0.7, zorder=5)
ax_d.scatter([300], [om_bd3d_ex], marker="*", s=64, color="black", zorder=6)
ax_d.annotate(rf"BD 3D (unknown $\rho$): {om_bd3d_ne:.2f}" + "\n" + rf"(exact {om_bd3d_ex:.2f} $\star$, congruence)",
              xy=(296, om_bd3d_ne), xytext=(44, 0.025),
              fontsize=6.4, color="#9e1b22", fontweight="bold",
              arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

ax_d.set_xlim(30, 520)
ax_d.set_ylim(-0.04, 1.06)
ax_d.set_xticks([50, 100, 200, 350, 500])
ax_d.set_xlabel(r"Number of tips $n$")
ax_d.set_ylabel(r"Information Ratio $\Omega(\theta)$")
ax_d.set_title("(b) Neural Fisher Identifiability Analysis")
ax_d.grid(True, alpha=0.45, zorder=1)
ax_d.legend(loc="lower right", bbox_to_anchor=(0.99, 0.21), fontsize=6.2,
            frameon=True, framealpha=0.94, borderpad=0.28, handlelength=1.6)

OUT_FIG5.parent.mkdir(parents=True, exist_ok=True)
fig5.savefig(OUT_FIG5, bbox_inches="tight", dpi=300)
plt.close(fig5)
print(f"Saved {OUT_FIG5}")

# =========================================================================
# SUPPLEMENTARY FIGURE: Expressivity Bounds (Props. S2-S4)
# (a) Pointer-key rank phase transition & (b) Waiting-time Gaussian-mixture KL
# =========================================================================
fig_s, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.45), gridspec_kw=dict(wspace=0.26))

# (a) Pointer-key rank floor (Props. S2 & S3)
dkeys = [r["d_key"] for r in a1b["rows"] if r["d_key"] <= 8]
kls = [max(0.0, r["bilinear_opt_kl"]) for r in a1b["rows"] if r["d_key"] <= 8]
ax1.axvspan(0.6, 7.0, color="#fdebe3", alpha=0.55, zorder=0)
ax1.axvspan(7.0, 8.6, color="#e6f5ef", alpha=0.65, zorder=0)
ax1.axvline(7.0, color=C_TEAL, ls="--", lw=1.15, zorder=2)
ax1.plot(dkeys, kls, "-o", color=C_ORANGE, lw=2.0, ms=5.8,
         markeredgecolor="white", markeredgewidth=0.6, zorder=4)
ax1.axhline(a1b["kl_unif"], color=C_GRAY, ls=":", lw=1.0, zorder=2)
ax1.text(0.8, a1b["kl_unif"] + 0.018, r"Neutral baseline $\mathrm{KL}(P^* \| \mathrm{Unif}) = 0.64$",
         fontsize=7.3, color=C_GRAY)
ax1.text(3.4, 0.04, "Rank-obstructed\n(Prop. S3)", fontsize=8.0, color="#a64300",
         ha="center", va="bottom", fontweight="bold")
ax1.text(7.8, 0.04, "Exact\n(Prop. S2)", fontsize=7.8, color="#127054",
         ha="center", va="bottom", fontweight="bold")
ax1.annotate(r"$d_{\mathrm{key}} = K_{\mathrm{par}}{-}1$",
             xy=(7.0, 0.0), xytext=(5.6, 0.16),
             fontsize=7.8, color="#127054", ha="center",
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
ax1.set_xlim(0.6, 8.6)
ax1.set_ylim(-0.03, 0.74)
ax1.set_xticks(range(1, 9))
ax1.set_xlabel(r"Pointer key dimension $d_{\mathrm{key}}$")
ax1.set_ylabel("Irreducible KL gap (nats)")
ax1.set_title("(a) Pointer-Key Rank Phase Transition ($K_{\\mathrm{par}}=8$)")
ax1.grid(True, alpha=0.5, zorder=1)

# (b) Waiting-time Gaussian-mixture KL vs K_m (Prop. S4)
kms = [1, 2, 4, 8, 16, 40]
y_yule = [a2["Weibull(phi=1.00) [Yule]"][str(k)] for k in kms]
y_bim = [a2["Bimodal(5x/0.2x Exp)"][str(k)] for k in kms]
ax2.semilogy(kms, y_yule, "-o", color=C_BLUE, lw=2.0, ms=5.6, markeredgecolor="white",
             markeredgewidth=0.5, label=r"Weibull ($\forall\phi_s$, incl. Yule & ADS)")
ax2.semilogy(kms, y_bim, "-s", color=C_PURPLE, lw=2.0, ms=5.2, markeredgecolor="white",
             markeredgewidth=0.5, label="Bimodal exponential mixture")
ax2.axvline(8, color=C_GRAY, ls="--", lw=1.0, alpha=0.85)
ax2.axvline(40, color=C_TEAL, ls=":", lw=1.0, alpha=0.85)
ax2.text(8.5, 4.5e-2, r"Default $K_m{=}8$" + "\n" + r"($\leq 1.3{\times}10^{-4}$ nats)",
         fontsize=7.3, color=C_GRAY, va="top")
ax2.text(35.0, 4.5e-3, "5-member\nensemble\n($K_m{=}40$)",
         fontsize=7.0, color="#127054", ha="right", va="top")
ax2.set_xscale("log", base=2)
ax2.set_xticks([1, 2, 4, 8, 16, 40])
ax2.set_xticklabels(["1", "2", "4", "8", "16", "40"])
ax2.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
ax2.set_ylim(2.5e-6, 0.25)
ax2.set_xlabel(r"Gaussian mixture components $K_m$")
ax2.set_ylabel("Waiting-time KL per interval (nats)")
ax2.set_title("(b) Waiting-Time Mixture Accuracy (Prop. S4)")
ax2.grid(True, which="major", alpha=0.5)
ax2.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.94, borderpad=0.32)

fig_s.savefig(OUT_SUPP, bbox_inches="tight", dpi=300)
plt.close(fig_s)
print(f"Saved {OUT_SUPP}")

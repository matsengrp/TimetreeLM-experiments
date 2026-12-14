#!/usr/bin/env python3
"""Generate publication-ready zero-gap 2x2 main-text Figure 4 (Option B):
  figures/universality_identifiability_power.pdf
and compact Supplementary Figure S8 (Study 2 exact Neyman-Pearson efficiency):
  figures/np_efficiency_supp.pdf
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
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = EXP_REPO_ROOT / "results" / "universality_identifiability_power"

_parser = argparse.ArgumentParser(description="Generate Figure 4 and Supplementary Figure S8.")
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
OUT_MAIN = _args.out_dir / "universality_identifiability_power.pdf"
OUT_SUPP = _args.out_dir / "np_efficiency_supp.pdf"

a1b = json.loads((SCRATCH / "exp_a1b_results.json").read_text())
a2 = json.loads((SCRATCH / "exp_a2_results.json").read_text())
c2 = json.loads((SCRATCH / "congruence_2d_profile.json").read_text())
res = json.loads((SCRATCH / "power_ident_results.json").read_text())

C_TEAL = "#1b9e77"
C_BLUE = "#4c72b0"
C_ORANGE = "#d95f02"
C_PURPLE = "#7570b3"
C_RED = "#c44e52"
C_GRAY = "#555555"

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
# MAIN FIGURE (Option B: zero-gap 2x2 hero layout)
# Left col (wider ~1.36x) holds (a) Expressivity w/ inset & (c) Power vs n
# Right col (~1.0x) holds (b) 90-deg prior-box Contour + cbar & (d) Parag Omega
# =========================================================================
fig = plt.figure(figsize=(9.0, 6.65))
gs = gridspec.GridSpec(
    2, 2,
    width_ratios=[1.34, 1.0],
    height_ratios=[1.0, 1.0],
    wspace=0.22,
    hspace=0.33,
    left=0.075,
    right=0.95,
    top=0.945,
    bottom=0.078,
)

# -------------------------------------------------------------------------
# (a) Expressivity Bounds: Rank Floor & Timing MoG
# -------------------------------------------------------------------------
ax_a = fig.add_subplot(gs[0, 0])
dkeys = [r["d_key"] for r in a1b["rows"] if r["d_key"] <= 8]
kls = [max(0.0, r["bilinear_opt_kl"]) for r in a1b["rows"] if r["d_key"] <= 8]

ax_a.axvspan(0.6, 7.0, color="#fdebe3", alpha=0.55, zorder=0)
ax_a.axvspan(7.0, 8.6, color="#e6f5ef", alpha=0.65, zorder=0)
ax_a.axvline(7.0, color=C_TEAL, ls="--", lw=1.1, zorder=2)

ax_a.plot(dkeys, kls, "-o", color=C_ORANGE, lw=2.0, ms=5.6,
          markeredgecolor="white", markeredgewidth=0.6, zorder=4)
ax_a.axhline(a1b["kl_unif"], color=C_GRAY, ls=":", lw=1.0, zorder=2)
ax_a.text(0.75, a1b["kl_unif"] + 0.018, r"Neutral baseline $\mathrm{KL}(P^* \| \mathrm{Unif}) = 0.64$",
          fontsize=7.0, color=C_GRAY)

ax_a.text(3.2, 0.035, "Rank-obstructed\n(Prop. S3)", fontsize=7.5, color="#a64300",
          ha="center", va="bottom", fontweight="bold")
ax_a.text(7.78, 0.035, "Exact\n(Prop. S2)", fontsize=7.4, color="#127054",
          ha="center", va="bottom", fontweight="bold")
ax_a.annotate(r"$d_{\mathrm{key}} = K_{\mathrm{par}}{-}1$",
              xy=(7.0, 0.0), xytext=(5.85, 0.135),
              fontsize=7.3, color="#127054", ha="center",
              arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

ax_a.set_xlim(0.6, 8.6)
ax_a.set_ylim(-0.03, 0.74)
ax_a.set_xticks(range(1, 9))
ax_a.set_xlabel(r"Pointer key dimension $d_{\mathrm{key}}$")
ax_a.set_ylabel("Irreducible KL gap (nats)")
ax_a.set_title("(a) Expressivity Bounds: Rank Floor & Timing Mixture")
ax_a.grid(True, alpha=0.5, zorder=1)

# Inset: Waiting-time Gaussian-mixture KL vs K_m (Prop. S4)
ax_ins = inset_axes(ax_a, width="49%", height="44%", loc="upper right",
                    bbox_to_anchor=(-0.02, -0.17, 1.0, 1.0), bbox_transform=ax_a.transAxes)
kms = [1, 2, 4, 8, 16, 40]
y_yule = [a2["Weibull(phi=1.00) [Yule]"][str(k)] for k in kms]
y_bim = [a2["Bimodal(5x/0.2x Exp)"][str(k)] for k in kms]
ax_ins.semilogy(kms, y_yule, "-o", color=C_BLUE, lw=1.35, ms=3.5, label=r"Weibull ($\forall\phi_s$)")
ax_ins.semilogy(kms, y_bim, "-s", color=C_PURPLE, lw=1.35, ms=3.2, label="Bimodal Exp")
ax_ins.axvline(8, color=C_GRAY, ls="--", lw=0.85, alpha=0.8)
ax_ins.text(9.0, 4.0e-2, r"$K_m{=}8$" + "\n" + r"($7{\times}10^{-5}$)", fontsize=6.3, color=C_GRAY, va="top")
ax_ins.set_xscale("log", base=2)
ax_ins.set_xticks([1, 2, 4, 8, 16, 40])
ax_ins.set_xticklabels(["1", "2", "4", "8", "16", "40"], fontsize=6.4)
ax_ins.set_yticks([1e-5, 1e-3, 1e-1])
ax_ins.tick_params(axis="y", labelsize=6.4)
ax_ins.set_ylim(2.5e-6, 0.25)
ax_ins.set_xlabel(r"Mixture size $K_m$", fontsize=6.6, labelpad=1.5)
ax_ins.set_ylabel("Timing KL", fontsize=6.6, labelpad=1.5)
ax_ins.set_title("Waiting-time KL (Prop. S4)", fontsize=6.9, pad=2.5)
ax_ins.set_facecolor("white")
ax_ins.grid(True, which="major", alpha=0.45)
ax_ins.legend(loc="lower left", fontsize=6.1, frameon=True, framealpha=0.92, borderpad=0.25, handlelength=1.4)

# -------------------------------------------------------------------------
# (b) Local Identifiability Axis: Louca-Pennell Congruence (90-deg prior-box)
# -------------------------------------------------------------------------
ax_b = fig.add_subplot(gs[0, 1])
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
          label=r"Exact Louca–Pennell curve $\mathcal{C}$")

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

ax_b.annotate("Non-identifiable axis\n" + r"(within $0.9^\circ$ of exact $\mathcal{C}$)",
              xy=(0.405, 3.14), xytext=(0.355, 3.90),
              fontsize=6.6, color="#9e1b22", fontweight="bold", ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, alpha=0.94, lw=0.8),
              arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95), zorder=7)
ax_b.annotate("Identifiable axis\n" + r"($990\times$ steeper)",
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
ax_b.set_title("(b) Local Identifiability Axis: Louca–Pennell")
ax_b.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93, borderpad=0.28)

# -------------------------------------------------------------------------
# (c) Finite-Tree Model-Selection Power Across n (Studies 3 & 4)
# -------------------------------------------------------------------------
ax_c = fig.add_subplot(gs[1, 0])
ns_m = [50, 100, 200, 500]
clads_030_t = [r["pow_cal05_timed"]*100 for r in res["study3_macro"]["clads_power"] if abs(r["sigma"]-0.30)<1e-6]
clads_030_s = [r["pow_cal05_shape"]*100 for r in res["study3_macro"]["clads_power"] if abs(r["sigma"]-0.30)<1e-6]
clads_045_t = [r["pow_cal05_timed"]*100 for r in res["study3_macro"]["clads_power"] if abs(r["sigma"]-0.45)<1e-6]
ads_065_t   = [r["pow_cal05_timed"]*100 for r in res["study3_macro"]["ads_power"] if abs(r["phi_s"]-0.65)<1e-6]
cva_t       = [r["acc_timed"]*100 for r in res["study3_macro"]["clads_vs_ads"]]
ns_v = [200, 350, 500]
bdss_35_t   = [r["pow_cal05_timed"]*100 for r in res["study4_viral"]["bdss_power"] if abs(r["x_ss"]-3.5)<1e-6]

ax_c.plot(ns_m, clads_045_t, "-o", color=C_TEAL, lw=1.9, ms=5.4, markeredgecolor="white", markeredgewidth=0.5,
          zorder=5, label=r"ClaDS ($\sigma{=}0.45$) vs. CRBD")
ax_c.plot(ns_m, clads_030_t, "-s", color=C_BLUE, lw=1.8, ms=5.0, markeredgecolor="white", markeredgewidth=0.5,
          label=r"ClaDS ($\sigma{=}0.30$) vs. CRBD")
ax_c.plot(ns_m, clads_030_s, "--s", color=C_BLUE, lw=1.25, ms=4.2, alpha=0.78,
          label=r"ClaDS ($\sigma{=}0.30$, shape only)")
ax_c.plot(ns_m, ads_065_t, "-^", color=C_ORANGE, lw=1.75, ms=5.4, markeredgecolor="white", markeredgewidth=0.5,
          label=r"ADS ($\phi_s{=}0.65$) vs. CRBD")
ax_c.plot(ns_m, cva_t, "-D", color=C_PURPLE, lw=1.65, ms=4.8, markeredgecolor="white", markeredgewidth=0.5,
          label="ClaDS vs. ADS (2-way acc.)")
ax_c.plot(ns_v, bdss_35_t, ":v", color=C_RED, lw=1.75, ms=5.2, markeredgecolor="white", markeredgewidth=0.5,
          label=r"BDSS ($X_{\mathrm{SS}}{=}3.5$) vs. BD")

ax_c.axhline(80, color=C_GRAY, ls=":", lw=0.9, alpha=0.7)
ax_c.text(508, 77.0, "80% power", fontsize=6.8, color=C_GRAY, ha="right", va="top")

ax_c.set_xlim(30, 520)
ax_c.set_ylim(25, 106)
ax_c.set_xticks([50, 100, 200, 350, 500])
ax_c.set_xlabel(r"Number of tips $n$")
ax_c.set_ylabel("Calibrated 5% power / acc. (%)")
ax_c.set_title("(c) Finite-Tree Model-Selection Power Across $n$")
ax_c.grid(True, alpha=0.5)
ax_c.legend(loc="lower right", ncol=1, fontsize=6.7, frameon=True, framealpha=0.94, borderpad=0.32, handlelength=1.8)

# -------------------------------------------------------------------------
# (d) Global Identifiability Axis Across Models (Parag Omega vs. n)
# -------------------------------------------------------------------------
ax_d = fig.add_subplot(gs[1, 1])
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

ax_d.plot(ns_v_om, om_bdei, "-o", color=C_TEAL, lw=1.85, ms=5.2, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"BDEI 3D (known $\rho$)")
ax_d.plot(ns_m_om, om_ads, "-^", color=C_ORANGE, lw=1.75, ms=5.0, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"ADS 2D ($\phi_s, \varepsilon$)")
ax_d.plot(ns_m_om, om_clads, "-s", color=C_BLUE, lw=1.75, ms=4.8, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"ClaDS 3D ($\sigma, \alpha, \varepsilon$)")
ax_d.plot(ns_v_om, om_bdss, "-D", color=C_PURPLE, lw=1.65, ms=4.6, markeredgecolor="white", markeredgewidth=0.5,
          zorder=4, label=r"BDSS 4D (known $\rho$)")

ax_d.scatter([300], [om_bd2d_ne], marker="o", s=44, color="#117733", edgecolor="black", lw=0.7, zorder=5)
ax_d.scatter([300], [om_bd2d_ex], marker="*", s=64, color="black", zorder=6)
ax_d.annotate(r"BD 2D (known $\rho$): 0.96" + "\n" + r"(exact 0.97 $\star$)", xy=(296, om_bd2d_ne), xytext=(44, 0.85),
              fontsize=6.4, color="#115522", fontweight="bold",
              arrowprops=dict(arrowstyle="->", color="#117733", lw=0.85))

ax_d.scatter([300], [om_bd3d_ne], marker="o", s=44, color=C_RED, edgecolor="black", lw=0.7, zorder=5)
ax_d.scatter([300], [om_bd3d_ex], marker="*", s=64, color="black", zorder=6)
ax_d.annotate(r"BD 3D (unknown $\rho$): 0.13" + "\n" + r"(exact 0.00 $\star$, congruence)",
              xy=(296, om_bd3d_ne), xytext=(44, 0.025),
              fontsize=6.4, color="#9e1b22", fontweight="bold",
              arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

ax_d.set_xlim(30, 520)
ax_d.set_ylim(-0.04, 1.06)
ax_d.set_xticks([50, 100, 200, 350, 500])
ax_d.set_xlabel(r"Number of tips $n$")
ax_d.set_ylabel(r"Parag Information Ratio $\Omega(\theta)$")
ax_d.set_title("(d) Global Identifiability Axis Across Models")
ax_d.grid(True, alpha=0.45, zorder=1)
ax_d.legend(loc="lower right", bbox_to_anchor=(0.99, 0.22), fontsize=6.3,
            frameon=True, framealpha=0.94, borderpad=0.28, handlelength=1.6)

# Place colorbar tightly beside ax_b (full height!) and align ax_d cleanly with right column
fig.canvas.draw()
pos_b = ax_b.get_position()
cax = fig.add_axes([pos_b.x1 + 0.012, pos_b.y0, 0.016, pos_b.height])
cbar = fig.colorbar(cf, cax=cax)
cbar.set_label(r"Profile $\Delta\log L$ (nats, $\tau$ profiled)", fontsize=7.6)
cbar.ax.tick_params(labelsize=7.0)
cbar.set_ticks([-24, -18, -12, -6, 0])

pos_d = ax_d.get_position()
ax_d.set_position([pos_b.x0, pos_d.y0, max(pos_d.width, (pos_b.x1 + 0.075) - pos_b.x0), pos_d.height])

OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_MAIN, bbox_inches="tight", dpi=300)
plt.close(fig)
print(f"Saved {OUT_MAIN}")

# =========================================================================
# SUPPLEMENTARY FIGURE S8: Exact Neyman-Pearson Efficiency (Study 2, all 4 n)
# =========================================================================
fig_s, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3), gridspec_kw=dict(wspace=0.28))
s2_rows = res["study2_np_efficiency"]["rows"]
colors_n = {100: C_PURPLE, 200: C_BLUE, 350: C_ORANGE, 500: C_TEAL}
labels_n = {100: r"$n{=}100$ (OOD)", 200: r"$n{=}200$", 350: r"$n{=}350$", 500: r"$n{=}500$"}
markers_n = {100: "^", 200: "s", 350: "D", 500: "o"}

for n_val in [100, 200, 350, 500]:
    sub = sorted([r for r in s2_rows if r["n_tips"] == n_val], key=lambda x: x["eta"])
    etas = [r["eta"] * 100 for r in sub]
    p_ex = [r["pow05_exact"] * 100 for r in sub]
    p_ne = [r["pow05_neural"] * 100 for r in sub]
    auc_ex = [r["auc_exact"] for r in sub]
    auc_ne = [r["auc_neural"] for r in sub]
    ax1.plot(etas, p_ex, "-", color=colors_n[n_val], lw=1.6, alpha=0.85, zorder=2)
    ax1.plot(etas, p_ne, ls="none", marker=markers_n[n_val], color=colors_n[n_val],
             ms=5.6, markeredgecolor="white", markeredgewidth=0.6, zorder=4, label=labels_n[n_val])
    ax2.plot(etas, auc_ex, "-", color=colors_n[n_val], lw=1.6, alpha=0.85, zorder=2)
    ax2.plot(etas, auc_ne, ls="none", marker=markers_n[n_val], color=colors_n[n_val],
             ms=5.6, markeredgecolor="white", markeredgewidth=0.6, zorder=4)

style_handles = [
    Line2D([0], [0], color=C_GRAY, lw=1.6, label="Exact Stadler NP LRT"),
    Line2D([0], [0], color=C_GRAY, ls="none", marker="o", ms=5.0, markeredgecolor="white", label="Frozen TimetreeLM"),
]
h_n, l_n = ax1.get_legend_handles_labels()
ax1.legend(handles=h_n + style_handles, loc="lower right", fontsize=6.8, frameon=True, framealpha=0.93)
ax1.set_xlim(3.5, 26.5)
ax1.set_ylim(0, 106)
ax1.set_xticks([5, 10, 15, 25])
ax1.set_xticklabels(["5%", "10%", "15%", "25%"])
ax1.set_xlabel(r"$R_0$ shift $\eta = \Delta R_0 / R_0$")
ax1.set_ylabel("Power at 5% FPR (%)")
ax1.set_title("(a) Power at 5% FPR (Exact vs. Neural)")
ax1.grid(True, alpha=0.5)

ax2.text(0.96, 0.06,
         r"Max $|\Delta\mathrm{AUC}| = 0.004$" + "\n" + r"$r(\mathrm{LR}_{\mathrm{exact}}, \mathrm{LR}_{\mathrm{neural}}) = 0.990$" + "–0.999",
         transform=ax2.transAxes, fontsize=7.2, va="bottom", ha="right",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#aaaaaa", alpha=0.94, lw=0.75))
ax2.set_xlim(3.5, 26.5)
ax2.set_ylim(0.68, 1.02)
ax2.set_xticks([5, 10, 15, 25])
ax2.set_xticklabels(["5%", "10%", "15%", "25%"])
ax2.set_xlabel(r"$R_0$ shift $\eta = \Delta R_0 / R_0$")
ax2.set_ylabel("ROC AUC")
ax2.set_title(r"(b) ROC AUC Across All 16 $(n, \eta)$ Cells")
ax2.grid(True, alpha=0.5)

fig_s.savefig(OUT_SUPP, bbox_inches="tight", dpi=300)
plt.close(fig_s)
print(f"Saved {OUT_SUPP}")

"""Plot interpretable 1D curves of learned relative bias b_rel((i-j)/m, D_{i-1,j}).

Reads extracted curves from results/token_ablation/b_rel_curves.json and renders
a clean 3-panel publication-quality vector PDF in genuine Arial (pdf.fonttype=42):
  (a) BDEI (viral incubation refractory period): D=1 refractory dip & crossover
  (b) ADS (asymmetric age-dependent speciation, phi_s=0.40): age decay, D=2 > D=1
  (c) ClaDS (heritable speciation rates, sigma=0.45): age decay, flipped D=1 > D=2

Each panel displays two curves across normalized rank lag (i - j)/m in (0, 1]:
  - Solid teal:   D_{i-1,j} = 2 (untouched parent, 2 open slots)
  - Dashed orange: D_{i-1,j} = 1 (half-open parent, 1 open slot)
Shaded ribbons show +/- 1 SD across the 5 independently trained sable ensemble seeds
after removing each member's softmax-invariant additive constant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve()
EXP_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path.home() / "re" / "TimetreeLM-experiments"
DEFAULT_IN_JSON = EXP_REPO_ROOT / "results" / "token_ablation" / "b_rel_curves.json"
DEFAULT_OUT_PDF = (
    EXP_REPO_ROOT.parent.parent / "writing" / "farmrats2-tex" / "_ignore" / "b_rel_curves_candidate.pdf"
)

ARIAL_RC = {
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial",
    "mathtext.fallback": "stixsans",
    "font.size": 10.0,
    "axes.titlesize": 10.6,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

COLOR_D2 = "#1b9e77"  # Colorblind-safe teal (untouched parent, D = 2)
COLOR_D1 = "#d95f02"  # Colorblind-safe vermilion/orange (half-open parent, D = 1)


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", axis="y", alpha=0.22, lw=0.6)
    ax.grid(False, which="minor")


def _center_members(
    d1_members: np.ndarray,
    d2_members: np.ndarray,
    lags: np.ndarray,
    *,
    center_max_lag: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mask = lags <= center_max_lag
    gauge = 0.5 * (
        d1_members[:, mask].mean(axis=1, keepdims=True)
        + d2_members[:, mask].mean(axis=1, keepdims=True)
    )
    c1 = d1_members - gauge
    c2 = d2_members - gauge
    return c1.mean(axis=0), c1.std(axis=0, ddof=1), c2.mean(axis=0), c2.std(axis=0, ddof=1)


def make_figure(in_json: Path, out_pdf: Path, *, center_max_lag: float = 1.0) -> None:
    plt.rcParams.update(ARIAL_RC)
    data = json.loads(in_json.read_text())
    lags = np.asarray(data["lags"], dtype=np.float64)

    # Check BD neutral control max magnitude for caption/verification
    bd_reg = data["models"]["BD"]["regimes"]["R2.5_rho0.25"]
    bd_max = max(
        float(np.max(np.abs(bd_reg["centered_D1_mean"]))),
        float(np.max(np.abs(bd_reg["centered_D2_mean"]))),
    )

    panels = [
        {
            "key": ("BDEI", "R2.5_inc4.0_rho0.25"),
            "title": "(a) BDEI: viral refractory period",
            "subtitle": r"$R_0=2.5,\;\gamma/\varepsilon_{\mathrm{inc}}=4.0,\;\rho=0.25$",
            "ylim": (-0.88, 0.98),
            "yticks": [-0.6, -0.3, 0.0, 0.3, 0.6, 0.9],
            "sparse_after": 0.55,
            "annotation": "refractory",
        },
        {
            "key": ("ADS", "phi_0.40_to_0.20"),
            "title": "(b) ADS: age-dependent budding",
            "subtitle": r"$\phi_s=0.40,\;\varepsilon=0.20$",
            "ylim": (-0.30, 0.32),
            "yticks": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3],
            "sparse_after": None,
            "annotation": "ads",
        },
        {
            "key": ("ClaDS", "sig0.45_a0.85_to0.20"),
            "title": "(c) ClaDS: heritable rates",
            "subtitle": r"$\sigma=0.45,\;\alpha=0.85,\;\varepsilon=0.20$",
            "ylim": (-0.30, 0.32),
            "yticks": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3],
            "sparse_after": None,
            "annotation": "clads",
        },
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.35), constrained_layout=False)

    for idx, (ax, spec) in enumerate(zip(axes, panels)):
        mname, rname = spec["key"]
        reg = data["models"][mname]["regimes"][rname]
        d1_m = np.asarray(reg["raw_D1_members"], dtype=np.float64)
        d2_m = np.asarray(reg["raw_D2_members"], dtype=np.float64)
        m1, s1, m2, s2 = _center_members(d1_m, d2_m, lags, center_max_lag=center_max_lag)

        # Optional faint shading for low empirical pair support (>95th percentile lag in BDEI)
        if spec["sparse_after"] is not None:
            ax.axvspan(spec["sparse_after"], 1.0, color="#ececec", alpha=0.55, zorder=0)
            ax.axvline(spec["sparse_after"], color="#bbbbbb", ls=":", lw=0.85, zorder=1)
            ax.text(
                0.775,
                spec["ylim"][0] + 0.06 * (spec["ylim"][1] - spec["ylim"][0]),
                "<5% of pairs",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#666666",
                style="italic",
            )

        # Horizontal zero line (constant-rate BD sits within +/- 0.001 of 0)
        ax.axhline(
            0.0,
            color="#555555",
            ls=":",
            lw=1.1,
            zorder=1,
            label=r"Neutral (BD: $|\tilde{b}_{\mathrm{rel}}|<0.001$)",
        )

        # Ribbons (+/- 1 SD across 5 ensemble seeds)
        ax.fill_between(lags, m2 - s2, m2 + s2, color=COLOR_D2, alpha=0.18, lw=0, zorder=2)
        ax.fill_between(lags, m1 - s1, m1 + s1, color=COLOR_D1, alpha=0.18, lw=0, zorder=2)

        # Mean curves
        ax.plot(
            lags,
            m2,
            color=COLOR_D2,
            lw=2.2,
            ls="-",
            zorder=4,
            label=r"$D_{i-1,j}=2$ (untouched parent)",
        )
        ax.plot(
            lags,
            m1,
            color=COLOR_D1,
            lw=2.2,
            ls="--",
            zorder=4,
            label=r"$D_{i-1,j}=1$ (half-open parent)",
        )

        # Panel-specific crisp biological callouts
        if spec["annotation"] == "refractory":
            idx_near = int(np.argmin(np.abs(lags - 0.03)))
            ax.annotate(
                "Refractory dip\n(exposed child left)",
                xy=(lags[idx_near], m1[idx_near]),
                xytext=(0.15, -0.72),
                fontsize=7.8,
                color="#a84700",
                fontweight="bold",
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color=COLOR_D1, lw=0.95, connectionstyle="arc3,rad=-0.12"),
            )
            # Mark crossover
            cross_idx = int(np.argmin(np.abs(m2 - m1)))
            ax.scatter([lags[cross_idx]], [0.5 * (m1[cross_idx] + m2[cross_idx])], color="#333333", s=18, zorder=5)
            ax.annotate(
                "Incubation\nrecovery",
                xy=(lags[cross_idx], 0.5 * (m1[cross_idx] + m2[cross_idx])),
                xytext=(0.28, 0.54),
                fontsize=7.8,
                color="#333333",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.85),
            )
        elif spec["annotation"] == "ads":
            ax.text(
                0.96,
                0.245,
                r"$D=2 > D=1$ ($+0.17$)",
                fontsize=8.2,
                fontweight="bold",
                color="#127054",
                ha="right",
                va="center",
            )
            ax.text(
                0.96,
                0.195,
                "Newborn daughter still active",
                fontsize=7.7,
                color="#444444",
                ha="right",
                va="center",
            )
        elif spec["annotation"] == "clads":
            ax.text(
                0.96,
                0.245,
                r"$D=1 > D=2$ ($+0.31$)",
                fontsize=8.2,
                fontweight="bold",
                color="#a84700",
                ha="right",
                va="center",
            )
            ax.text(
                0.96,
                0.195,
                "Prior split signals fast clade",
                fontsize=7.7,
                color="#444444",
                ha="right",
                va="center",
            )

        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_ylim(*spec["ylim"])
        ax.set_yticks(spec["yticks"])
        ax.set_xlabel(r"Normalized rank lag $(i - j) / m$")
        if idx == 0:
            ax.set_ylabel(r"Centered relative bias $\tilde{b}_{\mathrm{rel}}$ (log-odds)")
        ax.set_title(f"{spec['title']}\n{spec['subtitle']}", pad=7, linespacing=1.22)
        _clean_axes(ax)

    # Single shared legend centered at top (D=2, D=1, Neutral)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.95,
        bbox_to_anchor=(0.52, 0.995),
        handlelength=2.3,
        columnspacing=1.5,
    )

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.165, top=0.745, wspace=0.23)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_pdf} (BD neutral max |b_rel| = {bd_max:.5f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 1D b_rel((i-j)/m, D) curves.")
    parser.add_argument("--in-json", type=Path, default=DEFAULT_IN_JSON)
    parser.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    parser.add_argument("--center-max-lag", type=float, default=1.0)
    args = parser.parse_args()
    make_figure(args.in_json, args.out_pdf, center_max_lag=args.center_max_lag)


if __name__ == "__main__":
    main()

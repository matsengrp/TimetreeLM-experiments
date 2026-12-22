# Viral Zero-Retraining Inference Inversion (Inferring Unknown Sampling Probability $\rho$)

Reproducible scripts for Option 1 of the Figure 3a replacement study (`farmrats2-tex/notes/brainstorm-fig3a-clock-warp-replacement.md`).

## Overview

Reuses the exact frozen 5-member shared-30k viral `TimetreeLM` ensembles (`BD`, `BDEI`, `BDSS`, `float32`, zero retraining) to invert the standard PhyloDeep inference setup: instead of fixing the sampling probability $\rho$ and inferring $(R_0, 1/\gamma, \dots)$, we place a uniform prior $\rho \sim \mathrm{Uniform}(0.01, 1.0)$ and condition on an external known or clinical infectious-period prior on $\tau = 1/\gamma$, recovering unknown case ascertainment $\rho$ alongside $R_0$, $\gamma/\varepsilon_{\mathrm{inc}}$, $X_{\mathrm{SS}}$, $f_{\mathrm{SS}}$, and 3-way model evidences.

Evaluated across:
1. **PhyloDeep `Fig_3` 300 trees — exact known $1/\gamma$** (exact mirror of PhyloDeep's known-$\rho$ setup), plus exact analytical Stadler BD posterior parity on all 100 BD trees.
2. **PhyloDeep `Fig_3` 300 trees — uncertain clinical prior** $\log(1/\gamma) \sim \mathcal{N}(\log \tau_{\text{true}}, 0.10^2)$ ($\pm 10\%$ uncertainty integrated via 7-point Gauss–Hermite quadrature).
3. **Empirical Zurich HIV-1 cluster ($n = 200$, 5 de-rounded replicates)** with $\rho$ unknown under clinical HIV infectious-period priors centered at $9.4$ yr ($\pm 0\%, 10\%, 20\%$) and $8.0$ yr ($\pm 15\%$).
4. **Live PhyloDeep (`CNN-CBLV` & `FFNN-SS`) misspecified-$\rho$ contrast** on all 300 `Fig_3` trees ($\hat\rho = 0.50$, $0.5\times\rho_{\text{true}}$, $2.0\times\rho_{\text{true}}$).

## Reproduction

```bash
# 1. On GPU host with frozen shared-30k viral checkpoints (sable):
python experiments/viral_inference_inversion/run_inference_inversion.py \
    --regimes known_tau,zurich --chunk-size 1024 \
    --out results/viral_inference_inversion/part_known_and_zurich.json
python experiments/viral_inference_inversion/run_inference_inversion.py \
    --regimes clinical_tau_sd10 --chunk-size 1024 \
    --out results/viral_inference_inversion/part_clinical_sd10.json

# 2. Merge parts into inference_inversion_summary.json, and run local PhyloDeep contrast:
python experiments/viral_inference_inversion/run_phylodeep_wrong_rho.py
```

## Outputs (`results/viral_inference_inversion/`)

- `inference_inversion_summary.json`: merged `known_tau`, `clinical_tau_sd10`, exact Stadler BD parity check, and empirical Zurich HIV-1 unknown-$\rho$ posteriors.
- `phylodeep_wrong_rho.json`: live PhyloDeep `CNN-CBLV` and `FFNN-SS` accuracy and parameter MRE under true and misspecified $\rho$.

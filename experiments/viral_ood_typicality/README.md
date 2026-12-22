# Viral Out-of-Model Typicality (2D Shape-vs.-Timing Martingale Goodness-of-Fit)

Reproducible scripts for Option 2 of the Figure 3a replacement study (`farmrats2-tex/notes/brainstorm-fig3a-clock-warp-replacement.md`).

## Overview

Evaluates exact single-forward-pass orthogonal martingale goodness-of-fit diagnostics from the frozen 5-member shared-30k viral `TimetreeLM` ensembles (`BD`, `BDEI`, `BDSS`, `float32`, zero retraining):

- **Shape martingale vector** $(z_{\text{shape}}, z_{\text{imb}}, z_{\text{diag,trend}}) \to d_{\text{shape}}$: global ranked-shape AEP typicality, exact model-conditioned parent-depth (imbalance) martingale, and early-vs.-late event-type trend.
- **Timing martingale / Rosenblatt PIT vector** $(z_{\text{timing}}, z_{\text{time,trend}}, z_{\text{time,ac1}}) \to d_{\text{timing}}$: 40-component ensemble GMM AEP typicality (9-point Gauss–Hermite quadrature per component), temporal trend of Rosenblatt normal scores $\xi_i = \Phi^{-1}(F_i(u_i))$, and lag-1 autocorrelation of $\xi_i$.

Evaluated across 300 in-distribution PhyloDeep `Fig_3` trees (reusing the cached `float32` B1 posteriors from `track_b_refined_shared30k`), 200 out-of-model viral trees (`50` BD Skyline, `50` uncorrelated lognormal relaxed-clock jitter $\sigma=0.6$, `50` Weibull-dwell semi-Markov BD, `50` heritable viral fitness BD), and empirical Zurich HIV-1 (`raw` with 18 rounded-date ties vs. `derounded` $\pm 0.005$ yr), contrasted against live PhyloDeep (`CNN-CBLV` & `FFNN-SS`) softmax probabilities.

## Reproduction

```bash
# 1. On GPU host with frozen shared-30k viral checkpoints (sable):
python experiments/viral_ood_typicality/run_ood_typicality.py \
    --n-id-per-model 100 --n-ood 50 \
    --out results/viral_ood_typicality/ood_typicality_summary.json \
    --ood-trees-out results/viral_ood_typicality/ood_eval_trees.json

# 2. On host with isolated PhyloDeep venv:
python experiments/viral_ood_typicality/run_phylodeep_ood.py
```

## Outputs (`results/viral_ood_typicality/`)

- `ood_typicality_summary.json`: per-tree and group-level 2D martingale typicality diagnostics, in-distribution calibration checks, and OOD detection AUROCs.
- `phylodeep_ood_preds.json`: live PhyloDeep `CNN-CBLV` and `FFNN-SS` 3-way softmax probabilities, overconfidence rates, and uncertainty AUROCs on the identical trees.
- `ood_eval_trees.json` *(heavy, excluded or lightweight)*: exported Newick trees and sampling probabilities shared between both evaluators.

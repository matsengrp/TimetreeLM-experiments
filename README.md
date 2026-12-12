# timetreelm-experiments

Reproducible paper experiments and lightweight JSON/grid summaries for *A probabilistic language model for phylogenetic timetrees* (`TimetreeLM`, implemented in `matsengrp/farmrats2`).

Heavy artifacts (`*.pt` checkpoints, `*.pkl` simulated tree caches, raw `*.csv` tree tables) are excluded via `.gitignore`; all `TimetreeLM` tables and figures in the manuscript (`matsengrp/farmrats2-tex`) are derived from the committed files under `results/` (external cell-level `farmrats` PR #53 reference baselines in Table S3 and published PhyloDeep/BEAST2/ClaDS2 baselines are cited from their respective repositories).

## Layout

- `results/scaling/`: Single-GPU timing and memory benchmarks (`scaling_benchmark_2000.json` on 8 GB RTX 5050; `scaling_sable_d64.json`, `scaling_sable_d128.json` on 96 GB Blackwell RTX PRO 6000) feeding Figure 3 and Supplementary Table S2.
- `results/nll_parity/`: Synthetic and B-cell receptor held-out NLL parity summaries (`nll_parity_beta.json`, `nll_parity_grapes.json`, `nll_parity_bcell.json`) feeding Supplementary Table S3.
- `results/bcr_heatmaps/`: 3-panel BCR BioProject diagnostic grids and metadata (`bcr_3panel_meta.json`, `bcr_3panel_grids.npz`) produced by `experiments/bcr_heatmaps/run_3panel.py`, feeding Figure 4 and Section 3.3.
- `results/viral_phylodynamics/`: PhyloDeep `Fig_3` viral phylodynamics Track A (ranked shape) and Track B (unlabeled timetree) summaries (`baseline_6k/` and `sable_30k_ens5/`), feeding Table 1 and Figure 5.
- `results/macroevolution/`: Macroevolutionary Trophy A (`trophy_a_summary.json`) and 5-model likelihood-free ADS (`ads_5model_summary.json`) summaries (`baseline_6k/` and `sable_30k_ens5/`), feeding Table 2 and Figure 6.

## Reproduction

All benchmark runners are invoked from `matsengrp/farmrats2` (`python -m benchmarks.<name>`):
- Scaling: `benchmarks.scaling_benchmark`
- NLL parity: `benchmarks.nll_parity`
- BCR 3-panel heatmaps: `experiments/bcr_heatmaps/run_3panel.py`
- Viral phylodynamics: `benchmarks.phylodeep_track_a` and `benchmarks.phylodeep_track_b`
- Macroevolution: `benchmarks.macroevolution_trophy_a` and `benchmarks.macroevolution_ads_experiment`

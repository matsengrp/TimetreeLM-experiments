# Universality, Identifiability, and Finite-Tree Power Study

- **`farmrats2` commit:** `5fbff5f` (read-only checkpoints from `results/phylodeep_track_b_sable` and `results/macroevolution_trophy_a_sable`, evaluated in `float32`).
- **Paper mapping:** Main text Section *Universal approximation scope, statistical identifiability, and finite-tree power*, Figure 4 (`figures/universality_identifiability_power.pdf`), Supplementary Section S5 (Propositions S2–S5), and Supplementary Figure S8 (`figures/np_efficiency_supp.pdf`).

## Scripts and Results

| Script | Output JSON(s) (`results/universality_identifiability_power/`) | Purpose |
|---|---|---|
| `exp_a1_rank_bottleneck.py` | `exp_a1_results.json`, `exp_a1b_results.json`, `exp_a1b_timetreelm.json` | Empirical verification of the fixed-$d_{\mathrm{key}}$ rank obstruction (Prop. S2) |
| `exp_a2_timing_gmm_kl.py` | `exp_a2_results.json` | Exact 1D Gaussian-mixture KL divergence benchmark for waiting-time heads across Weibull($\phi_s$) and bimodal exponential mixtures on the log-coalescent scale (Prop. S4) |
| `run_sable_power_ident.py` | `power_ident_results.json` | Neyman–Pearson likelihood-ratio power & ROC AUC across 16 $(n, \eta)$ cells (Study 2), multi-tree pooling power, Parag Information Ratio $\Omega(\theta)$ across viral and macro models (Study 4), and unknown-$\rho$ BD Fisher singularity (Study 3) |
| `run_congruence_2d.py` | `congruence_2d_profile.json` | High-resolution $33 \times 33$ 2D log-likelihood profile and prior-box Fisher eigenvectors along the unknown-$\rho$ constant-rate BD congruence ridge $(R_0, \rho)$ |
| `plot_universality_figure_2x2.py` | Produces `universality_identifiability_power.pdf` (main Fig. 4) and `np_efficiency_supp.pdf` (Supp. Fig. S8) | 2×2 Arial figure generator |

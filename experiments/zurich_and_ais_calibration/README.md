# Empirical Zurich HIV-1 MSM Cluster and `fp32` Student-$t_5$ AIS Multi-$K$ Calibration

- **`farmrats2` commit:** `5fbff5f` (read-only frozen viral checkpoints in `results/phylodeep_track_b_sable`, evaluated in `float32`).
- **Status:** Exploratory / diagnostic benchmark archived for reproducibility. The unified production viral integrator (group-adaptive $\log\tau$ + `float32` box refinement matching PR `#1`, covering Table 1, `B2` pooling, and Zurich HIV-1 under a single committed integrator) is tracked in `matsengrp/TimetreeLM#2`.

## Scripts and Results

| Script | Output JSON (`results/zurich_and_ais_calibration/`) | Purpose |
|---|---|---|
| `run_zurich_and_calibration_ais.py` | `zurich_and_bd_bdei_summary.json` | Empirical Zurich HIV-1 MSM cluster ($n = 200$, `Zurich.trees` from Voznica et al. 2022; de-rounded $\pm 0.005$ yr vs. raw 18 rounded-date ties, $\rho \in \{0.20, 0.25, 0.30\}$, $\tau \in [1, 10]$ & $[1, 20]$ yr) + `BD` $K \in \{1, 5, 20\}$ (with vectorized exact Stadler parity) and `BDEI` $K \in \{1, 5\}$ |
| `run_remaining_bdei_bdss_ais.py` | `remaining_bdei_bdss_ais_fp32.json` | `BDEI` $K = 20$ and `BDSS` $K \in \{1, 5, 20\}$ untempered and optional LOGO-tempered `fp32` Student-$t_5$ AIS coverage and MRE |

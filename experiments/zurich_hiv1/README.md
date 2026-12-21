# Empirical Zurich HIV-1 Subtype B MSM Transmission Cluster

Evaluates the frozen 5-member viral `TimetreeLM` ensembles (`BD`, `BDEI`, `BDSS`) on the empirical 200-tip Zurich HIV-1 subtype B MSM transmission cluster (`Zurich.trees`, Voznica et al. 2022) using the exact same unified `fp32` pooled adaptive-$\log\tau$ + scrambled-Sobol QMC defensive Student-$t_5$ / box-refinement integrator as Track B (`TimetreeLM/benchmarks/viral_adaptive_inference.py`).

## Protocol

1. **Primary analysis (`jittered_tau20_rho025`):** Tip dates in `Zurich.trees` are rounded to $0.01\text{ yr}$, creating 18 exact $\sim 10^{-9}\text{ yr}$ zero-waiting-time ties. We apply uniform $\pm 0.005\text{ yr}$ leaf-branch de-rounding across 5 independent replicates, with published sampling fraction $\rho = 0.25$ and prior $\tau = 1/\gamma \in [1, 20]\text{ yr}$.
2. **Training-box cap check (`jittered_tau10_rho025`):** Same 5 de-rounded replicates restricted to the training box $\tau \in [1, 10]\text{ yr}$.
3. **Sampling-fraction sensitivity (`jittered_tau20_rho020`, `jittered_tau20_rho030`):** De-rounded tree evaluated at $\rho \in \{0.20, 0.30\}$ with $\tau \in [1, 20]\text{ yr}$.
4. **Raw unjittered diagnostic (`raw_tau20_rho025`):** Evaluates the unmodified `Zurich.trees` with the 18 rounded-date ties intact, demonstrating that zero-waiting-time artifacts flip the timed `BDSS` vs `BDEI` Bayes factor while the clock-free shape Bayes factor remains invariant.

## Reproduction

```bash
FARMRATS2_ROOT=~/re/TimetreeLM python experiments/zurich_hiv1/run_zurich_hiv1.py \
  --track-a-dir ~/re/TimetreeLM/results/phylodeep_track_a_sable \
  --track-b-dir ~/re/TimetreeLM/results/phylodeep_track_b_sable_shared30k \
  --out results/zurich_hiv1/zurich_hiv1_summary.json
```

## Summary Results (`results/zurich_hiv1/zurich_hiv1_summary.json`)

| Config | Timed $\log\mathrm{BF}(\mathrm{BDSS}/\mathrm{BD})$ | Timed $\log\mathrm{BF}(\mathrm{BDSS}/\mathrm{BDEI})$ | Shape $\log\mathrm{BF}(\mathrm{BDSS}/\mathrm{BD})$ | Shape $\log\mathrm{BF}(\mathrm{BDSS}/\mathrm{BDEI})$ | BDSS $R_0$ median [95% CI] | BDSS $1/\gamma$ (yr) median [95% CI] |
|---|---:|---:|---:|---:|---|---|
| `jittered_tau20_rho025` (5 reps) | `+19.42` | `+19.36` | `+3.61` | `+21.08` | `1.56 [1.30, 1.89]` | `9.62 [7.74, 12.27]` |
| `jittered_tau10_rho025` (5 reps) | `+19.43` | `+18.89` | `+3.61` | `+21.08` | `1.50 [1.28, 1.72]` | `9.09 [7.58, 9.93]` |
| `jittered_tau20_rho020` | `+18.89` | `+16.63` | `+2.81` | `+19.08` | `1.51 [1.28, 1.81]` | `8.49 [6.88, 10.77]` |
| `jittered_tau20_rho030` | `+19.78` | `+21.56` | `+4.33` | `+22.76` | `1.62 [1.33, 1.98]` | `10.72 [8.58, 13.75]` |
| `raw_tau20_rho025` (18 ties) | `+33.69` | `-24.49` | `+3.55` | `+21.04` | `1.53 [1.29, 1.80]` | `8.10 [6.58, 10.20]` |

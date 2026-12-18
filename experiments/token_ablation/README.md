# Token-Feature, Neutral-Anchor, and Relative-Bias Ablation Study

- **`TimetreeLM` commit:** `5fbff5f` (initial 5 variants on `orca03` L40S) and `8753369` (`no_b_rel` ablation, `ADS_iso` / `BDEI_het` benchmarks, and `full_7` parity check on `sable` RTX PRO 6000 card 3; read-only, zero edits to `TimetreeLM`).
- **Evaluation:** paper hyperparameters, evaluated strictly in `float32`.
- **Script:** `experiments/token_ablation/run_token_ablation.py`
- **Results:**
  - `results/token_ablation/token_ablation_results.json` (all 6 variants on Jaffe BCR / ClaDS / BDSS + `full_7` vs `no_b_rel` on ADS / BDEI)
  - `results/token_ablation/b_rel_sable_full7_parity.json` (`sable` RTX PRO 6000 `full_7` parity check on Jaffe BCR / ClaDS / BDSS)

## Variants Tested

1. `minimal_4`: $(e_i,\, a_i/m,\, i/m,\, \log n)$ — raw event observation, sole positional encoding, and tree-size scale.
2. `plus_open_frac`: `minimal_4` $+ N_i/n$.
3. `plus_depth`: `minimal_4` $+ \mathrm{depth}(i)/\log_2 n$.
4. `full_7`: full Eq.~(7) token features (adds $(i - a_i)/m$ and both shortcuts).
5. `no_neutral_anchor`: `full_7` with $\log D_{i-1,j}$ pointer offset, ballot diagonal log-odds, and zero-initialization removed.
6. `no_b_rel`: `full_7` with the relative-position bias $b_{\mathrm{rel}}((i-j)/m, D_{i-1,j})$ removed (keeping the neutral $\log D_{i-1,j}$ / ballot anchor and exact zero-initialization; removes 129 params unconditionally, 4,225 params conditionally).

## Tasks

- **Jaffe BCR** (`Wyatt_Jaffe`, empirical heterochronous, $n \in [3, 50]$, $27{,}710$ trees, 80/20 split, $d_{\mathrm{model}}=64, L=3$, $60$ epochs).
- **ClaDS ranked shape** (`macro_data_6000_500_100_s2028.pkl`, isochronous, $n \in [50, 700]$, $6{,}000 / 500 / 100$ split, $d_{\mathrm{model}}=128, L=4$, $14$ epochs + 192-point `fp32` Sobol shape recovery).
- **BDSS ranked shape** (`train_data_6000_500_s2026.pkl`, heterochronous, $n \in [200, 500]$, $6{,}000 / 500$ split, $d_{\mathrm{model}}=128, L=4$, $12$ epochs).
- **ADS ranked shape** (`ads_data_30000_1000_200_s2029.pkl`, first $6{,}000 / 500$ + all $200$ test, isochronous, $n \in [50, 700]$, $d_{\mathrm{model}}=128, L=4$, $14$ epochs + 128-point `fp32` Sobol shape recovery; `full_7` vs `no_b_rel`).
- **BDEI ranked shape** (`train_data_6000_500_s2026.pkl`, heterochronous, $n \in [200, 500]$, $6{,}000 / 500$ split, $d_{\mathrm{model}}=128, L=4$, $12$ epochs; `full_7` vs `no_b_rel`).

## Reproduction Command

```bash
TIMETREELM_ROOT=${TIMETREELM_ROOT:-$HOME/re/TimetreeLM}
"$TIMETREELM_ROOT/.venv/bin/python" experiments/token_ablation/run_token_ablation.py
```

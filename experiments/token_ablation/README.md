# Token-Feature and Neutral-Anchor Ablation Study

- **`farmrats2` commit:** `5fbff5f` (read-only; no modifications to `farmrats2`).
- **Hardware:** NVIDIA L40S (`orca03` card 0); training with paper hyperparameters, evaluation strictly in `float32`.
- **Script:** `experiments/token_ablation/run_token_ablation.py`
- **Results:** `results/token_ablation/token_ablation_results.json`

## Variants Tested

1. `minimal_4`: $(e_i,\, a_i/m,\, i/m,\, \log n)$ — raw event observation, sole positional encoding, and tree-size scale.
2. `plus_open_frac`: `minimal_4` $+ N_i/n$.
3. `plus_depth`: `minimal_4` $+ \mathrm{depth}(i)/\log_2 n$.
4. `full_7`: full Eq.~(7) token features (adds $(i - a_i)/m$ and both shortcuts).
5. `no_neutral_anchor`: `full_7` with $\log D_{i-1,j}$ pointer offset, ballot diagonal log-odds, and zero-initialization removed.

## Tasks

- **Jaffe BCR** (`Wyatt_Jaffe`, empirical heterochronous, $n \in [3, 50]$, $27{,}710$ trees, 80/20 split, $d_{\mathrm{model}}=64, L=3$, $60$ epochs).
- **ClaDS ranked shape** (`macro_data_6000_500_100_s2028.pkl`, isochronous, $n \in [50, 700]$, $6{,}000 / 500 / 100$ split, $d_{\mathrm{model}}=128, L=4$, $14$ epochs + 192-point `fp32` Sobol shape recovery).
- **BDSS ranked shape** (`train_data_6000_500_s2026.pkl`, heterochronous, $n \in [200, 500]$, $6{,}000 / 500$ split, $d_{\mathrm{model}}=128, L=4$, $12$ epochs).

## Reproduction Command

```bash
FARMRATS2_ROOT=${FARMRATS2_ROOT:-$HOME/re/TimetreeLM}
"$FARMRATS2_ROOT/.venv/bin/python" experiments/token_ablation/run_token_ablation.py
```

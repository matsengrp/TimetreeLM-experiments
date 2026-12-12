import json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from farmrats2.diagnostics import compute_diagnostic_grids
from farmrats2.model import FarmratsPointer, PointerConfig
from farmrats2.training import TrainConfig, train_pointer_model
from farmrats2.tree import newick_to_events

scratch = Path("/home/matsen/.gemini/antigravity-cli/brain/c05da8e1-9ab6-4ce7-befe-91adfd053673/scratch/bcr_bioproject")
out_fig = Path("/home/matsen/writing/farmrats2-tex/figures/neutral_deviation.pdf")

def load_and_train(df, label, seed=0):
    rng = np.random.default_rng(seed)
    seqs = []
    for nwk in df["newick"].tolist():
        seq = newick_to_events(nwk, clip_root_name="naive", rng=rng)
        if 3 <= seq.n_tips <= 50:
            seqs.append(seq)
    perm = rng.permutation(len(seqs))
    n_train = int(0.8 * len(seqs))
    train_s = [seqs[i] for i in perm[:n_train]]
    test_s = [seqs[i] for i in perm[n_train:]]
    model = FarmratsPointer(PointerConfig(isochronous=False, d_model=64, num_heads=4, num_layers=3, dropout=0.05))
    t0 = time.perf_counter()
    res = train_pointer_model(
        model, train_s, val_data=test_s,
        config=TrainConfig(epochs=40, batch_size=128, lr=3e-3, scheduler="cosine", restore_best=True, seed=seed, device="cuda"),
    )
    print(f"[{label}] n_total={len(seqs)} (test={len(test_s)}) | best_val={res.best_val_nll:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)
    grids = compute_diagnostic_grids(model.eval(), test_s, batch_size=128)
    return grids, res.best_val_nll, len(seqs), len(test_s)

df_jaffe = pd.read_csv(scratch / "wyatt-10x-1p5m_fs-all-UnmutInv_paired-merged_trees_2024-11-22.csv")
df_tang = pd.read_csv(scratch / "tang-deepshm-prod-UnmutInv_igh_trees_2024-08-08.csv")
is_b = df_tang["sample_id"].str.startswith("B")
df_tang_clean = df_tang[is_b].reset_index(drop=True)
df_tang_noisy = df_tang[~is_b].reset_index(drop=True)

g_jaffe, nll_j, nt_j, nv_j = load_and_train(df_jaffe, "Jaffe", seed=10)
g_noisy, nll_n, nt_n, nv_n = load_and_train(df_tang_noisy, "Tang PRJNA591804", seed=11)
g_clean, nll_c, nt_c, nv_c = load_and_train(df_tang_clean, "Tang PRJNA381394", seed=12)

np.savez(
    scratch / "bcr_3panel_grids.npz",
    jaffe_nd=g_jaffe.mean_neutral_log_ratio, jaffe_cnt=g_jaffe.active_counts,
    noisy_nd=g_noisy.mean_neutral_log_ratio, noisy_cnt=g_noisy.active_counts,
    clean_nd=g_clean.mean_neutral_log_ratio, clean_cnt=g_clean.active_counts,
)
meta = {
    "jaffe": {"n_total": nt_j, "n_test": nv_j, "val_nll": nll_j},
    "tang_PRJNA591804": {"n_total": nt_n, "n_test": nv_n, "val_nll": nll_n},
    "tang_PRJNA381394": {"n_total": nt_c, "n_test": nv_c, "val_nll": nll_c},
}
(scratch / "bcr_3panel_meta.json").write_text(json.dumps(meta, indent=2))

# Render clean 3-panel truncated (ranks 0..38) neutral-deviation figure
R = 39
min_cnt = 10
mats = []
for g in (g_jaffe, g_noisy, g_clean):
    arr = g.mean_neutral_log_ratio[:R, :R].copy()
    cnt = g.active_counts[:R, :R]
    arr[cnt < min_cnt] = np.nan
    mats.append(arr)

vmax = float(np.nanpercentile(np.abs(np.concatenate([m[np.isfinite(m)] for m in mats])), 99))
vmax = max(vmax, 2.5)
cmap = plt.get_cmap("RdBu_r").copy()
cmap.set_bad("white")

fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), sharey=True)
titles = [
    "Jaffe (control)",
    "Tang PRJNA591804 (AG*/CLL*)",
    "Tang PRJNA381394 (B*, cleaned)",
]
for idx, (ax, mat, ttl) in enumerate(zip(axes, mats, titles, strict=True)):
    im = ax.imshow(mat, origin="upper", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_title(ttl, fontsize=10.5)
    ax.set_xlabel("Parent rank $j$", fontsize=9.5)
    if idx == 0:
        ax.set_ylabel("Event step $i$", fontsize=9.5)
    ax.set_xlim(-0.5, R - 0.5)
    ax.set_ylim(R - 0.5, -0.5)

cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
cbar.set_label(r"Neutral deviation $\log(q_\phi / q^{\mathrm{neut}})$", fontsize=9.5)
fig.suptitle(r"Neutral-deviation heatmaps $\log(q_\phi / q^{\mathrm{neut}})$ across human BCR cohorts (ranks $0$--$38$)", fontsize=11, y=0.99)
fig.savefig(out_fig, bbox_inches="tight")
plt.close(fig)
print("Saved 3-panel Figure 3 to", out_fig, flush=True)

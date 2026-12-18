#!/usr/bin/env python3
"""Token-feature, neutral-anchor, and relative-bias ablation study for TimetreeLM.

Tests 6 variants across the three Table S4 domains (zero edits to TimetreeLM):
  1. minimal_4        : (e_i, a_i/m, i/m, log n)
  2. plus_open_frac   : minimal_4 + N_i/n
  3. plus_depth       : minimal_4 + depth(i)/log2(n)
  4. full_7           : full Eq. (7) [adds (i - a_i)/m]
  5. no_neutral_anchor: full_7 without log D_{i-1,j} / ballot anchor & zero-init
  6. no_b_rel         : full_7 without relative-position bias b_rel((i-j)/m, D_{i-1,j})

Plus direct full_7 vs. no_b_rel comparisons on the two age-/refractory-driven models
where b_rel is most directly aligned with the underlying dynamics:
  D. ADS_iso  (macroevolution isochronous, n in [50, 700], 6000/500/200 + Sobol recovery)
  E. BDEI_het (viral heterochronous, n in [200, 500], 6000/500)

Tasks:
  A. Jaffe_BCR (empirical heterochronous, n in [3, 50], 27,710 trees, 80/20)
  B. ClaDS_iso (macroevolution isochronous, n in [50, 700], 6000/500/100 + Sobol recovery)
  C. BDSS_het  (viral heterochronous, n in [200, 500], 6000/500)
  D. ADS_iso   (macroevolution isochronous, n in [50, 700], 6000/500/200 + Sobol recovery)
  E. BDEI_het  (viral heterochronous, n in [200, 500], 6000/500)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import qmc

EXP_REPO_ROOT = Path(__file__).resolve().parents[2]
FARMRATS2_ROOT = Path(os.environ.get("TIMETREELM_ROOT", os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM"))))
sys.path.insert(0, str(FARMRATS2_ROOT / "src"))

from timetreelm.conditional import (
    ConditionalFarmratsPointer,
    ConditionalPointerConfig,
    ConditionalPointerHead,
)
from timetreelm.events import EventSequence, neutral_joint_log_prob
from timetreelm.model import FarmratsPointer, PointerConfig, PointerHead
from timetreelm.sbi import (
    ConditionalEventDataset,
    evaluate_conditional_nll,
    train_conditional_pointer,
)
from timetreelm.tokenizer import EventDataset, collate_events
from timetreelm.training import TrainConfig, evaluate_nll, train_pointer_model
from timetreelm.tree import newick_to_events

OUT_PATH = EXP_REPO_ROOT / "results" / "token_ablation" / "token_ablation_results.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

VariantSpec = tuple[str, tuple[int, ...], bool, bool]

VARIANTS: list[VariantSpec] = [
    ("minimal_4", (0, 1, 3, 6), True, True),
    ("plus_open_frac", (0, 1, 3, 4, 6), True, True),
    ("plus_depth", (0, 1, 3, 5, 6), True, True),
    ("full_7", (0, 1, 2, 3, 4, 5, 6), True, True),
    ("no_neutral_anchor", (0, 1, 2, 3, 4, 5, 6), False, True),
    ("no_b_rel", (0, 1, 2, 3, 4, 5, 6), True, False),
]

B_REL_PAIR_VARIANTS: list[VariantSpec] = [
    ("full_7", (0, 1, 2, 3, 4, 5, 6), True, True),
    ("no_b_rel", (0, 1, 2, 3, 4, 5, 6), True, False),
]

ALL_TASKS = ("Jaffe_BCR", "ClaDS_iso", "BDSS_het", "ADS_iso", "BDEI_het")


class _CompatUnpickler(pickle.Unpickler):
    """Remap legacy `farmrats2.*` pickle module paths to `timetreelm.*`."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "farmrats2" or module.startswith("farmrats2."):
            module = "timetreelm" + module[len("farmrats2") :]
        return super().find_class(module, name)


def _load_pkl(path: Path) -> Any:
    with open(path, "rb") as f:
        return _CompatUnpickler(f).load()


class MaskedInputProj(nn.Module):
    """Drop-in replacement for model.input_proj that selects a subset of token columns."""

    def __init__(self, keep_idx: tuple[int, ...], d_model: int) -> None:
        super().__init__()
        self.register_buffer("keep_idx", torch.tensor(keep_idx, dtype=torch.long))
        self.proj = nn.Linear(len(keep_idx), d_model)

    @property
    def weight(self) -> torch.Tensor:
        return self.proj.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.index_select(-1, self.keep_idx))


class NoAnchorPointerHead(PointerHead):
    """PointerHead without log D_{i-1,j} anchor or zero-initialization."""

    def __init__(self, d_model: int, d_key: int, d_rel: int = 32) -> None:
        super().__init__(d_model=d_model, d_key=d_key, d_rel=d_rel)
        # Re-initialize with standard Kaiming init (undo zero-init)
        self.q_proj.reset_parameters()
        final_rel = self.rel_mlp[-1]
        assert isinstance(final_rel, nn.Linear)
        final_rel.reset_parameters()

    def forward(
        self,
        hidden: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        n_tips: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype)
        step_frac = steps.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)
        n_open_frac = n_open_before.to(dtype=dtype) / n_tips.to(dtype=dtype).unsqueeze(1)
        log_n = torch.log(n_tips.to(dtype=dtype)).unsqueeze(1).expand(bsz, seq_len)

        q_in = torch.cat(
            [hidden, step_frac.unsqueeze(-1), n_open_frac.unsqueeze(-1), log_n.unsqueeze(-1)],
            dim=-1,
        )
        q = self.q_proj(q_in)
        k = self.k_proj(hidden)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        rel_bias = self._relative_bias_full(open_before.to(dtype=dtype), m_sizes)

        active = open_before > 0
        logits = attn_scores + rel_bias  # NO log_d!
        return logits.masked_fill(~active, float("-inf"))


class NoAnchorConditionalPointerHead(ConditionalPointerHead):
    """ConditionalPointerHead without log D_{i-1,j} anchor or zero-initialization."""

    def __init__(
        self, d_model: int, d_cond: int, d_key: int, d_rel: int = 32
    ) -> None:
        super().__init__(d_model=d_model, d_cond=d_cond, d_key=d_key, d_rel=d_rel)
        self.q_proj.reset_parameters()
        self.rel_out.reset_parameters()

    def forward(
        self,
        hidden: torch.Tensor,
        cond: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        n_tips: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype)
        step_frac = steps.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)
        n_open_frac = n_open_before.to(dtype=dtype) / n_tips.to(dtype=dtype).unsqueeze(1)
        log_n = torch.log(n_tips.to(dtype=dtype)).unsqueeze(1).expand(bsz, seq_len)
        cond_seq = cond.unsqueeze(1).expand(bsz, seq_len, -1)

        q_in = torch.cat(
            [
                hidden,
                cond_seq,
                step_frac.unsqueeze(-1),
                n_open_frac.unsqueeze(-1),
                log_n.unsqueeze(-1),
            ],
            dim=-1,
        )
        q = self.q_proj(q_in)
        k = self.k_proj(hidden)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        rel_bias = self._relative_bias_full(open_before.to(dtype=dtype), m_sizes, cond)

        active = open_before > 0
        logits = attn_scores + rel_bias  # NO log_d!
        return logits.masked_fill(~active, float("-inf"))


class NoRelBiasPointerHead(nn.Module):
    """PointerHead without b_rel((i-j)/m, D_{i-1,j}), preserving neutral log D anchor and zero-init."""

    def __init__(self, base_head: PointerHead) -> None:
        super().__init__()
        self.d_key = base_head.d_key
        self.gamma_ptr = base_head.gamma_ptr
        self.scale = base_head.scale
        self.q_proj = base_head.q_proj
        self.k_proj = base_head.k_proj

    def forward(
        self,
        hidden: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        n_tips: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype)
        step_frac = steps.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)
        n_open_frac = n_open_before.to(dtype=dtype) / n_tips.to(dtype=dtype).unsqueeze(1)
        log_n = torch.log(n_tips.to(dtype=dtype)).unsqueeze(1).expand(bsz, seq_len)

        q_in = torch.cat(
            [hidden, step_frac.unsqueeze(-1), n_open_frac.unsqueeze(-1), log_n.unsqueeze(-1)],
            dim=-1,
        )
        q = self.q_proj(q_in)
        k = self.k_proj(hidden)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        active = open_before > 0
        log_d = torch.log(open_before.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + attn_scores  # NO b_rel!
        return logits.masked_fill(~active, float("-inf"))

    def step_logits(
        self,
        h_prev: torch.Tensor,
        k_prefix: torch.Tensor,
        open_counts: torch.Tensor,
        n_open: torch.Tensor,
        step: int,
        n_tips: int,
        m: int,
    ) -> torch.Tensor:
        bsz = h_prev.shape[0]
        device = h_prev.device
        dtype = h_prev.dtype

        step_frac = torch.full((bsz, 1), step / m, device=device, dtype=dtype)
        n_open_frac = (n_open.to(dtype=dtype) / float(n_tips)).unsqueeze(-1)
        log_n = torch.full((bsz, 1), math.log(n_tips), device=device, dtype=dtype)

        q_i = self.q_proj(torch.cat([h_prev, step_frac, n_open_frac, log_n], dim=-1))
        scores = torch.einsum("bd,bid->bi", q_i, k_prefix) * self.scale

        active = open_counts > 0
        log_d = torch.log(open_counts.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + scores  # NO b_rel!
        return logits.masked_fill(~active, float("-inf"))


class NoRelBiasConditionalPointerHead(nn.Module):
    """ConditionalPointerHead without b_rel((i-j)/m, D_{i-1,j}, c), preserving log D anchor & zero-init."""

    def __init__(self, base_head: ConditionalPointerHead) -> None:
        super().__init__()
        self.d_key = base_head.d_key
        self.scale = base_head.scale
        self.q_proj = base_head.q_proj
        self.k_proj = base_head.k_proj

    def forward(
        self,
        hidden: torch.Tensor,
        cond: torch.Tensor,
        open_before: torch.Tensor,
        n_open_before: torch.Tensor,
        n_tips: torch.Tensor,
        m_sizes: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        device = hidden.device
        dtype = hidden.dtype

        steps = torch.arange(1, seq_len + 1, device=device, dtype=dtype)
        step_frac = steps.unsqueeze(0) / m_sizes.to(dtype=dtype).unsqueeze(1)
        n_open_frac = n_open_before.to(dtype=dtype) / n_tips.to(dtype=dtype).unsqueeze(1)
        log_n = torch.log(n_tips.to(dtype=dtype)).unsqueeze(1).expand(bsz, seq_len)
        cond_seq = cond.unsqueeze(1).expand(bsz, seq_len, -1)

        q_in = torch.cat(
            [
                hidden,
                cond_seq,
                step_frac.unsqueeze(-1),
                n_open_frac.unsqueeze(-1),
                log_n.unsqueeze(-1),
            ],
            dim=-1,
        )
        q = self.q_proj(q_in)
        k = self.k_proj(hidden)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        active = open_before > 0
        log_d = torch.log(open_before.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + attn_scores  # NO b_rel!
        return logits.masked_fill(~active, float("-inf"))

    def step_logits(
        self,
        h_prev: torch.Tensor,
        cond: torch.Tensor,
        k_prefix: torch.Tensor,
        open_counts: torch.Tensor,
        n_open: torch.Tensor,
        step: int,
        n_tips: int,
        m: int,
    ) -> torch.Tensor:
        bsz = h_prev.shape[0]
        device = h_prev.device
        dtype = h_prev.dtype

        step_frac = torch.full((bsz, 1), step / float(m), device=device, dtype=dtype)
        n_open_frac = (n_open.to(dtype=dtype) / float(n_tips)).unsqueeze(-1)
        log_n = torch.full((bsz, 1), math.log(n_tips), device=device, dtype=dtype)

        q_i = self.q_proj(
            torch.cat([h_prev, cond, step_frac, n_open_frac, log_n], dim=-1)
        )
        scores = torch.einsum("bd,bid->bi", q_i, k_prefix) * self.scale

        active = open_counts > 0
        log_d = torch.log(open_counts.to(dtype=dtype).clamp_min(1.0))
        logits = log_d + scores  # NO b_rel!
        return logits.masked_fill(~active, float("-inf"))


def _apply_variant_uncond(
    model: FarmratsPointer,
    keep_idx: tuple[int, ...],
    use_anchor: bool,
    use_rel_bias: bool = True,
) -> None:
    if not use_anchor and not use_rel_bias:
        raise ValueError("Simultaneously disabling use_anchor and use_rel_bias is not supported")
    if len(keep_idx) < 7:
        model.input_proj = MaskedInputProj(keep_idx, model.config.d_model)
    if not use_anchor:
        model.pointer_head = NoAnchorPointerHead(
            d_model=model.config.d_model,
            d_key=model.config.resolved_d_key,
            d_rel=model.config.d_rel,
        )
        if model.diagonal_head is not None:
            final_diag = model.diagonal_head.net[-1]
            assert isinstance(final_diag, nn.Linear)
            final_diag.reset_parameters()
    elif not use_rel_bias:
        assert isinstance(model.pointer_head, PointerHead)
        model.pointer_head = NoRelBiasPointerHead(model.pointer_head)


def _apply_variant_cond(
    model: ConditionalFarmratsPointer,
    keep_idx: tuple[int, ...],
    use_anchor: bool,
    use_rel_bias: bool = True,
) -> None:
    if not use_anchor and not use_rel_bias:
        raise ValueError("Simultaneously disabling use_anchor and use_rel_bias is not supported")
    if len(keep_idx) < 7:
        model.input_proj = MaskedInputProj(keep_idx, model.config.d_model)
    if not use_anchor:
        model.pointer_head = NoAnchorConditionalPointerHead(
            d_model=model.config.d_model,
            d_cond=model.config.d_cond,
            d_key=model.config.resolved_d_key,
            d_rel=model.config.d_rel,
        )
        if model.diagonal_head is not None:
            final_diag = model.diagonal_head.net[-1]
            assert isinstance(final_diag, nn.Linear)
            final_diag.reset_parameters()
    elif not use_rel_bias:
        assert isinstance(model.pointer_head, ConditionalPointerHead)
        model.pointer_head = NoRelBiasConditionalPointerHead(model.pointer_head)


def _save(results: dict[str, Any], out_path: Path = OUT_PATH) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))


@torch.no_grad()
def eval_clads_shape_recovery(
    model: ConditionalFarmratsPointer,
    test_seqs: list[EventSequence],
    test_thetas: np.ndarray,
    device: torch.device,
    n_sobol: int = 192,
) -> dict[str, float]:
    """Evaluate fp32 shape-only Sobol posterior recovery on ClaDS test trees."""
    model.eval()
    model.to(device)
    lo = np.array([0.05, 0.40, 0.0], dtype=np.float64)
    hi = np.array([0.90, 1.15, 0.75], dtype=np.float64)
    sampler = qmc.Sobol(d=3, scramble=True, seed=2028)
    u = sampler.random(n_sobol)
    pts = lo + u * (hi - lo)  # (S, 3)
    pts_t = torch.tensor(pts, dtype=torch.float32, device=device)

    ds = EventDataset(test_seqs)
    preds = np.zeros((len(test_seqs), 3), dtype=np.float64)
    ci_hit = np.zeros((len(test_seqs), 3), dtype=np.float64)
    yule_lls = np.array([neutral_joint_log_prob(s) for s in test_seqs], dtype=np.float64)
    log_bfs = np.zeros(len(test_seqs), dtype=np.float64)

    for idx in range(len(test_seqs)):
        ex = ds[idx]
        # Repeat tree across all S Sobol points in chunks of 64
        ll_parts = []
        for start in range(0, n_sobol, 64):
            end = min(start + 64, n_sobol)
            k = end - start
            batch = collate_events([ex] * k).to(device)
            lp = model(batch, pts_t[start:end])
            ll_parts.append(lp.detach().cpu().numpy().astype(np.float64))
        lls = np.concatenate(ll_parts)
        mx = np.max(lls)
        log_z = float(mx + np.log(np.mean(np.exp(lls - mx))))
        log_bfs[idx] = log_z - yule_lls[idx]
        w = np.exp(lls - mx)
        w /= np.sum(w)
        preds[idx] = w @ pts
        for j in range(3):
            order = np.argsort(pts[:, j])
            cdf = np.cumsum(w[order])
            q05 = float(np.interp(0.05, cdf, pts[order, j]))
            q95 = float(np.interp(0.95, cdf, pts[order, j]))
            ci_hit[idx, j] = 1.0 if (q05 <= test_thetas[idx, j] <= q95) else 0.0

    out: dict[str, float] = {
        "mean_log_bf_vs_yule": float(np.mean(log_bfs)),
    }
    for j, name in enumerate(("sigma", "alpha", "turnover")):
        yt = test_thetas[:, j]
        yp = preds[:, j]
        r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        out[f"r_{name}"] = r
        out[f"rmse_{name}"] = rmse
        out[f"ci90_{name}"] = float(np.mean(ci_hit[:, j]))
    return out


@torch.no_grad()
def eval_ads_shape_recovery(
    model: ConditionalFarmratsPointer,
    test_seqs: list[EventSequence],
    test_thetas: np.ndarray,
    device: torch.device,
    n_sobol: int = 128,
) -> dict[str, float]:
    """Evaluate fp32 shape-only Sobol posterior recovery on ADS test trees."""
    model.eval()
    model.to(device)
    lo = np.array([0.25, 0.0], dtype=np.float64)
    hi = np.array([1.35, 0.75], dtype=np.float64)
    sampler = qmc.Sobol(d=2, scramble=True, seed=2029)
    u = sampler.random(n_sobol)
    pts = lo + u * (hi - lo)  # (S, 2)
    pts_t = torch.tensor(pts, dtype=torch.float32, device=device)

    ds = EventDataset(test_seqs)
    preds = np.zeros((len(test_seqs), 2), dtype=np.float64)
    ci_hit = np.zeros((len(test_seqs), 2), dtype=np.float64)
    yule_lls = np.array([neutral_joint_log_prob(s) for s in test_seqs], dtype=np.float64)
    log_bfs = np.zeros(len(test_seqs), dtype=np.float64)

    for idx in range(len(test_seqs)):
        ex = ds[idx]
        ll_parts = []
        for start in range(0, n_sobol, 64):
            end = min(start + 64, n_sobol)
            k = end - start
            batch = collate_events([ex] * k).to(device)
            lp = model(batch, pts_t[start:end])
            ll_parts.append(lp.detach().cpu().numpy().astype(np.float64))
        lls = np.concatenate(ll_parts)
        mx = np.max(lls)
        log_z = float(mx + np.log(np.mean(np.exp(lls - mx))))
        log_bfs[idx] = log_z - yule_lls[idx]
        w = np.exp(lls - mx)
        w /= np.sum(w)
        preds[idx] = w @ pts
        for j in range(2):
            order = np.argsort(pts[:, j])
            cdf = np.cumsum(w[order])
            q05 = float(np.interp(0.05, cdf, pts[order, j]))
            q95 = float(np.interp(0.95, cdf, pts[order, j]))
            ci_hit[idx, j] = 1.0 if (q05 <= test_thetas[idx, j] <= q95) else 0.0

    out: dict[str, float] = {
        "mean_log_bf_vs_yule": float(np.mean(log_bfs)),
    }
    for j, name in enumerate(("phi_s", "turnover")):
        yt = test_thetas[:, j]
        yp = preds[:, j]
        r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-12 else 0.0
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        out[f"r_{name}"] = r
        out[f"rmse_{name}"] = rmse
        out[f"ci90_{name}"] = float(np.mean(ci_hit[:, j]))
    return out


def run_jaffe_task(
    device: torch.device,
    results: dict[str, Any],
    *,
    variants: list[VariantSpec] = VARIANTS,
    out_path: Path = OUT_PATH,
    force: bool = False,
) -> None:
    print("\n=== TASK A: Empirical Wyatt/Jaffe BCR (heterochronous, n in [3, 50]) ===", flush=True)
    csv_path = Path(
        "/fh/fast/matsen_e/shared/farmrats/data/"
        "wyatt-10x-1p5m_fs-all-UnmutInv_paired-merged_trees_2024-11-22.csv"
    )
    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(12345)
    seqs: list[EventSequence] = []
    for nwk in df["newick"]:
        seq = newick_to_events(nwk, clip_root_name="naive", rng=rng)
        if 3 <= seq.n_tips <= 50:
            seqs.append(seq)
    perm = rng.permutation(len(seqs))
    split = int(0.8 * len(seqs))
    train_seqs = [seqs[int(i)] for i in perm[:split]]
    test_seqs = [seqs[int(i)] for i in perm[split:]]
    mean_events = float(np.mean([s.length for s in test_seqs]))
    neutral_nll = float(np.mean([-neutral_joint_log_prob(s) for s in test_seqs]))
    print(
        f"  Loaded {len(seqs)} trees (train={len(train_seqs)}, test={len(test_seqs)}, "
        f"mean_events={mean_events:.2f}, neutral_ballot_nll={neutral_nll:.4f})",
        flush=True,
    )

    train_ds = EventDataset(train_seqs)
    test_ds = EventDataset(test_seqs)

    existing_variants = dict(results.get("Jaffe_BCR", {}).get("variants", {}))
    task_res: dict[str, Any] = {
        "n_train": len(train_seqs),
        "n_test": len(test_seqs),
        "mean_events_test": mean_events,
        "neutral_ballot_nll": neutral_nll,
        "variants": existing_variants,
    }
    results["Jaffe_BCR"] = task_res

    for name, keep_idx, use_anchor, use_rel_bias in variants:
        if name in task_res["variants"] and not force:
            print(f"  [Jaffe | {name:18s}] already in JSON, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        cfg = PointerConfig(
            isochronous=False,
            d_model=64,
            num_heads=4,
            num_layers=3,
            dropout=0.05,
            diagonal_init="ballot" if use_anchor else "uniform",
        )
        model = FarmratsPointer(cfg)
        _apply_variant_uncond(model, keep_idx, use_anchor, use_rel_bias)
        train_res = train_pointer_model(
            model,
            train_ds,
            config=TrainConfig(
                epochs=60,
                batch_size=128,
                lr=3e-3,
                weight_decay=1e-4,
                scheduler="cosine",
                seed=0,
                device=str(device),
            ),
        )
        test_nll = evaluate_nll(model, test_ds, batch_size=256, device=device)
        elapsed = time.perf_counter() - t0
        entry = {
            "keep_idx": list(keep_idx),
            "use_anchor": use_anchor,
            "use_rel_bias": use_rel_bias,
            "num_params": model.num_parameters(),
            "test_nll": float(test_nll),
            "test_nll_per_event": float(test_nll / mean_events),
            "gain_vs_neutral": float(neutral_nll - test_nll),
            "final_train_nll": float(train_res.train_nll_history[-1]),
            "elapsed_s": float(elapsed),
        }
        task_res["variants"][name] = entry
        print(
            f"  [Jaffe | {name:18s}] test_nll={test_nll:.4f} "
            f"({test_nll/mean_events:.4f}/ev) | gain_vs_neut={neutral_nll-test_nll:+.4f} "
            f"| {elapsed:.1f}s",
            flush=True,
        )
        _save(results, out_path)


def _resolve_pkl(rel_in_farmrats: str, filename: str) -> Path:
    candidates = [
        FARMRATS2_ROOT / "results" / rel_in_farmrats / filename,
        Path.home() / "tmp" / "power-study-2026-12-14" / filename,
    ]
    extra_dir = os.environ.get("ABLATION_DATA_DIR")
    if extra_dir:
        candidates.insert(0, Path(extra_dir) / filename)
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate {filename} in {candidates} "
        "(set TIMETREELM_ROOT / FARMRATS2_ROOT or ABLATION_DATA_DIR)"
    )


def run_clads_task(
    device: torch.device,
    results: dict[str, Any],
    *,
    variants: list[VariantSpec] = VARIANTS,
    out_path: Path = OUT_PATH,
    force: bool = False,
) -> None:
    print("\n=== TASK B: ClaDS Ranked Shape (isochronous, n in [50, 700]) ===", flush=True)
    pkl_path = _resolve_pkl("macroevolution_trophy_a", "macro_data_6000_500_100_s2028.pkl")
    ds = _load_pkl(pkl_path)["ClaDS"]

    train_seqs = [t.seq for t in ds["train_tts"]]
    val_seqs = [t.seq for t in ds["val_tts"]]
    test_seqs = [t.seq for t in ds["test_tts"]]
    train_th = np.asarray(ds["train_thetas"][:, :-1], dtype=np.float32)
    val_th = np.asarray(ds["val_thetas"][:, :-1], dtype=np.float32)
    test_th = np.asarray(ds["test_thetas"][:, :-1], dtype=np.float32)

    mean_events = float(np.mean([s.length for s in test_seqs]))
    yule_nll = float(np.mean([-neutral_joint_log_prob(s) for s in test_seqs]))
    print(
        f"  Loaded ClaDS (train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}, "
        f"mean_events={mean_events:.1f}, yule_nll={yule_nll:.3f})",
        flush=True,
    )

    existing_variants = dict(results.get("ClaDS_iso", {}).get("variants", {}))
    task_res: dict[str, Any] = {
        "n_train": len(train_seqs),
        "n_val": len(val_seqs),
        "n_test": len(test_seqs),
        "mean_events_test": mean_events,
        "yule_nll_test": yule_nll,
        "variants": existing_variants,
    }
    results["ClaDS_iso"] = task_res

    for name, keep_idx, use_anchor, use_rel_bias in variants:
        if name in task_res["variants"] and not force:
            print(f"  [ClaDS | {name:18s}] already in JSON, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(2028)
        torch.cuda.manual_seed_all(2028)
        cfg = ConditionalPointerConfig(
            theta_dim=3,
            isochronous=True,
            d_model=128,
            d_cond=128,
            num_heads=4,
            num_layers=4,
            d_rel=32,
            dropout=0.05,
        )
        model = ConditionalFarmratsPointer(cfg)
        _apply_variant_cond(model, keep_idx, use_anchor, use_rel_bias)
        train_res = train_conditional_pointer(
            model,
            train_seqs,
            train_th,
            val_seqs=val_seqs,
            val_thetas=val_th,
            config=TrainConfig(
                epochs=14,
                batch_size=64,
                lr=5e-4,
                weight_decay=1e-4,
                grad_clip=0.5,
                scheduler="cosine",
                restore_best=True,
                seed=2028,
                device=str(device),
                amp=True,
                bucket_by_length=True,
            ),
        )
        # Strict fp32 evaluation on test set
        model.eval()
        test_cond_ds = ConditionalEventDataset(test_seqs, test_th)
        test_nll = evaluate_conditional_nll(
            model, test_cond_ds, batch_size=32, device=device, amp=False
        )
        rec = eval_clads_shape_recovery(model, test_seqs, test_th, device=device, n_sobol=192)
        elapsed = time.perf_counter() - t0
        entry = {
            "keep_idx": list(keep_idx),
            "use_anchor": use_anchor,
            "use_rel_bias": use_rel_bias,
            "num_params": model.num_parameters(),
            "best_val_nll": float(train_res.best_val_nll),
            "test_nll": float(test_nll),
            "test_nll_per_event": float(test_nll / mean_events),
            "gain_vs_yule": float(yule_nll - test_nll),
            "recovery": rec,
            "elapsed_s": float(elapsed),
        }
        task_res["variants"][name] = entry
        print(
            f"  [ClaDS | {name:18s}] test_nll={test_nll:.3f} "
            f"(gain_vs_yule={yule_nll-test_nll:+.3f}) | "
            f"r(sig)={rec['r_sigma']:.3f} r(alp)={rec['r_alpha']:.3f} "
            f"BF={rec['mean_log_bf_vs_yule']:+.2f} | {elapsed:.1f}s",
            flush=True,
        )
        _save(results, out_path)


def run_bdss_task(
    device: torch.device,
    results: dict[str, Any],
    *,
    variants: list[VariantSpec] = VARIANTS,
    out_path: Path = OUT_PATH,
    force: bool = False,
) -> None:
    print("\n=== TASK C: BDSS Ranked Shape (heterochronous, n in [200, 500]) ===", flush=True)
    pkl_path = _resolve_pkl("phylodeep_track_a", "train_data_6000_500_s2026.pkl")
    ds = _load_pkl(pkl_path)["BDSS"]

    train_seqs = ds["train_seqs"]
    val_seqs = ds["val_seqs"]
    train_th = np.asarray(ds["train_thetas"], dtype=np.float32)
    val_th = np.asarray(ds["val_thetas"], dtype=np.float32)

    mean_events = float(np.mean([s.length for s in val_seqs]))
    neutral_nll = float(np.mean([-neutral_joint_log_prob(s) for s in val_seqs]))
    print(
        f"  Loaded BDSS (train={len(train_seqs)}, val={len(val_seqs)}, "
        f"mean_events={mean_events:.1f}, neutral_ballot_nll={neutral_nll:.3f})",
        flush=True,
    )

    existing_variants = dict(results.get("BDSS_het", {}).get("variants", {}))
    task_res: dict[str, Any] = {
        "n_train": len(train_seqs),
        "n_val": len(val_seqs),
        "mean_events_val": mean_events,
        "neutral_ballot_nll_val": neutral_nll,
        "variants": existing_variants,
    }
    results["BDSS_het"] = task_res

    for name, keep_idx, use_anchor, use_rel_bias in variants:
        if name in task_res["variants"] and not force:
            print(f"  [BDSS  | {name:18s}] already in JSON, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        cfg = ConditionalPointerConfig(
            theta_dim=int(train_th.shape[1]),
            isochronous=False,
            d_model=128,
            d_cond=128,
            num_heads=4,
            num_layers=4,
            d_rel=32,
            dropout=0.05,
            diagonal_init="ballot" if use_anchor else "uniform",
        )
        model = ConditionalFarmratsPointer(cfg)
        _apply_variant_cond(model, keep_idx, use_anchor, use_rel_bias)
        train_res = train_conditional_pointer(
            model,
            train_seqs,
            train_th,
            val_seqs=val_seqs,
            val_thetas=val_th,
            config=TrainConfig(
                epochs=12,
                batch_size=64,
                lr=5e-4,
                weight_decay=1e-4,
                grad_clip=0.5,
                scheduler="cosine",
                restore_best=True,
                seed=2026,
                device=str(device),
                amp=True,
                bucket_by_length=True,
            ),
        )
        model.eval()
        val_cond_ds = ConditionalEventDataset(val_seqs, val_th)
        val_nll = evaluate_conditional_nll(
            model, val_cond_ds, batch_size=32, device=device, amp=False
        )
        elapsed = time.perf_counter() - t0
        entry = {
            "keep_idx": list(keep_idx),
            "use_anchor": use_anchor,
            "use_rel_bias": use_rel_bias,
            "num_params": model.num_parameters(),
            "best_val_nll": float(train_res.best_val_nll),
            "val_nll_fp32": float(val_nll),
            "val_nll_per_event": float(val_nll / mean_events),
            "gain_vs_neutral": float(neutral_nll - val_nll),
            "elapsed_s": float(elapsed),
        }
        task_res["variants"][name] = entry
        print(
            f"  [BDSS  | {name:18s}] val_nll_fp32={val_nll:.3f} "
            f"({val_nll/mean_events:.4f}/ev) | gain_vs_neut={neutral_nll-val_nll:+.3f} "
            f"| {elapsed:.1f}s",
            flush=True,
        )
        _save(results, out_path)


def run_ads_task(
    device: torch.device,
    results: dict[str, Any],
    *,
    variants: list[VariantSpec] = B_REL_PAIR_VARIANTS,
    out_path: Path = OUT_PATH,
    force: bool = False,
) -> None:
    print("\n=== TASK D: ADS Ranked Shape (isochronous, n in [50, 700]) ===", flush=True)
    pkl_path = _resolve_pkl("macroevolution_ads_sable", "ads_data_30000_1000_200_s2029.pkl")
    ds = _load_pkl(pkl_path)

    train_seqs = [t.seq for t in ds["train_tts"][:6000]]
    val_seqs = [t.seq for t in ds["val_tts"][:500]]
    test_seqs = [t.seq for t in ds["test_tts"]]
    train_th = np.asarray(ds["train_thetas"][:6000, :2], dtype=np.float32)
    val_th = np.asarray(ds["val_thetas"][:500, :2], dtype=np.float32)
    test_th = np.asarray(ds["test_thetas"][:, :2], dtype=np.float32)

    mean_events_val = float(np.mean([s.length for s in val_seqs]))
    yule_nll_val = float(np.mean([-neutral_joint_log_prob(s) for s in val_seqs]))
    mean_events_test = float(np.mean([s.length for s in test_seqs]))
    yule_nll_test = float(np.mean([-neutral_joint_log_prob(s) for s in test_seqs]))
    print(
        f"  Loaded ADS (train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}, "
        f"mean_events_test={mean_events_test:.1f}, yule_nll_test={yule_nll_test:.3f})",
        flush=True,
    )

    existing_variants = dict(results.get("ADS_iso", {}).get("variants", {}))
    task_res: dict[str, Any] = {
        "n_train": len(train_seqs),
        "n_val": len(val_seqs),
        "n_test": len(test_seqs),
        "mean_events_val": mean_events_val,
        "yule_nll_val": yule_nll_val,
        "mean_events_test": mean_events_test,
        "yule_nll_test": yule_nll_test,
        "variants": existing_variants,
    }
    results["ADS_iso"] = task_res

    for name, keep_idx, use_anchor, use_rel_bias in variants:
        if name in task_res["variants"] and not force:
            print(f"  [ADS   | {name:18s}] already in JSON, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(2029)
        torch.cuda.manual_seed_all(2029)
        cfg = ConditionalPointerConfig(
            theta_dim=2,
            isochronous=True,
            d_model=128,
            d_cond=128,
            num_heads=4,
            num_layers=4,
            d_rel=32,
            dropout=0.05,
        )
        model = ConditionalFarmratsPointer(cfg)
        _apply_variant_cond(model, keep_idx, use_anchor, use_rel_bias)
        train_res = train_conditional_pointer(
            model,
            train_seqs,
            train_th,
            val_seqs=val_seqs,
            val_thetas=val_th,
            config=TrainConfig(
                epochs=14,
                batch_size=64,
                lr=5e-4,
                weight_decay=1e-4,
                grad_clip=0.5,
                scheduler="cosine",
                restore_best=True,
                seed=2029,
                device=str(device),
                amp=True,
                bucket_by_length=True,
            ),
        )
        model.eval()
        val_cond_ds = ConditionalEventDataset(val_seqs, val_th)
        val_nll = evaluate_conditional_nll(
            model, val_cond_ds, batch_size=32, device=device, amp=False
        )
        test_cond_ds = ConditionalEventDataset(test_seqs, test_th)
        test_nll = evaluate_conditional_nll(
            model, test_cond_ds, batch_size=32, device=device, amp=False
        )
        rec = eval_ads_shape_recovery(model, test_seqs, test_th, device=device, n_sobol=128)
        elapsed = time.perf_counter() - t0
        entry = {
            "keep_idx": list(keep_idx),
            "use_anchor": use_anchor,
            "use_rel_bias": use_rel_bias,
            "num_params": model.num_parameters(),
            "best_val_nll": float(train_res.best_val_nll),
            "val_nll_fp32": float(val_nll),
            "val_nll_per_event": float(val_nll / mean_events_val),
            "gain_vs_yule_val": float(yule_nll_val - val_nll),
            "test_nll": float(test_nll),
            "test_nll_per_event": float(test_nll / mean_events_test),
            "gain_vs_yule": float(yule_nll_test - test_nll),
            "recovery": rec,
            "elapsed_s": float(elapsed),
        }
        task_res["variants"][name] = entry
        print(
            f"  [ADS   | {name:18s}] test_nll={test_nll:.3f} (val={val_nll:.3f}) "
            f"(gain_vs_yule={yule_nll_test-test_nll:+.3f}) | "
            f"r(phi_s)={rec['r_phi_s']:.3f} r(turn)={rec['r_turnover']:.3f} "
            f"BF={rec['mean_log_bf_vs_yule']:+.2f} | {elapsed:.1f}s",
            flush=True,
        )
        _save(results, out_path)


def run_bdei_task(
    device: torch.device,
    results: dict[str, Any],
    *,
    variants: list[VariantSpec] = B_REL_PAIR_VARIANTS,
    out_path: Path = OUT_PATH,
    force: bool = False,
) -> None:
    print("\n=== TASK E: BDEI Ranked Shape (heterochronous, n in [200, 500]) ===", flush=True)
    pkl_path = _resolve_pkl("phylodeep_track_a", "train_data_6000_500_s2026.pkl")
    ds = _load_pkl(pkl_path)["BDEI"]

    train_seqs = ds["train_seqs"]
    val_seqs = ds["val_seqs"]
    train_th = np.asarray(ds["train_thetas"], dtype=np.float32)
    val_th = np.asarray(ds["val_thetas"], dtype=np.float32)

    mean_events = float(np.mean([s.length for s in val_seqs]))
    neutral_nll = float(np.mean([-neutral_joint_log_prob(s) for s in val_seqs]))
    print(
        f"  Loaded BDEI (train={len(train_seqs)}, val={len(val_seqs)}, "
        f"mean_events={mean_events:.1f}, neutral_ballot_nll={neutral_nll:.3f})",
        flush=True,
    )

    existing_variants = dict(results.get("BDEI_het", {}).get("variants", {}))
    task_res: dict[str, Any] = {
        "n_train": len(train_seqs),
        "n_val": len(val_seqs),
        "mean_events_val": mean_events,
        "neutral_ballot_nll_val": neutral_nll,
        "variants": existing_variants,
    }
    results["BDEI_het"] = task_res

    for name, keep_idx, use_anchor, use_rel_bias in variants:
        if name in task_res["variants"] and not force:
            print(f"  [BDEI  | {name:18s}] already in JSON, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        torch.manual_seed(2026)
        torch.cuda.manual_seed_all(2026)
        cfg = ConditionalPointerConfig(
            theta_dim=int(train_th.shape[1]),
            isochronous=False,
            d_model=128,
            d_cond=128,
            num_heads=4,
            num_layers=4,
            d_rel=32,
            dropout=0.05,
            diagonal_init="ballot" if use_anchor else "uniform",
        )
        model = ConditionalFarmratsPointer(cfg)
        _apply_variant_cond(model, keep_idx, use_anchor, use_rel_bias)
        train_res = train_conditional_pointer(
            model,
            train_seqs,
            train_th,
            val_seqs=val_seqs,
            val_thetas=val_th,
            config=TrainConfig(
                epochs=12,
                batch_size=64,
                lr=5e-4,
                weight_decay=1e-4,
                grad_clip=0.5,
                scheduler="cosine",
                restore_best=True,
                seed=2026,
                device=str(device),
                amp=True,
                bucket_by_length=True,
            ),
        )
        model.eval()
        val_cond_ds = ConditionalEventDataset(val_seqs, val_th)
        val_nll = evaluate_conditional_nll(
            model, val_cond_ds, batch_size=32, device=device, amp=False
        )
        elapsed = time.perf_counter() - t0
        entry = {
            "keep_idx": list(keep_idx),
            "use_anchor": use_anchor,
            "use_rel_bias": use_rel_bias,
            "num_params": model.num_parameters(),
            "best_val_nll": float(train_res.best_val_nll),
            "val_nll_fp32": float(val_nll),
            "val_nll_per_event": float(val_nll / mean_events),
            "gain_vs_neutral": float(neutral_nll - val_nll),
            "elapsed_s": float(elapsed),
        }
        task_res["variants"][name] = entry
        print(
            f"  [BDEI  | {name:18s}] val_nll_fp32={val_nll:.3f} "
            f"({val_nll/mean_events:.4f}/ev) | gain_vs_neut={neutral_nll-val_nll:+.3f} "
            f"| {elapsed:.1f}s",
            flush=True,
        )
        _save(results, out_path)


def _filter_variants(
    default_variants: list[VariantSpec], requested: list[str] | None
) -> list[VariantSpec]:
    if not requested:
        return default_variants
    by_name = {v[0]: v for v in VARIANTS}
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        raise ValueError(f"Unknown variants: {unknown}; valid: {list(by_name)}")
    return [by_name[name] for name in requested]


def main() -> None:
    parser = argparse.ArgumentParser(description="TimetreeLM token, anchor, and b_rel ablation")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=ALL_TASKS,
        default=list(ALL_TASKS),
        help="Subset of tasks to run (default: all 5)",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Subset of variants to run (default: task defaults)",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=OUT_PATH,
        help=f"Output JSON path (default: {OUT_PATH})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run variants even if already present in the output JSON",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Token, neutral-anchor & b_rel ablation on {device}", flush=True)
    out_path: Path = args.out_path
    if out_path.exists():
        results: dict[str, Any] = json.loads(out_path.read_text())
        results["device"] = str(device)
    else:
        results = {"device": str(device)}

    task_runners = {
        "Jaffe_BCR": (run_jaffe_task, VARIANTS),
        "ClaDS_iso": (run_clads_task, VARIANTS),
        "BDSS_het": (run_bdss_task, VARIANTS),
        "ADS_iso": (run_ads_task, B_REL_PAIR_VARIANTS),
        "BDEI_het": (run_bdei_task, B_REL_PAIR_VARIANTS),
    }

    for task_name in args.tasks:
        runner, default_vars = task_runners[task_name]
        selected_vars = _filter_variants(default_vars, args.variants)
        existing = results.get(task_name, {}).get("variants", {})
        if not args.force and all(v[0] in existing for v in selected_vars):
            print(f"Skipping {task_name} (all requested variants already in JSON)", flush=True)
            continue
        runner(device, results, variants=selected_vars, out_path=out_path, force=args.force)

    results["total_elapsed_s"] = float(time.perf_counter() - t_all)
    if device.type == "cuda":
        results["peak_cuda_alloc_mib"] = float(
            torch.cuda.max_memory_allocated() / (1024**2)
        )
    _save(results, out_path)
    print(
        f"\nALL ABLATIONS DONE in {results['total_elapsed_s']:.1f}s -> {out_path}",
        flush=True,
    )
    if device.type == "cuda":
        print(f"Peak CUDA allocated: {results['peak_cuda_alloc_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()

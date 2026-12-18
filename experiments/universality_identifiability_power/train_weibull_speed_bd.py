#!/usr/bin/env python3
"""Train 5-member TimetreeLM ensemble (shape + timing) for Weibull-dwell Speed-Heterogeneity Viral BD.

Uses the exact viral TimetreeLM architecture from Table S7:
  - Shape (ConditionalFarmratsPointer): d_model=128, L_blk=4, H=4, d_rel=32, dropout=0.05,
    theta_dim=3 -> (R_0, rho, q_tilde)
  - Timing (ConditionalTimingDecoder): d_model=128, 3 enc / 3 dec, H=4, K_m=8, dropout=0.05,
    theta_dim=4 -> (R_0, tau, rho, q_tilde) with timescale_index=1 (exact dimensional equivariance!)
  - Training split: 30,000 train + 1,000 val trees per sub-network, n in [200, 500], tau=1.0.

Supports staged/parallel GPU execution via --stage {sim,shape,timing,all} and --ens-indices.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
TIMETREELM_ROOT = Path(
    os.environ.get(
        "TIMETREELM_ROOT",
        os.environ.get("FARMRATS2_ROOT", str(Path.home() / "re" / "TimetreeLM")),
    )
)
sys.path.insert(0, str(TIMETREELM_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from timetreelm.conditional import (
    ConditionalFarmratsPointer,
    ConditionalPointerConfig,
)
from timetreelm.events import EventSequence, neutral_joint_log_prob
from timetreelm.sbi import (
    load_conditional_checkpoint,
    save_conditional_checkpoint,
    train_conditional_pointer,
)
from timetreelm.timetree import Timetree, simulated_to_timetree
from timetreelm.timetree_model import (
    ConditionalTimingDecoder,
    TimingDecoderConfig,
    load_timing_checkpoint,
    save_timing_checkpoint,
    train_timing_decoder,
)
from timetreelm.training import TrainConfig, resolve_device
from weibull_speed_bd import (
    DEFAULT_K_WEIBULL,
    DEFAULT_R_SPEEDS,
    TRAIN_QTILDE_BOUNDS,
    TRAIN_R0_BOUNDS,
    TRAIN_RHO_BOUNDS,
    simulate_weibull_speed_bd,
)


def _sim_worker(args: tuple[int, int, int, int, bool]) -> tuple[list[Any], np.ndarray]:
    count, seed, min_tips, max_tips, keep_timetree = args
    rng = np.random.default_rng(seed)
    items: list[Any] = []
    thetas: list[list[float]] = []

    while len(items) < count:
        n_tips = int(rng.integers(min_tips, max_tips + 1))
        r0 = float(rng.uniform(*TRAIN_R0_BOUNDS))
        rho = float(rng.uniform(*TRAIN_RHO_BOUNDS))
        q_tilde = float(rng.uniform(*TRAIN_QTILDE_BOUNDS))
        try:
            sim = simulate_weibull_speed_bd(
                r0,
                1.0,
                rho,
                q_tilde,
                n_tips,
                r_speeds=DEFAULT_R_SPEEDS,
                k_weibull=DEFAULT_K_WEIBULL,
                rng=rng,
            )
        except RuntimeError:
            continue
        if keep_timetree:
            items.append(simulated_to_timetree(sim, include_root_stem=True))
            # Full timing theta: [R_0, tau, rho, q_tilde] with timescale_index = 1
            thetas.append([r0, 1.0, rho, q_tilde])
        else:
            items.append(sim.seq)
            # Shape theta: [R_0, rho, q_tilde]
            thetas.append([r0, rho, q_tilde])

    return items, np.asarray(thetas, dtype=np.float32)


def simulate_split(
    n_train: int,
    n_val: int,
    *,
    keep_timetree: bool,
    seed: int,
    n_workers: int,
    min_tips: int = 200,
    max_tips: int = 500,
) -> dict[str, Any]:
    total = n_train + n_val
    chunks = [total // n_workers] * n_workers
    for i in range(total % n_workers):
        chunks[i] += 1
    tasks = [
        (c, seed + 1009 * idx, min_tips, max_tips, keep_timetree)
        for idx, c in enumerate(chunks)
        if c > 0
    ]
    all_items: list[Any] = []
    all_th: list[np.ndarray] = []
    if n_workers <= 1:
        for t in tasks:
            it, th = _sim_worker(t)
            all_items.extend(it)
            all_th.append(th)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for it, th in pool.map(_sim_worker, tasks):
                all_items.extend(it)
                all_th.append(th)
    th_arr = np.concatenate(all_th, axis=0)
    if keep_timetree:
        return {
            "train_tts": all_items[:n_train],
            "train_thetas": th_arr[:n_train],
            "val_tts": all_items[n_train:],
            "val_thetas": th_arr[n_train:],
        }
    return {
        "train_seqs": all_items[:n_train],
        "train_thetas": th_arr[:n_train],
        "val_seqs": all_items[n_train:],
        "val_thetas": th_arr[n_train:],
    }


def ensure_datasets(
    out_dir: Path,
    *,
    n_train: int,
    n_val: int,
    seed: int,
    n_workers: int,
    need_shape: bool,
    need_timing: bool,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape_cache = out_dir / f"weibull_shape_data_{n_train}_{n_val}_s{seed}.pkl"
    timing_cache = out_dir / f"weibull_timing_data_{n_train}_{n_val}_s{seed + 1}.pkl"

    if need_shape and not shape_cache.exists():
        t0 = time.perf_counter()
        print(
            f"[Sim Shape] Simulating {n_train} train + {n_val} val EventSequences "
            f"(n in [200, 500]) with {n_workers} workers...",
            flush=True,
        )
        ds = simulate_split(
            n_train, n_val, keep_timetree=False, seed=seed, n_workers=n_workers
        )
        # Compute neutral baseline NLL on val set
        val_neutral_nll = float(np.mean([-neutral_joint_log_prob(s) for s in ds["val_seqs"]]))
        ds["val_neutral_nll"] = val_neutral_nll
        with open(shape_cache, "wb") as f:
            pickle.dump(ds, f)
        print(
            f"  Saved {shape_cache} in {time.perf_counter() - t0:.1f}s "
            f"(val neutral NLL = {val_neutral_nll:.3f} nats/tree)",
            flush=True,
        )

    if need_timing and not timing_cache.exists():
        t0 = time.perf_counter()
        print(
            f"[Sim Timing] Simulating {n_train} train + {n_val} val Timetrees "
            f"(n in [200, 500]) with {n_workers} workers...",
            flush=True,
        )
        ds = simulate_split(
            n_train, n_val, keep_timetree=True, seed=seed + 100_000, n_workers=n_workers
        )
        with open(timing_cache, "wb") as f:
            pickle.dump(ds, f)
        print(
            f"  Saved {timing_cache} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    return shape_cache, timing_cache


def train_shape_members(
    out_dir: Path,
    shape_cache: Path,
    ens_indices: list[int],
    *,
    epochs: int,
    batch_size: int,
    d_model: int,
    num_layers: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(shape_cache, "rb") as f:
        ds = pickle.load(f)
    val_neutral_nll = float(
        ds.get(
            "val_neutral_nll",
            np.mean([-neutral_joint_log_prob(s) for s in ds["val_seqs"]]),
        )
    )
    metas: list[dict[str, Any]] = []
    for ens_idx in ens_indices:
        ckpt_path = ckpt_dir / f"WeibullSpeedBD_shape_ens{ens_idx}.pt"
        if ckpt_path.exists():
            print(f"[Shape ens{ens_idx}] Exists at {ckpt_path}, skipping.", flush=True)
            _, extra = load_conditional_checkpoint(ckpt_path, device=device)
            metas.append(dict(extra))
            continue

        cfg = ConditionalPointerConfig(
            theta_dim=3,
            isochronous=False,
            d_model=d_model,
            d_cond=d_model,
            num_heads=4,
            num_layers=num_layers,
            d_rel=32,
            dropout=0.05,
        )
        model = ConditionalFarmratsPointer(cfg)
        print(
            f"[Train Shape ens{ens_idx}] params={model.num_parameters():,}, "
            f"epochs={epochs}, batch={batch_size}, device={device}, val_neutral={val_neutral_nll:.3f}",
            flush=True,
        )
        tcfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            lr=5e-4,
            weight_decay=1e-4,
            grad_clip=0.5,
            scheduler="cosine",
            restore_best=True,
            seed=seed + 1000 * ens_idx,
            device=str(device),
            amp=True,
            bucket_by_length=True,
        )
        res = train_conditional_pointer(
            model,
            ds["train_seqs"],
            ds["train_thetas"],
            val_seqs=ds["val_seqs"],
            val_thetas=ds["val_thetas"],
            config=tcfg,
        )
        gain = val_neutral_nll - float(res.best_val_nll)
        extra = {
            "ens_idx": ens_idx,
            "n_train": len(ds["train_seqs"]),
            "n_val": len(ds["val_seqs"]),
            "epochs": epochs,
            "val_neutral_nll": val_neutral_nll,
            "best_val_nll": float(res.best_val_nll),
            "val_gain_over_neutral_nats": gain,
            "final_train_nll": float(res.train_nll_history[-1]),
            "elapsed_seconds": float(res.elapsed_seconds),
            "train_nll_history": [float(x) for x in res.train_nll_history],
            "val_nll_history": [float(x) for x in res.val_nll_history],
        }
        save_conditional_checkpoint(ckpt_path, model, extra=extra)
        metas.append(extra)
        print(
            f"  [Shape ens{ens_idx}] done in {res.elapsed_seconds:.1f}s | "
            f"train={res.train_nll_history[-1]:.3f} | best_val={res.best_val_nll:.3f} | "
            f"gain_vs_neutral=+{gain:.3f} nats/tree",
            flush=True,
        )
    return metas


def train_timing_members(
    out_dir: Path,
    timing_cache: Path,
    ens_indices: list[int],
    *,
    epochs: int,
    batch_size: int,
    d_model: int,
    enc_layers: int,
    dec_layers: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(timing_cache, "rb") as f:
        ds = pickle.load(f)

    metas: list[dict[str, Any]] = []
    for ens_idx in ens_indices:
        ckpt_path = ckpt_dir / f"WeibullSpeedBD_timing_ens{ens_idx}.pt"
        if ckpt_path.exists():
            print(f"[Timing ens{ens_idx}] Exists at {ckpt_path}, skipping.", flush=True)
            _, extra = load_timing_checkpoint(ckpt_path, device=device)
            metas.append(dict(extra))
            continue

        cfg = TimingDecoderConfig(
            theta_dim=4,
            timescale_index=1,
            include_root_stem=True,
            d_model=d_model,
            d_cond=d_model,
            num_heads=4,
            num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers,
            num_mixtures=8,
            dropout=0.05,
        )
        model = ConditionalTimingDecoder(cfg)
        print(
            f"[Train Timing ens{ens_idx}] params={model.num_parameters():,}, "
            f"epochs={epochs}, batch={batch_size}, device={device}",
            flush=True,
        )
        tcfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            lr=2e-3,
            weight_decay=1e-4,
            grad_clip=1.0,
            scheduler="cosine",
            restore_best=True,
            seed=seed + 2000 + 1000 * ens_idx,
            device=str(device),
            amp=True,
            bucket_by_length=True,
        )
        res = train_timing_decoder(
            model,
            ds["train_tts"],
            ds["train_thetas"],
            val_timetrees=ds["val_tts"],
            val_thetas=ds["val_thetas"],
            config=tcfg,
            loss_mode="per_event",
        )
        extra = {
            "ens_idx": ens_idx,
            "n_train": len(ds["train_tts"]),
            "n_val": len(ds["val_tts"]),
            "epochs": epochs,
            "best_val_nll": float(res.best_val_nll),
            "final_train_nll": float(res.train_nll_history[-1]),
            "elapsed_seconds": float(res.elapsed_seconds),
            "train_nll_history": [float(x) for x in res.train_nll_history],
            "val_nll_history": [float(x) for x in res.val_nll_history],
        }
        save_timing_checkpoint(ckpt_path, model, extra=extra)
        metas.append(extra)
        print(
            f"  [Timing ens{ens_idx}] done in {res.elapsed_seconds:.1f}s | "
            f"train={res.train_nll_history[-1]:.3f} | best_val={res.best_val_nll:.3f}",
            flush=True,
        )
    return metas


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Weibull Speed-BD TimetreeLM 5-member ensemble.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=TIMETREELM_ROOT / "results" / "weibull_speed_bd_sable",
    )
    parser.add_argument("--stage", choices=("sim", "shape", "timing", "all"), default="all")
    parser.add_argument("--ens-indices", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-train", type=int, default=30000)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument("--shape-epochs", type=int, default=16)
    parser.add_argument("--timing-epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--shape-layers", type=int, default=4)
    parser.add_argument("--enc-layers", type=int, default=3)
    parser.add_argument("--dec-layers", type=int, default=3)
    parser.add_argument("--n-workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    need_shape = args.stage in ("sim", "shape", "all")
    need_timing = args.stage in ("sim", "timing", "all")
    shape_cache, timing_cache = ensure_datasets(
        args.out_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        seed=args.seed,
        n_workers=args.n_workers,
        need_shape=need_shape,
        need_timing=need_timing,
    )
    if args.stage == "sim":
        print("[Sim] Both datasets ready.", flush=True)
        return

    device = resolve_device(args.device)
    if args.stage in ("shape", "all"):
        s_metas = train_shape_members(
            args.out_dir,
            shape_cache,
            args.ens_indices,
            epochs=args.shape_epochs,
            batch_size=args.batch_size,
            d_model=args.d_model,
            num_layers=args.shape_layers,
            seed=args.seed,
            device=device,
        )
        (args.out_dir / f"shape_meta_{'_'.join(map(str, args.ens_indices))}.json").write_text(
            json.dumps(s_metas, indent=2)
        )

    if args.stage in ("timing", "all"):
        t_metas = train_timing_members(
            args.out_dir,
            timing_cache,
            args.ens_indices,
            epochs=args.timing_epochs,
            batch_size=args.batch_size,
            d_model=args.d_model,
            enc_layers=args.enc_layers,
            dec_layers=args.dec_layers,
            seed=args.seed,
            device=device,
        )
        (args.out_dir / f"timing_meta_{'_'.join(map(str, args.ens_indices))}.json").write_text(
            json.dumps(t_metas, indent=2)
        )


if __name__ == "__main__":
    main()

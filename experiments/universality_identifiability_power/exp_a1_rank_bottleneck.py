"""Experiment A1: Empirical test of Proposition T2 (fixed-d_key rank / retroactive-subtree bottleneck).

Constructs the exact valid isochronous branching distribution on S_n^iso (n = 63, m = 62, L = 61)
with K = 15 active target parents j_1..j_15 (K - 1 = 14 degrees of freedom) whose prefix s_{<=30}
is deterministic and identical across all 2^15 binary post-30 sibling-explosion patterns z in {0,1}^15.
At the final step i* = 61, P(a_61 = j_u | z) = softmax(beta * z)_u (beta = 4.0).

Trains FarmratsPointer in fp32 holding d_model=64, num_layers=3, num_heads=4 fixed and sweeping
d_key in {1, 2, 4, 8, 12, 14, 16, 32}. Measures exact step-61 held-out KL(P_true || q_phi) vs d_key.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from timetreelm.events import EventSequence
from timetreelm.model import FarmratsPointer, PointerConfig
from timetreelm.tokenizer import collate_events, prepare_event_example

K_PARENTS = 15
R_PREFIX = 30  # Complete binary tree on ranks 0..30: rank 15 = reservoir, ranks 16..30 = K=15 target parents
N_TIPS = 63    # m = 62, L = 61 (steps i = 1..61)
TARGET_STEP = 61
BETA = 4.0


def build_base_prefix() -> list[int]:
    """Deterministic parent choices a_1..a_45:
    - i = 1..30: complete binary tree (parent of i is (i - 1) // 2).
      After i = 30: ranks 15..30 each have D = 2 (rank 15 is reservoir; ranks 16..30 are j_1..j_15).
    - i = 31..45: attach a_{30+u} = 15 + u for u = 1..15, so j_u = 15 + u drops to D = 1 and its
      first child is c_u = 30 + u with D = 2.
    """
    a = []
    for i in range(1, 31):
        a.append((i - 1) // 2)
    for u in range(1, K_PARENTS + 1):
        a.append(15 + u)
    return a


BASE_A = build_base_prefix()


def sample_batch_sequences(
    n_samples: int, rng: np.random.Generator
) -> tuple[list[EventSequence], np.ndarray]:
    """Sample valid EventSequences from exact retroactive sibling-explosion process."""
    seqs: list[EventSequence] = []
    z_mat = rng.integers(0, 2, size=(n_samples, K_PARENTS))
    logits_all = BETA * z_mat.astype(np.float64)
    logits_all -= logits_all.max(axis=1, keepdims=True)
    probs_all = np.exp(logits_all)
    probs_all /= probs_all.sum(axis=1, keepdims=True)

    e_iso = tuple([1] * (N_TIPS - 2))
    for s_idx in range(n_samples):
        a = list(BASE_A)
        res = 15
        z = z_mat[s_idx]
        for u in range(1, K_PARENTS + 1):
            step = 45 + u
            if z[u - 1] == 1:
                a.append(30 + u)  # first child of j_u branches
            else:
                a.append(res)     # neutral reservoir branches
                res = step        # newly opened node becomes active reservoir
        # Step 61: choose among j_1..j_15 = 16..30 according to softmax(beta * z)
        u_choice = int(rng.choice(K_PARENTS, p=probs_all[s_idx]))
        a.append(16 + u_choice)
        seqs.append(EventSequence(n_tips=N_TIPS, isochronous=True, parents=tuple(a), events=e_iso))
    return seqs, probs_all


def eval_step61_kl(
    model: FarmratsPointer,
    examples: list,
    true_probs: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    """Compute exact expected KL(P_true(. | z) || q_phi(. | z)) at step 61 (index 60)."""
    model.eval()
    kls = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = collate_events(examples[start : start + batch_size]).to(device)
            ptr_logits, _ = model.forward_distributions(batch)
            # Step 61 is index 60 in 0-indexed (0..60)
            log_q = F.log_softmax(ptr_logits[:, TARGET_STEP - 1, :], dim=-1)
            log_q_targets = log_q[:, 16 : 16 + K_PARENTS].cpu().numpy().astype(np.float64)
            p_true = true_probs[start : start + batch_size]
            # Exact KL = sum_{u} p_true * (log p_true - log q_phi)
            kl = np.sum(p_true * (np.log(np.maximum(p_true, 1e-30)) - log_q_targets), axis=1)
            kls.append(kl)
    return float(np.mean(np.concatenate(kls)))


def run_single_dkey(
    d_key: int,
    train_examples: list,
    train_probs: np.ndarray,
    test_examples: list,
    test_probs: np.ndarray,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 128,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = PointerConfig(
        isochronous=True,
        d_model=64,
        num_heads=4,
        num_layers=3,
        d_ff=256,
        d_key=d_key,
        d_rel=32,
        dropout=0.0,
    )
    model = FarmratsPointer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Train directly on exact soft cross-entropy at step 61 (eliminates sampling noise so
    # we measure pure architectural expressivity of PointerHead at each d_key!).
    n_train = len(train_examples)
    p_train_t = torch.tensor(train_probs, dtype=torch.float32)

    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size].tolist()
            batch = collate_events([train_examples[i] for i in idx]).to(device)
            p_tgt = p_train_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            ptr_logits, _ = model.forward_distributions(batch)
            log_q = F.log_softmax(ptr_logits[:, TARGET_STEP - 1, :], dim=-1)
            # Cross-entropy against exact P_true(. | z) over j_1..j_15 (0 mass outside)
            loss = -(p_tgt * log_q[:, 16 : 16 + K_PARENTS]).sum(dim=-1).mean()
            loss.backward()
            opt.step()
        sched.step()

    train_kl = eval_step61_kl(model, train_examples[:1000], train_probs[:1000], device)
    test_kl = eval_step61_kl(model, test_examples, test_probs, device)
    elapsed = time.perf_counter() - t0
    return {
        "d_key": d_key,
        "K_minus_1": K_PARENTS - 1,
        "train_kl": train_kl,
        "test_kl": test_kl,
        "elapsed_s": elapsed,
        "num_params": sum(p.numel() for p in model.parameters()),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | n={N_TIPS}, K={K_PARENTS} (K-1={K_PARENTS-1}), beta={BETA}", flush=True)
    rng = np.random.default_rng(2026)
    train_seqs, train_probs = sample_batch_sequences(8000, rng)
    test_seqs, test_probs = sample_batch_sequences(2000, rng)
    train_ex = [prepare_event_example(s) for s in train_seqs]
    test_ex = [prepare_event_example(s) for s in test_seqs]

    # Neutral baseline KL (uniform over active parents: at step 61 there are 62 open lineages,
    # each j_u has D=1, so q_neut(j_u) = 1/62; KL against uniform over 15 parents is also informative).
    h_true = float(np.mean(-np.sum(test_probs * np.log(np.maximum(test_probs, 1e-30)), axis=1)))
    kl_unif15 = float(math.log(K_PARENTS) - h_true)
    print(f"True conditional entropy H(P*): {h_true:.4f} nats | KL(P* || Unif(15)): {kl_unif15:.4f} nats", flush=True)

    d_keys = [1, 2, 4, 8, 12, 14, 16, 32]
    results = []
    print(f"{'d_key':>5s} | {'train_KL':>10s} | {'test_KL':>10s} | {'% of Unif15':>11s} | {'time_s':>7s}", flush=True)
    print("-" * 56, flush=True)
    for dk in d_keys:
        res = run_single_dkey(dk, train_ex, train_probs, test_ex, test_probs, device)
        results.append(res)
        pct = 100.0 * res["test_kl"] / kl_unif15
        print(f"{dk:5d} | {res['train_kl']:10.5f} | {res['test_kl']:10.5f} | {pct:10.2f}% | {res['elapsed_s']:7.1f}", flush=True)

    exp_repo_root = Path(__file__).resolve().parents[2]
    out_path = exp_repo_root / "results" / "universality_identifiability_power" / "exp_a1_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"n_tips": N_TIPS, "K": K_PARENTS, "beta": BETA, "kl_unif15": kl_unif15, "results": results}, indent=2))
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

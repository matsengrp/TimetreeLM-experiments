#!/usr/bin/env bash
# Reproducible runner for training and evaluating Candidate 2 (Weibull-dwell Semi-Markov
# Speed-Heterogeneity Viral BD) on sable using idle GPUs 1, 2, 3.
set -euo pipefail

export TIMETREELM_ROOT="${TIMETREELM_ROOT:-/home/matsen/re/TimetreeLM}"
export PYTHONUNBUFFERED=1
PY="${TIMETREELM_ROOT}/.venv/bin/python"
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT_DIR:-${TIMETREELM_ROOT}/results/weibull_speed_bd_sable}"
mkdir -p "${OUT}/logs"

echo "=== Stage 1: Simulating training/val datasets $(date) ==="
timeout 10m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
  --out-dir "${OUT}" --stage sim \
  --n-train 30000 --n-val 1000 --n-workers 32 --seed 2026

echo "=== Stage 2: Parallel 5-member training on GPUs 1, 2, 3 $(date) ==="
(
  export CUDA_VISIBLE_DEVICES=1
  timeout 45m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
    --out-dir "${OUT}" --stage shape --ens-indices 0 1 --shape-epochs 16 --batch-size 64 --seed 2026
  timeout 45m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
    --out-dir "${OUT}" --stage timing --ens-indices 0 1 --timing-epochs 18 --batch-size 64 --seed 2026
) > "${OUT}/logs/gpu1.log" 2>&1 &
PID1=$!

(
  export CUDA_VISIBLE_DEVICES=2
  timeout 45m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
    --out-dir "${OUT}" --stage shape --ens-indices 2 3 --shape-epochs 16 --batch-size 64 --seed 2026
  timeout 45m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
    --out-dir "${OUT}" --stage timing --ens-indices 2 --timing-epochs 18 --batch-size 64 --seed 2026
) > "${OUT}/logs/gpu2.log" 2>&1 &
PID2=$!

(
  export CUDA_VISIBLE_DEVICES=3
  timeout 45m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
    --out-dir "${OUT}" --stage shape --ens-indices 4 --shape-epochs 16 --batch-size 64 --seed 2026
  timeout 45m "${PY}" "${WORK}/train_weibull_speed_bd.py" \
    --out-dir "${OUT}" --stage timing --ens-indices 3 4 --timing-epochs 18 --batch-size 64 --seed 2026
) > "${OUT}/logs/gpu3.log" 2>&1 &
PID3=$!

echo "Launched GPU1=${PID1}, GPU2=${PID2}, GPU3=${PID3}"
wait "${PID1}"
echo "GPU1 finished $(date)"
wait "${PID2}"
echo "GPU2 finished $(date)"
wait "${PID3}"
echo "GPU3 finished $(date)"

echo "=== Training logs summary ==="
grep -E "done in|gain_vs_neutral" "${OUT}/logs/gpu"*.log || true

echo "=== Stage 3: Strictly fp32 Congruence, Fisher & 2D Profile Eval on GPU 1 $(date) ==="
export CUDA_VISIBLE_DEVICES=1
timeout 25m "${PY}" "${WORK}/eval_weibull_speed_bd_congruence.py" \
  --ckpt-dir "${OUT}/checkpoints" \
  --out-path "${OUT}/weibull_speed_bd_congruence.json" \
  --n-trees-fisher 50 --n-trees-grid 20 --n-tips 300 --seed 101 --batch-size 256

echo "=== ALL DONE $(date) ==="

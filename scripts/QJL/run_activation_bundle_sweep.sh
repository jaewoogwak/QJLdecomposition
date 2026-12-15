#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-.venv/bin/python}"
MODE="${MODE:-sweep}"
MODEL_PATH="${MODEL_PATH:-/home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat}"
OUTPUT_DIR="${OUTPUT_DIR:-results/activation_bundle/d2n_k2}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$OUTPUT_DIR/checkpoint}"
CACHE_DIR="${CACHE_DIR:-results/activation_bundle/shared_cache}"
QJL_D_FACTOR="${QJL_D_FACTOR:-2}"
GROUP_SIZE="${GROUP_SIZE:-2}"
PAIRING="${PAIRING:-similarity}"
LAYERS="${LAYERS:-all}"
CASES="${CASES:-A,B,C,D,E}"
TASKS="${TASKS:-arc_easy,arc_challenge,hellaswag,winogrande}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
EVAL_LIMIT="${EVAL_LIMIT:-0}"
BACKEND="${BACKEND:-triton}"

args=(--mode "$MODE" --model-path "$MODEL_PATH" --output-dir "$OUTPUT_DIR"
      --checkpoint-dir "$CHECKPOINT_DIR" --cache-dir "$CACHE_DIR"
      --qjl-d-factor "$QJL_D_FACTOR" --group-size "$GROUP_SIZE"
      --pairing "$PAIRING" --layers "$LAYERS"
      --cases "$CASES" --task "$TASKS" --eval-batch-size "$EVAL_BATCH_SIZE"
      --eval-limit "$EVAL_LIMIT" --backend "$BACKEND")
if [[ -n "${ALIGNMENT:-}" ]]; then args+=(--alignment "$ALIGNMENT"); fi
if [[ -n "${ALIGNMENT_BLOCK_SIZE:-}" ]]; then args+=(--alignment_block_size "$ALIGNMENT_BLOCK_SIZE"); fi
if [[ -n "${BUTTERFLY_DEPTH:-}" ]]; then args+=(--butterfly_depth "$BUTTERFLY_DEPTH"); fi
if [[ -n "${BUTTERFLY_STEPS:-}" ]]; then args+=(--butterfly_steps "$BUTTERFLY_STEPS"); fi
if [[ -n "${BUTTERFLY_LR:-}" ]]; then args+=(--butterfly_lr "$BUTTERFLY_LR"); fi
if [[ -n "${BUTTERFLY_OPTIMIZER:-}" ]]; then args+=(--butterfly-optimizer "$BUTTERFLY_OPTIMIZER"); fi
if [[ -n "${BUTTERFLY_MAX_SWEEPS:-}" ]]; then args+=(--butterfly-max-sweeps "$BUTTERFLY_MAX_SWEEPS"); fi
if [[ -n "${BUTTERFLY_SWEEP_TOL:-}" ]]; then args+=(--butterfly-sweep-tol "$BUTTERFLY_SWEEP_TOL"); fi
if [[ -n "${BUTTERFLY_PATIENCE:-}" ]]; then args+=(--butterfly-patience "$BUTTERFLY_PATIENCE"); fi
if [[ -n "${BUTTERFLY_IMPROVEMENT_TOL:-}" ]]; then args+=(--butterfly-improvement-tol "$BUTTERFLY_IMPROVEMENT_TOL"); fi
if [[ "${BUTTERFLY_EARLY_STOPPING:-1}" == 0 ]]; then args+=(--no-butterfly-early-stopping); fi
if [[ -n "${STUDY_LRS:-}" ]]; then args+=(--study-lrs "$STUDY_LRS"); fi
if [[ -n "${STUDY_DEPTHS:-}" ]]; then args+=(--study-depths "$STUDY_DEPTHS"); fi
if [[ -n "${STUDY_METHODS:-}" ]]; then args+=(--study-methods "$STUDY_METHODS"); fi
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
if [[ -n "${RANK:-}" ]]; then args+=(--rank "$RANK"); fi
if [[ -n "${RANKS:-}" ]]; then args+=(--ranks "$RANKS"); fi
if [[ "${SKIP_EVAL:-0}" == 1 ]]; then args+=(--skip-eval); fi
if [[ -n "${CALIBRATION_JSONL:-}" ]]; then args+=(--calibration-jsonl "$CALIBRATION_JSONL"); fi
if [[ -n "${HELDOUT_JSONL:-}" ]]; then args+=(--heldout-jsonl "$HELDOUT_JSONL"); fi
if [[ -n "${CALIBRATION_SIZE:-}" ]]; then args+=(--calibration-size "$CALIBRATION_SIZE"); fi
if [[ -n "${HELDOUT_SIZE:-}" ]]; then args+=(--heldout-size "$HELDOUT_SIZE"); fi
if [[ -n "${CALIBRATION_BATCH_SIZE:-}" ]]; then args+=(--calibration-batch-size "$CALIBRATION_BATCH_SIZE"); fi
if [[ -n "${CALIBRATION_BACKEND:-}" ]]; then args+=(--calibration-backend "$CALIBRATION_BACKEND"); fi
if [[ -n "${HIDDEN_CACHE:-}" ]]; then args+=(--hidden-cache "$HIDDEN_CACHE"); fi
if [[ -n "${CALIBRATION_DEVICE:-}" ]]; then args+=(--calibration-device "$CALIBRATION_DEVICE"); fi
if [[ -n "${DEVICE:-}" ]]; then args+=(--device "$DEVICE"); fi
if [[ -n "${LOCO_LAYER_RESIDENCY:-}" ]]; then args+=(--loco-layer-residency "$LOCO_LAYER_RESIDENCY"); fi
if [[ -n "${LOCO_MEMORY_MODE:-}" ]]; then args+=(--loco-memory-mode "$LOCO_MEMORY_MODE"); fi
if [[ -n "${LOCO_EXPERT_CHUNK_SIZE:-}" ]]; then args+=(--loco-expert-chunk-size "$LOCO_EXPERT_CHUNK_SIZE"); fi
if [[ -n "${GPU_MEMORY_FRACTION:-}" ]]; then args+=(--gpu-memory-fraction "$GPU_MEMORY_FRACTION"); fi
if [[ "${LENGTH_BUCKETING:-1}" == 0 ]]; then args+=(--no-length-bucketing); fi
if [[ -n "${SVD_METHOD:-}" ]]; then args+=(--svd-method "$SVD_METHOD"); fi
if [[ -n "${SVD_OVERSAMPLE:-}" ]]; then args+=(--svd-oversample "$SVD_OVERSAMPLE"); fi
if [[ -n "${SVD_NITER:-}" ]]; then args+=(--svd-niter "$SVD_NITER"); fi
if [[ -n "${SVD_SEED:-}" ]]; then args+=(--svd-seed "$SVD_SEED"); fi
if [[ -n "${REFINE_ROW_CHUNK:-}" ]]; then args+=(--refine-row-chunk "$REFINE_ROW_CHUNK"); fi
if [[ -n "${REFINE_SWEEPS:-}" ]]; then args+=(--refine-sweeps "$REFINE_SWEEPS"); fi
if [[ -n "${REFINE_BLOCK:-}" ]]; then args+=(--refine-block "$REFINE_BLOCK"); fi
if [[ "${REFINE_ALL_BITS:-0}" == 1 ]]; then args+=(--refine-all-bits); fi
if [[ "${PROFILE:-0}" == 1 ]]; then args+=(--profile); fi

exec "$PYTHON" scripts/QJL/run_activation_bundle.py "${args[@]}" "$@"

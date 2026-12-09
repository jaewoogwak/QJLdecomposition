#!/usr/bin/env bash
set -o pipefail
cd /home/jaewoo/dev/QJLdecomposition
out=results/global_expert_alignment/olmoe_instruct_v2/evaluation/hellaswag_mmlu
mkdir -p "$out"
.venv/bin/python scripts/QJL/run_global_expert_alignment.py \
  --mode eval \
  --model-path /home/jaewoo/models/OLMoE-1B-7B-0125-Instruct \
  --layers all \
  --methods none,permutation,gpa256,gpafull \
  --ranks 256 \
  --workspace-gpu-gib 6 \
  --output-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --task hellaswag,mmlu \
  --eval-tag hellaswag_mmlu \
  --eval-batch-size 4 \
  --full-gpa-svd-driver gesvd \
  --full-gpa-expert-chunk-size 8 \
  --full-gpa-device cuda \
  --resume 2>&1 | tee -a "$out/workflow.log"
status=${PIPESTATUS[0]}
printf '\n[hellaswag,mmlu eval] exit_code=%s\n' "$status" | tee -a "$out/workflow.log"
exit "$status"

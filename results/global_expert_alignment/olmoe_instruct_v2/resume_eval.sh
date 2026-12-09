#!/usr/bin/env bash
set -o pipefail
cd /home/jaewoo/dev/QJLdecomposition
log=results/global_expert_alignment/olmoe_instruct_v2/eval_resume.log
.venv/bin/python scripts/QJL/run_global_expert_alignment.py \
  --mode eval \
  --model-path /home/jaewoo/models/OLMoE-1B-7B-0125-Instruct \
  --layers all \
  --methods none,permutation,gpa256,gpafull \
  --ranks 256 \
  --workspace-gpu-gib 6 \
  --heatmap-layers 0,8,15 \
  --exact-svd-check-layers 0 \
  --output-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --task arc_easy,arc_challenge \
  --eval-batch-size 16 \
  --full-gpa-svd-driver gesvd \
  --full-gpa-expert-chunk-size 8 \
  --full-gpa-device cuda \
  --resume 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}
printf '\n[eval resume] exit_code=%s\n' "$status" | tee -a "$log"
exit "$status"

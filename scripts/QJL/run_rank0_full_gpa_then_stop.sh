#!/usr/bin/env bash
# Run Case E rank-0 Full GPA, publish its small results, then stop this Vast instance.
set -Eeuo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check ) ]]; then
    echo "usage: $0 [--check]" >&2
    exit 2
fi

out=results/activation_bundle/casee_full_gpa_binary_r0
python="$repo_dir/.venv/bin/python"
vastai=/opt/instance-tools/bin/vastai
branch=base-bundling

[[ $(git branch --show-current) == "$branch" ]] || {
    echo "expected branch $branch" >&2; exit 1;
}
[[ -x "$python" && -x "$vastai" && -f /etc/environment ]] || {
    echo "Python, Vast CLI, or instance environment is unavailable" >&2; exit 1;
}
git diff --check
git ls-remote --exit-code origin "refs/heads/$branch" >/dev/null

# SSH noninteractive shells do not automatically load these Vast variables.
# Never print the API key or enable shell tracing.
source /etc/environment
[[ -n ${CONTAINER_ID:-} && -n ${CONTAINER_API_KEY:-} ]] || {
    echo "Vast instance credentials are unavailable" >&2; exit 1;
}
if ! "$vastai" show instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" \
        >/dev/null 2>&1; then
    echo "Vast read-only authentication check failed" >&2
    exit 1
fi

common=(
    --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat
    --output-dir "$out"
    --cache-dir "$out/calibration_cache"
    --gpa-cache-dir "$out/gpa_cache"
    --layers all --cases E --rank 0 --refine-sweeps 0
    --group-size 3 --pairing similarity --qjl-d-factor 2
    --alignment True --alignment-block-size 2048 --offline-gpa False
    --diagnostics minimal --spectrum-analysis none
    --gpa-solver legacy --gpa-svd-driver gesvdj --gpa-polar-backend svd
    --calibration-size 512 --heldout-size 128 --calibration-backend layerwise
)

if [[ ${1:-} == --check ]]; then
    echo "Preflight passed; experiment and instance stop were not started."
    exit 0
fi

mkdir -p "$out"
exec 9>"$out/.workflow.lock"
flock -n 9 || { echo "this experiment is already running" >&2; exit 1; }
export PYTHONUNBUFFERED=1

"$python" scripts/QJL/run_activation_bundle.py --mode calibrate "${common[@]}" --resume
"$python" scripts/QJL/run_activation_bundle.py --mode compress "${common[@]}" --resume
"$python" scripts/QJL/run_activation_bundle.py --mode eval "${common[@]}" \
    --case E --backend triton --task arc_easy,arc_challenge --eval-limit 0 --resume
"$python" scripts/QJL/run_activation_bundle.py --mode report "${common[@]}"

# A successful command exit alone is insufficient: verify every layer, the
# requested settings, both evaluation tasks, and zero residual storage.
"$python" - "$out" <<'PY'
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
checkpoint = out / "checkpoint"
manifest = json.loads((checkpoint / "manifest.json").read_text())
assert manifest["layers"] == list(range(24))
assert manifest["cases"] == ["E"] and manifest["ranks"] == [0]
assert manifest["group_size"] == 3 and manifest["qjl_d_factor"] == 2
assert manifest["alignment"] is True and manifest["alignment_block_size"] == 2048
assert manifest.get("offline_gpa", False) is False
assert manifest["refine_sweeps"] == 0 and manifest["diagnostics"] == "minimal"
assert manifest.get("gpa_solver", "legacy") == "legacy"
for layer in manifest["layers"]:
    assert (checkpoint / f"compression_layer_{layer}.json").is_file()
    assert (checkpoint / f"per_expert_layer_{layer}.csv").is_file()
    assert (checkpoint / f"base_E_r0_layer_{layer}.pt").is_file()
    assert (checkpoint / f"factor_E_r0_layer_{layer}.pt").is_file()
metrics = json.loads((out / "E/rank_0/eval_metrics.json").read_text())
assert metrics["case"] == "E" and metrics["rank"] == 0
assert metrics["task"] == "arc_easy,arc_challenge" and metrics["eval_limit"] == 0
assert {"arc_easy", "arc_challenge"} <= metrics["task_results"].keys()
assert math.isfinite(metrics["task_summary"]["avg"])
assert metrics["storage"]["lowrank_residual_bytes"] == 0
summary = json.loads((out / "summary.json").read_text())
assert any(row["case"] == "E" and row["rank"] == 0 for row in summary)
print("Validated all 24 checkpoint layers, rank-0 storage, and both evaluation tasks.")
PY

# The checkpoint tensors and calibration cache are intentionally excluded from
# Git. The format-compatible factor shards remain on the stopped instance.
result_files=(
    "$out/E/rank_0/eval_metrics.json" "$out/E/rank_0/lm_eval.txt"
    "$out/REPORT.md" "$out/analysis_summary.json"
    "$out/analysis_summary_by_projection.json" "$out/per_expert.csv"
    "$out/stage_profile.json" "$out/summary.csv" "$out/summary.json"
    "$out/checkpoint/manifest.json"
)
for ((layer=0; layer<24; layer++)); do
    result_files+=("$out/checkpoint/compression_layer_${layer}.json")
    result_files+=("$out/checkpoint/per_expert_layer_${layer}.csv")
done
for path in "${result_files[@]}"; do
    [[ -f "$path" ]] || { echo "missing result: $path" >&2; exit 1; }
done

git add -- rescode/qjl/activation_bundle_model.py \
    scripts/QJL/run_activation_bundle.py \
    scripts/QJL/run_rank0_full_gpa_then_stop.sh \
    tests/test_activation_bundle.py
git add -f -- "${result_files[@]}"
git diff --cached --check
if ! git diff --cached --quiet; then
    git commit -m "Run Case E rank-0 Full GPA binary merging"
fi
[[ -z $(git status --porcelain --untracked-files=no) ]] || {
    echo "tracked changes remain outside the published commit; instance stays running" >&2
    exit 1
}
git push origin "HEAD:$branch"
remote_head="$(git ls-remote origin "refs/heads/$branch" | cut -f1)"
[[ -n "$remote_head" && "$remote_head" == "$(git rev-parse HEAD)" ]] || {
    echo "remote commit verification failed; instance stays running" >&2
    exit 1
}

echo "Results pushed as $remote_head. Stopping Vast instance $CONTAINER_ID now."
"$vastai" stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"

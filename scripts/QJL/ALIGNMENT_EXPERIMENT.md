# Case E alignment experiments

Case E supports no alignment (--alignment False), existing block-wise GPA (--alignment True --alignment-block-size 128), and joint Butterfly alignment (--alignment butterfly --butterfly-depth 1 or 2).

Grouping is computed from the original binary sketches before alignment and remains fixed. Gate, Up, and Down fit their own rotations per group. Calibration and held-out covariance shards are reused without modification.

## Butterfly method

Each Butterfly has 11 stages of 2x2 Givens rotations at coordinate distances 1, 2, 4, ..., 1024. A 2048-dimensional Gate/Up transform has 11,264 FP32 angles. Down uses only pairs with both coordinates inside 1408 dimensions; it has 7,104 angles. Depth 2 composes two independently parameterized Butterflies. Every expert starts at identity; no expert is held fixed. FP32 Adam with zero weight decay jointly minimizes one minus mean pairwise row cosine. Defaults are 700 maximum steps, learning rate 0.01, CosineAnnealingLR, patience 50 steps, and cosine improvement tolerance 1e-5. Early stopping tracks tolerance-sized improvements; the saved angles are always those with the highest measured cosine, even if the patience threshold was not met at that step.

Only FP32 angles are checkpointed. Inference applies inverse stages in reverse order to each expert input. The same transformed input feeds the shared packed QJL base and BF16 rank factors. Calibration covariance is transformed for compression; held-out covariance is transformed only for reporting.

Per-layer alignment histories are written to checkpoint/alignment_history_layer_N.json. Records include step, loss, learning rate, current and best cosine, and cumulative alignment runtime. Compression and alignment progress bars are separate. Per-expert CSV includes before/after similarity, bit agreement, majority preservation, activation-aware bit preservation, orthogonality, norm and singular-value preservation, round-trip error, ordinary and activation-aware residual SVD energy, and original-coordinate output errors. Aggregate, profile, summary, and eval metrics retain their existing files. Checkpoint bytes count angle storage; GPU resident bytes additionally count cached trigonometric values.

## Layer 12 learning-rate study

This mode loads the original model and runs alignment only. It fixes the same similarity groups and Gaussian projection for all six depth/learning-rate configurations. Early stopping is disabled so all groups reach step 700. It needs no calibration cache and performs no compression or benchmark evaluation.

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode alignment-study \
      --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_lr_study_l12 \
      --layers 12 --group-size 3 --pairing similarity --qjl-d-factor 2 \
      --study-depths 1,2 --study-lrs 0.001,0.01,0.05 \
      --butterfly-steps 700 --resume

`study_manifest.json` records model identity, grouping/projection seeds, depths, rates, and optimizer settings. Each group has a resumable JSON file containing every step's loss, rate, cosine, and cumulative alignment runtime. `history.csv` combines all steps. `snapshots.csv` records matrix cosine, mean row cosine, bit agreement, majority-vote preservation, and runtime at steps 0, 50, 100, 200, 300, 500, and 700. `snapshot_summary.csv`, `summary.csv`, and `summary.json` aggregate the groups by configuration. `per_group_summary.csv` includes best step, best cosine, and total runtime. Repeated runs require `--resume` and matching settings.

## Three full Case E runs

Run these commands in the repository root. Keep the same model, cache, seeds, group size, D, rank, refinement, and tasks. Each output directory is independent. If the cache is missing, the first sweep prepares deterministic WikiText calibration and held-out texts, then collects covariance shards. Subsequent sweeps reuse the compatible cache. For an exact comparison with an earlier experiment, copy its original cache and source JSONL files to the same paths before running.

### Baseline: no alignment

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode sweep --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_ablation/baseline \
      --cache-dir results/activation_bundle/shared_cache_v2 \
      --layers all --cases E --group-size 3 --pairing similarity \
      --qjl-d-factor 2 --rank 256 --svd-method exact \
      --alignment False --backend triton \
      --task arc_easy,arc_challenge,hellaswag,winogrande \
      --eval-batch-size 1 --eval-limit 0 --resume --profile

### Joint Butterfly depth 1

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode sweep --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_ablation/depth1 \
      --cache-dir results/activation_bundle/shared_cache_v2 \
      --layers all --cases E --group-size 3 --pairing similarity \
      --qjl-d-factor 2 --rank 256 --svd-method exact \
      --alignment butterfly --butterfly-depth 1 \
      --butterfly-steps 700 --butterfly-lr 0.01 --backend triton \
      --task arc_easy,arc_challenge,hellaswag,winogrande \
      --eval-batch-size 1 --eval-limit 0 --resume --profile

### Joint Butterfly depth 2

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode sweep --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_ablation/depth2 \
      --cache-dir results/activation_bundle/shared_cache_v2 \
      --layers all --cases E --group-size 3 --pairing similarity \
      --qjl-d-factor 2 --rank 256 --svd-method exact \
      --alignment butterfly --butterfly-depth 2 \
      --butterfly-steps 700 --butterfly-lr 0.01 --backend triton \
      --task arc_easy,arc_challenge,hellaswag,winogrande \
      --eval-batch-size 1 --eval-limit 0 --resume --profile

Mode sweep runs calibration if needed, compression, evaluation, and report generation. To compress without evaluation, add --skip-eval. For eval-only, use --mode eval --case E --rank 256 with the same checkpoint/output directories and matching alignment flags. `--butterfly-patience`, `--butterfly-improvement-tol`, and `--no-butterfly-early-stopping` adjust training. `--resume` checks these settings in the manifest, along with depth, steps, and learning rate.

## Faster Butterfly optimizers and convergence comparison

The default `--butterfly-optimizer adam` now stacks the experts, normalizes all rows once, applies precomputed disjoint Givens pairs as batched GPU operations, and computes mean pairwise row cosine from normalized Frobenius products. It keeps the same FP32 Adam, cosine scheduler, identity initialization, patience, and best-angle restoration. The historical per-expert Adam implementation remains available only in `alignment-compare` as `legacy-adam`; it is not used for new full compression. The analytic `--butterfly-optimizer coordinate` updates every expert and every stage sequentially. Each stage's disjoint column pairs are optimized in parallel with `atan2(beta, alpha)`. One sweep covers all experts and stages. The default coordinate budget is 50 sweeps with tolerance 1e-5. It uses no gradient, learning rate, or optimizer state. Both optimizers store the same FP32 angle checkpoint format.

### Alignment-only comparison on layer 12

This command runs historical Adam and batched Adam for 700 steps each at learning rate 0.01, plus coordinate ascent for up to 50 sweeps, at both depths. It uses the original Case E similarity grouping and Gaussian projection. It does not access the calibration cache, compress weights, or evaluate benchmarks.

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode alignment-compare \
      --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_optimizer_compare_l12 \
      --layers 12 --group-size 3 --pairing similarity --qjl-d-factor 2 \
      --study-methods legacy-adam,adam,coordinate \
      --study-depths 1,2 --study-lrs 0.01 \
      --butterfly-steps 700 --butterfly-max-sweeps 50 \
      --butterfly-sweep-tol 1e-5 --profile --resume

`comparison_manifest.json` checks the model, seeds, groups, methods, and budgets before resume. Each group's JSON contains its convergence history, checkpoint-step similarity and bit metrics, best step and cosine, runtime, peak GPU allocation, a sampled orthogonality round-trip error, and full-weight round-trip error. `history.csv`, `snapshots.csv`, `per_group_summary.csv`, `snapshot_summary.csv`, `summary.csv`, and `summary.json` aggregate these values. `cosine_vs_runtime.png` and `agreement_vs_runtime.png` compare the runtime-convergence curves. The orthogonality error uses 16 deterministic random probe rows per expert; the Butterfly construction is exactly orthogonal in real arithmetic.

### Full Case E compression and evaluation

Keep the same cache, seeds, rank, and evaluation batch size for both commands. Use separate output directories because optimizer configuration is part of the checkpoint manifest. Both commands run alignment, bundling, activation-aware residual SVD, bit refinement, residual re-optimization, and evaluation.

**Batched Adam:**

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode sweep --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_adam_d1 \
      --cache-dir results/activation_bundle/shared_cache_v2 \
      --layers all --cases E --group-size 3 --pairing similarity \
      --qjl-d-factor 2 --rank 256 --svd-method exact \
      --alignment butterfly --butterfly-depth 1 --butterfly-optimizer adam \
      --butterfly-steps 700 --butterfly-lr 0.01 \
      --backend triton --task arc_easy,arc_challenge,hellaswag,winogrande \
      --eval-batch-size 1 --eval-limit 0 --resume --profile

**Coordinate ascent:**

    .venv/bin/python scripts/QJL/run_activation_bundle.py \
      --mode sweep --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
      --output-dir results/activation_bundle/butterfly_coordinate_d1 \
      --cache-dir results/activation_bundle/shared_cache_v2 \
      --layers all --cases E --group-size 3 --pairing similarity \
      --qjl-d-factor 2 --rank 256 --svd-method exact \
      --alignment butterfly --butterfly-depth 1 --butterfly-optimizer coordinate \
      --butterfly-max-sweeps 50 --butterfly-sweep-tol 1e-5 \
      --backend triton --task arc_easy,arc_challenge,hellaswag,winogrande \
      --eval-batch-size 1 --eval-limit 0 --resume --profile

Change `--butterfly-depth 1` to `2` and use new output directories for depth 2. `--profile` records Butterfly forward, loss, backward, optimizer or coordinate update, alignment diagnostics, covariance transformation, activation-aware residual SVD, bit refinement, residual re-optimization, total alignment, and total compression times in `checkpoint/compression_layer_N.json`. CUDA events time the optimizer phases; expensive phase-boundary synchronization is enabled only for compression profiling.

### Shape-matched synthetic timing check

On the server's NVIDIA RTX PRO 5000 Blackwell, `scripts/QJL/benchmark_butterfly_optimizers.py` used three random FP32 matrices. Reported fit-loop wall times start after one-time row normalization and optimizer setup. They exclude model loading, grouping, diagnostics, and Case E compression. The coordinate and Adam budgets differ, so their times are not an equal-quality speedup claim.

| Shape / depth | Historical Adam, 700 steps | Batched Adam, 700 steps | Batched speedup | Coordinate, 50 sweeps |
|---|---:|---:|---:|---:|
| Gate/Up 1408×2048, depth 1 | 21.87 s | 7.72 s | 2.83× | 0.77 s |
| Gate/Up 1408×2048, depth 2 | 38.09 s | 15.28 s | 2.49× | 1.37 s |
| Down 2048×1408, depth 1 | 21.51 s | 8.64 s | 2.49× | 0.71 s |

For depth 1, the historical and batched Adam best cosine values were 0.11582839 and 0.11582843; for depth 2, 0.17171013 and 0.17171028. These are synthetic checks of mathematical parity. `torch.compile` was not used; batched Givens operations and the Frobenius reduction were faster without compilation overhead in this run. No full-model speedup or benchmark accuracy is claimed from these measurements.

## Validation

Run .venv/bin/python -m pytest -q tests/test_activation_butterfly.py tests/test_activation_alignment.py tests/test_activation_bundle.py. Tests cover 2048/1408 dimensions, identity, depth 1/2, orthogonality and round-trip, joint cosine improvement, covariance/output equivalence, checkpoint reload, eval-only smoke, Reference/Triton parity, and existing GPA/no-alignment behavior. Full benchmark is not part of the tests.

Validation on the server GPU: 48 focused tests passed, including scheduler, patience, best-angle restoration, batched objective parity, coordinate monotonicity, truncated Down, checkpoint reload, and comparison resume. The full tests directory completed with 202 passed, 20 subtests passed, and one pre-existing tensor-to-scalar warning. No full Case E sweep, layer-12 comparison, or benchmark accuracy was produced during implementation.

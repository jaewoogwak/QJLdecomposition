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

At the earlier Butterfly implementation stage, server validation passed 48 focused tests and the full tests directory completed with 202 passed and 20 subtests passed. The later Case E GPA optimization and full-model result are reported below.

## Case E compression runtime optimization

`--diagnostics full` preserves the original detailed spectrum and alignment
records. `--diagnostics minimal` keeps before/after cosine similarity, bit
agreement, residual norm, activation-aware SVD energy at reported ranks,
calibration loss, held-out loss and final weight error. It skips ordinary
residual SVD, FP32-vs-stored rotation diagnostics and the spectrum NPZ. The
compression algorithm, exact residual SVD, 20-iteration GPA cap, refinement
acceptance and rollback, and saved Case E tensors are unchanged. For `--cases
E`, the runner also omits Case A voting/scaling and A/B/D checkpoint shards;
the activation-aware B base and D factors are still computed internally for
Case E. All-case ablation keeps its existing A-E files and records.

The refinement path fuses the exact single-bit candidate test and
conflict-only mask in Triton over a row batch. Batched matrix multiplication
computes the exact within-block cross terms and updates the residual geometry;
the same block-wise acceptance and group rollback conditions apply. Blocks
other than 32 use the existing reference implementation. FP32 GPA uses the
exact CUDA Jacobi SVD driver (`gesvdj`), batched matrix multiplication, and
the equivalent norm-preserving form of its convergence loss. The maximum 20
iterations and tolerance are unchanged. GPU stage timing uses CUDA events and
one final synchronization per layer. `stage_profile.json` separates exclusive
stage time from inclusive parent timers, and checkpoint I/O is measured
separately.

The default `full` mode omits a diagnostics key from the manifest, so existing
full-diagnostics checkpoints remain compatible. `minimal` writes a distinct
manifest setting and must use its own checkpoint directory. E-only resume
checks only the E base/factor shards, per-expert CSV, compression profile, and
the spectrum NPZ in `full` mode. Old extra A/B/D shards may remain in an
existing directory; new E-only runs do not create them.

### Full-model compression and ARC evaluation

The shared cache must already contain compatible calibration and held-out
covariance shards. Use a fresh output directory for this run. The evaluation
batch size remains 16.

```bash
cd /home/jaewoo/QJLdecomposition
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode compress \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --cache-dir results/activation_bundle/shared_cache_v2 \
  --output-dir results/activation_bundle/casee_gpa256_rawbase \
  --layers all --cases E --group-size 3 --pairing similarity \
  --qjl-d-factor 2 --rank 256 --svd-method exact \
  --alignment True --alignment-block-size 256 \
  --refine-sweeps 1 --refine-block 32 --refine-row-chunk 256 \
  --diagnostics minimal --profile --resume

.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode eval --case E --rank 256 \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --checkpoint-dir results/activation_bundle/casee_gpa256_rawbase/checkpoint \
  --output-dir results/activation_bundle/casee_gpa256_rawbase \
  --alignment True --alignment-block-size 256 \
  --backend triton --task arc_easy,arc_challenge \
  --eval-batch-size 16 --eval-limit 0 --resume

.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode report \
  --output-dir results/activation_bundle/casee_gpa256_rawbase \
  --checkpoint-dir results/activation_bundle/casee_gpa256_rawbase/checkpoint \
  --cache-dir results/activation_bundle/shared_cache_v2
```

### Layer 12 benchmark

The reproducible benchmark script loads the same model and covariance cache,
compresses Gate/Up/Down with K=3, D=2n, exact rank-256 residual SVD and GPA
block size 256, then saves Case E tensors and selected metrics. Run its
`--diagnostics full` and `minimal` settings in separate directories. Use
`scripts/QJL/compare_casee_benchmarks.py` to compare effective weights and
metrics. The benchmark script itself performs no full-model compression or
ARC evaluation; a subsequent full run is reported below.

NVIDIA RTX PRO 5000 Blackwell, Qwen1.5-MoE-A2.7B-Chat, layer 12 only:

| Measurement | Original full diagnostics | Optimized minimal, first run | Optimized minimal, cached kernels |
|---|---:|---:|---:|
| Compression time, s | 289.82 | 277.59 | 211.18 |
| Speedup over original | 1.00× | 1.04× | 1.37× |
| Bit refinement time, s | 54.39 | 77.31 | 13.86 |
| GPA alignment time, s | 148.59 | 149.27 | 147.49 |
| Peak GPU allocation, GB | 30.761 | 30.736 | 30.736 |
| Mean row cosine after alignment | 0.308578 | 0.308578 | 0.308578 |
| Mean pairwise bit agreement after alignment | 0.599901 | 0.599901 | 0.599901 |
| Mean accepted flips per group | 465382.6 | 465382.6 | 465382.6 |
| Mean calibration activation loss | 0.1301715 | 0.1301715 | 0.1301715 |
| Mean held-out activation loss | 0.1972188 | 0.1972188 | 0.1972188 |
| Maximum effective-weight relative difference vs original | — | 0 | 0 |

The first optimized run included compilation of the Down refinement kernel;
the Gate/Up kernel had already been compiled by the synthetic shape benchmark.
Thus the “first run” column is **partly warm**, and its time is not a clean
end-to-end cold-start estimate. Cached-kernel timing is a separate process
using the same Triton cache. The original benchmark and optimized benchmarks
each loaded the model and calibration cache before starting their compression
timers; checkpoint writes were excluded from those timer values. The full
runner separately records checkpoint I/O. All three runs used profiling.

Across 180 expert-projection records, max absolute differences in cosine,
bit agreement, accepted flips, calibration/held-out activation loss, and
weight relative error were zero. The candidate-flip count differed by at
most one on a near-zero FP32 decision; no accepted flip, stored tensor, or
effective weight changed. Reloaded experts 0, 20 and 40 gave identical
Reference and Triton BF16 outputs on random inputs. A subsequent full-model
ARC evaluation is reported below.

Reproduce the benchmark and comparison with:

```bash
.venv/bin/python scripts/QJL/benchmark_casee_compression.py \
  --layer 12 --diagnostics minimal --profile \
  --output-dir results/activation_bundle/casee_opt_benchmark/reproduce
.venv/bin/python scripts/QJL/compare_casee_benchmarks.py \
  results/activation_bundle/casee_opt_benchmark/baseline_layer12 \
  results/activation_bundle/casee_opt_benchmark/reproduce \
  --output results/activation_bundle/casee_opt_benchmark/reproduce_comparison.json
.venv/bin/python scripts/QJL/check_casee_checkpoint.py \
  results/activation_bundle/casee_opt_benchmark/reproduce
```

The comparison command needs the separately captured baseline directory; the
benchmark script itself always uses the currently checked-out implementation.

### Completed 24-layer Case E run

The server run at `results/activation_bundle/casee_gpa256_optimized` completed
all 24 layers and 4,320 routed expert projections with `--diagnostics minimal`.
It used similarity groups of three, D=2n, exact rank-256 residual SVD,
block-wise GPA size 256, and Triton evaluation with batch size **32** and
`--eval-limit 0`. Its measured results are:

| Task | Accuracy | acc_norm |
|---|---:|---:|
| ARC-Easy | 0.660354 | 0.633418 |
| ARC-Challenge | 0.354949 | 0.384812 |
| Mean | 0.507651 | 0.509115 |

Compression across the 24 layers took 5,081.9 seconds. The routed-weight
checkpoint measured 11,483,611,600 bytes (7.375 effective BPW), a 53.9%
reduction against BF16 routed weights. The estimated complete model
checkpoint is 15,201,590,784 bytes, a 46.9% reduction against the original
complete model checkpoint. The run's `per_expert.csv`, aggregate analysis
JSON, per-layer profiles, summary and evaluation metrics are committed under
that results directory. The 11.5 GB packed checkpoint tensor shards and
calibration covariance cache remain on the server and are excluded from Git.
After this optimization, the complete `tests` suite passed: 210 tests and
20 subtests, with one tensor-to-scalar warning.

### Case E raw-base scale convention

The current Case E implementation reconstructs `diag(a_i) H_g G^T` and fits
`a_i` against this raw base. The former convention used
`diag(a_i) sqrt(pi/2)/D H_g G^T`. For a fixed shared sketch, the expected
scale relation is `a_new = sqrt(pi/2)/D * a_old`. Bit importance still uses
the original weight row L2 norm. Grouping, alignment, bundling, residual SVD,
bit-refinement decisions and rollback are unchanged; A–D and other QJL
implementations still use the corrected QJL kernel by default.

New Case E manifests and base/factor shards record
`case_e_scale_convention=raw-sign-projection-v1`. Eval rejects the old Case E
manifest and loading rejects old E shards, preventing the two scale meanings
from being mixed. Use the new `casee_gpa256_rawbase` output directory in the
commands above. The existing `casee_gpa256_optimized` run and benchmark data
in this repository remain measurements of the **old** convention. Calibration
covariance shards contain no Case E row scales and remain reusable.

Validation on the server: the full test suite passed 216 tests and 20
subtests; the final added Case E convention tests passed 7/7. A fixed tiny
aligned Case E run before and after the change had maximum row-scale relation
error `7.45e-9`, shared-base difference `5.96e-8`, and identical BF16 final
output, packed sketch, BF16 residual factors, and rotations. In an A–E tiny
ablation, A/B sketches and scales and C/D factors were exactly unchanged.
No full-model recompression or evaluation was run for this convention change.

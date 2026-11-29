# Case E: block-wise row-normalized GPA alignment

Alignment is opt-in; original grouping is computed before alignment with the
same seeds. Each projection/group independently fits block diagonal orthogonal
rotations using normalized rows, up to 10 iterations (loss tolerance 1e-6).
The first expert is the identity anchor. Weight and calibration/held-out
covariances are transformed together; base, refinement and residual factors
are all fitted in the aligned coordinates. At inference the input is rotated
before both terms, and gate/up sharing is disabled when either is rotated.
Rotations are stored in FP32 (not BF16), counted in checkpoint and resident
memory; finite precision input casting and quantization remain lossy.

Example (use the same calibration cache and seeds as the baseline):

```bash
OUTPUT_DIR=results/activation_bundle/d2n_k3_r256_align128 \
CACHE_DIR=results/activation_bundle/shared_cache_v2 \
GROUP_SIZE=3 PAIRING=similarity QJL_D_FACTOR=2 CASES=E RANK=256 \
TASKS=arc_easy,arc_challenge,hellaswag,winogrande EVAL_BATCH_SIZE=1 \
PROFILE=1 bash scripts/QJL/run_activation_bundle_sweep.sh \
  --alignment True --alignment_block_size 128
```

For the control use a separate OUTPUT_DIR and --alignment False; keep the
same cache, seeds, rank, tasks, backend and grouping. The tracked prior rank
sweep manifest uses similarity grouping, not random. For eval-only use the
same checkpoint/output directory with MODE=eval and --case E plus the
matching alignment flags. The manifest prevents incompatible resume.

Inspect per_expert.csv, analysis_summary.json, analysis_summary_by_projection.json,
summary.csv and stage_profile.json. Alignment metrics include matrix and row
cosine (including per-group row quantiles), pairwise bit agreement, unanimous
and conflicting ratios, majority-vote preservation before/after, GPA
loss/iterations, orthogonality and reconstruction
error, time. Existing E metrics include bit preservation, flips, residual norm,
activation-weighted spectrum retention, held-out relative L2, benchmark accuracy.
Alignment bytes and BPW are reported explicitly. Reported row quantiles in
aggregate files are averages of group quantiles, not pooled quantiles.

Run model-free tests with `python -m pytest tests/test_activation_alignment.py tests/test_activation_bundle.py -q`.
Full benchmark requires the original model and GPU environment.

# Case E with Weight LoCO

The `loco` branch starts at QJLdecomposition `base-bundling` commit
`4636c0c`. Case E keeps the existing per-projection, original-weight
similarity grouping and the projection, pairing and bundle seeds. Qwen uses
24 layers, 60 routed experts and 20 groups of three. The routed Top-k,
router weights and shared expert stay on the native model path.

The Weight LoCO solver is vendored from RotationCompressor commit
`13d497f742100547b026f243b7f4dd9ea8abf3d4`. The port retains the FP32
row normalization, fixed first expert, reduced Cayley solves, Adam updates,
centroid updates, convergence and rollback. It includes only the support
used by the Weight solver, including CUDA memory planning. QJL tracks peak
GPU allocation across the layer. The repositories have the same MIT notice.
[Upstream Weight LoCO source](https://github.com/jaewoogwak/RotationCompressor/blob/13d497f742100547b026f243b7f4dd9ea8abf3d4/rotation_compressor/loco_gpa.py)

## Run a rank sweep

Run the following from the root of the `loco` checkout with the repository's
Python environment. It uses the default, pinned Qwen1.5-MoE-A2.7B-Chat
snapshot and the existing WikiText-103 calibration pipeline. Compatible
covariance caches can be supplied via `--cache-dir`. Their model revision,
layer coverage and dataset fingerprints must match. JSONL files can also be
supplied with `--calibration-jsonl` and `--heldout-jsonl`.

```bash
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode sweep --cases E --layers all --group-size 3 --pairing similarity \
  --qjl-d-factor 2.0 --alignment loco --rotation-rank 256 --ranks 0,64,128,256 \
  --calibration-size 512 --heldout-size 128 --calibration-batch-size 8 --max-length 512 \
  --projection-seed 0 --pairing-seed 0 --bundle-seed 0 --ridge 1e-4 \
  --loco-outer-iters 40 --loco-inner-steps 25 --loco-lr 0.01 --loco-tol 1e-5 \
  --loco-init random --loco-centroid-init anchor --loco-seed 42 --loco-factor-dtype bfloat16 \
  --svd-method exact --refine-sweeps 1 --refine-block 32 \
  --task arc_easy,arc_challenge --eval-batch-size 16 --backend triton \
  --cache-dir results/activation_bundle/shared_cache \
  --loco-cache-dir results/activation_bundle/shared_cache/loco_rotations \
  --output-dir results/activation_bundle/loco_k3_q256 --resume
```

For other rotation ranks, change both `--rotation-rank` and the output
directory. The rank-0 control uses `--alignment loco --rotation-rank 0`
and `--output-dir results/activation_bundle/loco_k3_q0`. It runs the
same Case E compression, including rank-specific refinement, and writes
the same inference shards as `--alignment false`. It records the additional
LoCO comparison metrics and uses the same held-out probe cache.

To compare against that control without evaluating again:

```bash
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode report --output-dir results/activation_bundle/loco_k3_q256 \
  --loco-baseline-dir results/activation_bundle/loco_k3_q0
```

To evaluate a saved checkpoint independently, omit the LoCO flags and
the runner restores and validates them from the checkpoint manifest.

```bash
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode eval --case E --rank 128 \
  --checkpoint-dir results/activation_bundle/loco_k3_q256/checkpoint \
  --output-dir results/activation_bundle/loco_k3_q256 \
  --task arc_easy,arc_challenge --eval-batch-size 16 --backend triton --resume
```

## Artifacts and measurements

- Per group and projection, LoCO stores only BF16 `U,V` factors for the
  non-anchor experts. Each factor has shape `input_width × (rotation_rank/2)`
  for supported widths. The rank is capped at the largest valid even rank
  for smaller widths. Quantized factors drive aligned weights, calibration
  and held-out covariance transforms, bit refinement and inference.
- All residual ranks in a sweep share the same LoCO fit, factor serialization,
  transformed geometry, initial bundle and initial SVD. Lower ranks slice
  the initial BF16 factors. After refinement and scale fitting, each rank
  gets its own residual reoptimization and loss acceptance check. The
  initial solver cache keys include the model identity, layer, projection,
  ordered group, solver settings, rank, dtype and upstream revision.
- Held-out projection errors use each expert's original routed input
  covariance. Held-out SwiGLU errors compare original and compressed FFNs
  on up to 128 valid routed hidden inputs per expert. The probes are collected
  alongside fresh held-out covariance or in a held-out-only replay for a
  compatible older cache. Their fingerprint tracks the calibration manifest.
- `per_expert.csv`, `loco_by_group.csv`, `loco_by_layer.csv` and the existing
  analysis summaries separate the binary base and final reconstruction.
  `alignment_history_layer_*.json` holds per-group objective traces.
  `spectrum_layer_*.npz` holds ordinary and regularized activation-weighted
  residual singular values. Retention uses residual energy as its denominator.
  Normalized tails are squared residual tail energy divided by original weight
  or routed activation energy. `loco_vs_identity.csv` averages paired expert
  rows only after validating the control configuration and group assignments.
- Effective routed BPW is eight times the actual size of the inference
  manifest and the selected packed base, residual and shared rotation shards,
  divided by the number of represented routed weight parameters. This counts
  the shared rotation shard once per evaluated variant and includes container
  metadata. Calibration, optimizer cache, spectra and runtime reduced Cayley
  solve buffers are outside the checkpoint total. Use the measured BPW in
  `summary.csv` when comparing accuracy across rotation and residual budgets.

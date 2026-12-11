# QJLdecomposition

Standalone Git repository for QJL-based compression experiments on
`Qwen/Qwen1.5-MoE-A2.7B-Chat`; the activation bundle pipeline also supports
both `allenai/OLMoE-1B-7B-0125` variants. The main implementation supports a packed
2-bit codebook Base or a sign/exponent Base with a row-wise mantissa, plus a
packed QJL residual for every routed expert's Gate, Up, and Down projections.

This repository starts from the source tree of
[`jaewoogwak/ResCode`](https://github.com/jaewoogwak/ResCode),
`feature/codebook-base-qjl` at commit `2c0f706d4a3e76d32a62f561ad58b22b289c69ff`.
It has its own Git history and no ResCode Git remote or submodule. The Python
package remains named `rescode` so the experiment's imports continue to work.
The earlier ResCode project documentation is preserved in
[`README.rescode.md`](README.rescode.md).

## Environment

On Linux x86_64 with an NVIDIA GPU:

```bash
bash setup.sh
source .venv/bin/activate
```

`setup.sh` installs the pinned packages from `requirements-rescode.lock`, checks
CUDA, and downloads the pinned Qwen model revision to
`/home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat`. Re-running setup reuses the
downloaded files. Set `RESCODE_ENV_DIR` to change the environment location or
`QWEN_MODEL_PATH` to change the model destination; pass that destination to
`--model-path` when running experiments.

## Compress and evaluate

For the exponent/mantissa Base with QJL dimension four times the input width:

```bash
.venv/bin/python scripts/QJL/run_codebook_base.py \
  --mode compress --base-method exponent-mantissa \
  --layers all --qjl-d-factor 4 \
  --output-dir results/local_4d/full --skip-eval

.venv/bin/python scripts/QJL/run_codebook_base.py \
  --mode eval \
  --checkpoint results/local_4d/full/compact_qjl_state.pt \
  --output-dir results/local_4d/full/eval_8tasks \
  --backend triton \
  --task winogrande,arc_easy,arc_challenge,boolq,hellaswag,mmlu,openbookqa,rte \
  --eval-limit 0 --eval-batch-size 16
```

Use `--base-method codebook` for the 2-bit codebook Base. See
`scripts/QJL/run_codebook_base.py --help` for other options. Generated `.pt`
checkpoints are ignored by Git; the committed result files contain diagnostics
and evaluation metrics.

## Pairwise residual bundling (`bundle` branch)

The new experiment retains the exponent-mantissa Base and row norm for each
routed expert while sharing one packed residual sketch between two experts in
the same layer and projection. Pairing can be seeded random or exact maximum
weight matching on binary Hamming agreement. Compression does not fit scales
or use activation data.

The existing D=2n checkpoints can be evaluated separately with an explicit
checkpoint path for each method:

```bash
bash scripts/QJL/run_residual_bundle_sweep.sh --mode eval \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --bundle-method majority --pairing similarity --qjl-d-factor 2 \
  --checkpoint results/qjl_residual_bundle/d2n_similarity/majority_d2n_similarity/compact_qjl_state.pt \
  --output-dir results/qjl_residual_bundle/d2n_similarity/majority_d2n_similarity \
  --eval-batch-size 1

bash scripts/QJL/run_residual_bundle_sweep.sh --mode eval \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --bundle-method magnitude-aware --pairing similarity --qjl-d-factor 2 \
  --checkpoint results/qjl_residual_bundle/d2n_similarity/magnitude-aware_d2n_similarity/compact_qjl_state.pt \
  --output-dir results/qjl_residual_bundle/d2n_similarity/magnitude-aware_d2n_similarity \
  --eval-batch-size 1
```

Use `--mode compress` for compression only or `--mode both` to compress and
evaluate one configuration. Single-configuration calls require an explicit
`--checkpoint`. For the complete six-configuration sweep:

```bash
bash scripts/QJL/run_residual_bundle_sweep.sh --all --mode both \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --output-dir results/qjl_residual_bundle/sweep
```

`--task arc_easy,arc_challenge` limits evaluation to named tasks; the default
is winogrande, arc_easy, arc_challenge, boolq, hellaswag, mmlu, openbookqa,
and rte. `--eval-limit 0` evaluates all questions. The script also supports
`--bundle-method none`, `--pairing random`, and independent projection,
pairing, and bundle seeds. To run the six standard bit-budget configurations,
use `--all` as shown above. `--mode eval` always uses the specified checkpoint
and checks that its saved method, pairing, and D factor match the options.
The new evaluator defaults to batch size 1 because full eight-task evaluation
at batch size 16 exhausted the 48 GB RTX PRO 5000 GPU during FP32 logits
allocation. Use `--eval-batch-size` to override.

The checkpoint stores `layers[layer].pairs[projection]`, expert-specific
`base` and `norms`, and `layers[layer].sketches[projection][pair_id]` once per
pair. Expert records refer to a sketch ID; loading places each pair's sketch
in one GPU allocation shared by both expert modules. The Gaussian projection
is regenerated from its seed. `storage.json` and `metrics.json` report actual
checkpoint bytes, unique sketch bytes, Base, norms, metadata, GPU resident
bytes, bits per routed weight, and compression against routed BF16 weights.
`accuracy.json` contains evaluation task results.

Independent diagnostics run separately:

```bash
.venv/bin/python scripts/QJL/analyze_residual_bundle.py \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --checkpoint results/qjl_residual_bundle/d2n_similarity/majority_d2n_similarity/compact_qjl_state.pt \
  --output-dir results/qjl_residual_bundle/d2n_similarity/majority_d2n_similarity/analysis
```

This writes expert, pair, projection, and layer CSV files plus aggregate JSON.
It uses seeded synthetic inputs by default. `--activation-path` accepts a
torch file containing `layer -> projection -> expert -> routed input tensor`.
The analysis compares individual QJL, majority, and magnitude-aware on the
same inputs, and uses the checkpoint's actual pair map and shared sketches.

Run `uv pip install --python .venv/bin/python pytest` to install the test runner
into `.venv`. Validation on the remote
RTX PRO 5000 Blackwell: `.venv/bin/python -m pytest
tests/test_residual_bundle.py -q` yielded **8 passed** and the existing
`tests/test_exponent_mantissa_base_qjl.py` yielded **4 passed**. The local CPU
run yielded **7 passed, 1 skipped** (Triton requires CUDA). A real Qwen layer 0
smoke run completed compression, checkpoint reload, one `arc_easy` question,
and independent analysis of one saved pair. Full-model accuracy is reported
only after the separate evaluation jobs finish.

## Individual QJL residual scale ablation

The existing Individual QJL checkpoint can be evaluated with a uniform
residual scale without recompression. The evaluator loads the checkpoint
afresh, multiplies the routed experts' Gate, Up, and Down residual row norms
by `--residual-scale`, and leaves the Exponent-Mantissa Base, sketches,
projection matrix, and router unchanged. A scale of `0` evaluates Base only;
`1` reproduces the original Individual QJL model.

```bash
.venv/bin/python scripts/QJL/run_codebook_base.py \
  --mode eval \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --checkpoint results/qjl_exponent_mantissa_base_2d/rerun/compact_qjl_state.pt \
  --output-dir results/qjl_residual_alpha_sweep/d2n/alpha_0.5 \
  --backend triton --task arc_easy,arc_challenge \
  --eval-batch-size 64 --eval-limit 0 --residual-scale 0.5
```

Run all five scales with a fresh checkpoint load for each evaluation:

```bash
bash scripts/QJL/run_residual_alpha_sweep.sh
```

The sweep defaults to `0.0,0.25,0.50,0.75,1.0`, D=2n Individual QJL,
zero-shot ARC Easy and Challenge, batch size 64, and full evaluation.
`MODEL_PATH`, `CHECKPOINT`, `ALPHAS`, `TASKS`, `EVAL_BATCH_SIZE`, `EVAL_LIMIT`,
and `OUTPUT_DIR` override the corresponding defaults. Set `TASKS` to
`winogrande,arc_easy,arc_challenge,boolq,hellaswag,mmlu,openbookqa,rte` for
the original eight-task set. Each `alpha_{value}` directory stores the
evaluator's accuracy and metrics plus an `eval.log`; `summary.csv` and
`summary.json` in the sweep output directory contain task accuracy,
normalized accuracy, mean accuracy, and evaluation time.

On the remote RTX PRO 5000, `pytest tests/test_residual_alpha.py
tests/test_exponent_mantissa_base_qjl.py -q` passed **7 tests**, including
Reference/Triton and fused Gate/Up checks. A smoke sweep with one question
per ARC task completed all five scales and wrote both summary files under
`results/qjl_residual_alpha_sweep/smoke_d2n/`. The original checkpoint's
SHA-256 remained unchanged. The full zero-shot ARC Easy and Challenge sweep
completed at batch size 64, with the same D=2n Individual checkpoint loaded
separately for each scale:

| α | ARC Easy acc | ARC Challenge acc | Mean acc | Mean acc_norm |
|---:|---:|---:|---:|---:|
| 0.00 | 0.7045 | 0.4036 | 0.5541 | 0.5485 |
| 0.25 | 0.6995 | 0.4027 | 0.5511 | 0.5499 |
| 0.50 | 0.6869 | 0.3831 | 0.5350 | 0.5381 |
| 0.75 | 0.6734 | 0.3695 | 0.5214 | 0.5252 |
| 1.00 | 0.6494 | 0.3635 | 0.5064 | 0.5102 |

Per-task normalized accuracy, evaluation time, and full-precision values
are in `results/qjl_residual_alpha_sweep/d2n/summary.csv` and `summary.json`.

## Pairwise QJL Base + low-rank residual (`base-bundling` branch)

This experiment pairs all 60 routed experts independently for Gate, Up, and
Down in each selected layer. Maximum-weight Hamming matching chooses 30
disjoint pairs per projection. A seeded majority vote produces one packed
sketch per pair, while FP32 row norms remain expert-specific. The effective
QJL Base uses the stored shared sketch; the FP32 SVD residual is computed
from the original weight minus that Base. Rank factors are saved as BF16.

Run all 24 layers and full zero-shot ARC Easy/Challenge evaluation:

```bash
bash scripts/QJL/run_base_bundling.sh
```

The script supports `MODEL_PATH`, `QJL_D_FACTOR`, `RANK`, `TASKS`,
`EVAL_BATCH_SIZE`, `EVAL_LIMIT`, `LAYERS`, `OUTPUT_DIR`, and `EVAL_VARIANTS`.
Defaults are D=2n, rank 512, batch 16, full ARC, and evaluation variants
`original,base-only,base-plus-lowrank`. Set `TASKS` to
`winogrande,arc_easy,arc_challenge,boolq,hellaswag,mmlu,openbookqa,rte`
for all eight benchmarks. Compression and evaluation can also be run
separately; `--resume` skips completed layer shards:

```bash
.venv/bin/python scripts/QJL/run_base_bundling.py --mode compress \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --layers all --qjl-d-factor 2 --rank 512 --resume \
  --output-dir results/base_bundling/pairwise_d2n_r512

.venv/bin/python scripts/QJL/run_base_bundling.py \
  --mode eval --eval-variant base-plus-lowrank \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --output-dir results/base_bundling/pairwise_d2n_r512 \
  --backend triton --task arc_easy,arc_challenge \
  --eval-limit 0 --eval-batch-size 16
```

Use `--eval-variant original` or `--eval-variant base-only` for the other
evaluations. The older `--case original/A/B` and `CASES` names remain accepted.
Result directories retain their original `original`, `A`, and `B` names.
Checkpoint `base_layer_N.pt` stores pair maps, one packed sketch per pair,
and individual norms. `rank_layer_N.pt` stores only BF16 factor matrices and
is loaded only for B. This gives A and B identical Base tensors. Full singular spectra and
per-expert metrics are stored separately as `spectrum_layer_N.npz` and
`per_expert_layer_N.csv`; no exact residual matrix is checkpointed. The
output directory also contains aggregate `per_expert.csv`, plots,
`storage_A.json`, `storage_B.json`, `summary.csv`, `summary.json`,
`REPORT.md`, and each case's `eval_metrics.json` after evaluation.

Unit tests: `.venv/bin/python -m pytest tests/test_base_bundle_lowrank.py
tests/test_residual_bundle.py tests/test_residual_alpha.py -q` passed **16
tests** on the remote GPU, including Triton parity, unique sketch storage,
and compatibility with the existing experiments. A layer-12 smoke run
compressed all 180 routed matrices in that layer, wrote full spectra and
both plots, then reloaded Original/A/B for one ARC Easy and one ARC
Challenge question each. Both compressed cases used the same 64,880,640
sketch bytes and 1,167,360 norm bytes;
only B loaded 637,009,920 BF16 factor bytes. Case A measured 1.019 BPW
and B 10.839 BPW for routed weights in the selected layer. Those two
questions are an execution check, not an accuracy estimate.

The full 24-layer, 4,320-matrix compression and zero-shot ARC Easy/Challenge
evaluation later completed with batch size 16:

| Case | ARC Easy acc | ARC Challenge acc | Mean acc | Mean acc_norm | Routed BPW |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 0.7020 | 0.4002 | 0.5511 | 0.5465 | 16.000 |
| A: Bundled Base | 0.2673 | 0.1988 | 0.2330 | 0.2633 | 1.019 |
| B: Base + rank-512 | 0.4398 | 0.2679 | 0.3539 | 0.3521 | 10.839 |

Full results are in `results/base_bundling/pairwise_d2n_r512/`, including
the complete singular spectra, per-expert metrics, plots, and storage and
evaluation summaries. A/B checkpoint sizes count compressed routed layers;
the Original checkpoint size counts all model safetensors. Routed BPW uses
the same weight count for all three cases.

A separate full run kept D=2n and evaluated only B with rank 1024. ARC Easy
acc was **0.6881**, ARC Challenge acc **0.3899**, mean acc **0.5390**, and
mean acc_norm **0.5197**. Its routed storage was **20.657 BPW**, about 29.1%
larger than BF16 routed weights. Results are in
`results/base_bundling/pairwise_d2n_r1024/`; the original and Base-only
evaluations were not repeated for this rank.

## Activation-aware Base bundling analysis

`scripts/QJL/analyze_base_bundling.py` is an independent analysis of the
original model. It does not build a compressed model or run lm-eval. Input
files are disjoint JSONL files with one `{"text": "..."}` record per
sequence. The calibration pass uses every routed token except padding and
saves cumulative 128/256/512-sequence snapshots; the held-out pass is
separate. The router output, actual Gate input, and actual Down input are
hooked during the original forward. Gate and Up share one covariance.

On the analysis server, 640 Wikipedia documents have been prepared as
`rescode/data/wikipedia-analysis-calibration.jsonl` (first 512) and
`rescode/data/wikipedia-analysis-heldout.jsonl` (remaining 128). These are
the shell wrapper defaults, so the staged run is:

```bash
for stage in calibrate similarity base spectrum report; do
  STAGE="$stage" bash scripts/QJL/run_base_bundling_analysis.sh
done
```

To use another corpus, supply `CALIBRATION_JSONL` and `HELDOUT_JSONL` as
separate files. The repository's `scripts/RESCODE/prepare_calib_datasets.py`
can download a Wikipedia JSONL source; split its records without overlap
before running this analysis.

```bash
COMMON="--model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --calibration-jsonl /path/to/calibration.jsonl \
  --heldout-jsonl /path/to/heldout.jsonl \
  --output-dir results/base_bundling_analysis --layers 12 --resume"
.venv/bin/python scripts/QJL/analyze_base_bundling.py --stage calibrate $COMMON
.venv/bin/python scripts/QJL/analyze_base_bundling.py --stage similarity $COMMON
.venv/bin/python scripts/QJL/analyze_base_bundling.py --stage base $COMMON
.venv/bin/python scripts/QJL/analyze_base_bundling.py --stage spectrum $COMMON \
  --spectrum-scope representative --representative-count 5
.venv/bin/python scripts/QJL/analyze_base_bundling.py --stage report $COMMON
```

For the complete all-pair randomized spectrum analysis, run:

```bash
.venv/bin/python scripts/QJL/analyze_base_bundling.py --stage all \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --calibration-jsonl /path/to/calibration.jsonl \
  --heldout-jsonl /path/to/heldout.jsonl \
  --output-dir results/base_bundling_analysis_all \
  --layers 12 --projections gate,up,down \
  --calibration-sizes 128,256,512 --heldout-size 128 \
  --input-ranks 32,64,128,256,512 \
  --residual-ranks 0,32,64,128,256,352 \
  --qjl-d-factor 2 --spectrum-scope all --resume
```

The shell wrapper accepts the same options as environment variables, for
example `STAGE=all CALIBRATION_JSONL=/path/to/cal.jsonl
HELDOUT_JSONL=/path/to/held.jsonl bash scripts/QJL/run_base_bundling_analysis.sh`.
CLI options passed after the shell script override its defaults.

Cases A/B are dense sharing (arithmetic mean and regularized covariance
optimum), C2/C1 are individual binary D=2n/D=n, D binarizes the covariance
optimum, E is majority voting with original row norms, F optimizes the
majority row scales, G uses magnitude-aware voting and optimized scales, and
H uses `sign(W_i C_i G + W_j C_j G)` with optimized scales. The C1 projection
uses the first n columns of the same Gaussian matrix as C2. Covariance
errors use `Tr[(W−B)C(W−B)ᵀ] / Tr[WCWᵀ]`; row scales minimize the same
quadratic independently. Case B uses a positive trace-scaled ridge to make
the solve stable. Activation-aware low-rank factors use an inverse square
root with the configured ridge. BF16 factor errors are measured after
factor quantization. Randomized singular energy is labeled as an estimate;
`--exact-representative` adds exact SVD for selected pairs only.

`config.json` records seeds, data hashes, layers, ranks, and analysis
settings. `cache/` contains routed moments and per-stage CSV files; calibration
resumes from the most recent snapshot, and numeric stages resume after each
completed pair. The top-level outputs are `pairwise_metrics.csv`, `base_metrics.csv`,
`residual_metrics.csv`, `grouping_summary.csv`, `correlation.csv`,
`summary.json`, `REPORT.md`, `stage_runtime.json`, spectrum NPZ files, and
plots. In representative spectrum mode, joint-cost matching is explicitly
candidate-restricted and includes a seeded random perfect matching as a
feasibility control. Held-out statistics are used only after matching.

The Base stage caches each expert's `WC` and weight energy, then evaluates
error and cosine from shared quadratic terms. The spectrum stage computes
all rank-prefix covariance errors from low-rank Gram matrices; it does not
repeat a full weight-by-covariance product for every rank. Individual C1/C2
residual spectra are reused across pairs. Base and spectrum logs print
pair-level progress and an ETA. These optimizations preserve the FP32
covariance definitions and BF16 factor application used by the analysis.

Minimal verification on the server: `tests/test_base_bundle_analysis.py`
passed **5 synthetic tests**, including hook padding and snapshot checks,
covariance errors, binary ties, SVD and matching, and CSV/report generation.
The GPU path also checks seeded majority/magnitude-aware ties and the
complete synthetic Base A-H construction. Together with the existing
residual-bundle tests, **13 tests** passed after the GPU tie-device fix.
`analyze_base_bundling.py --help` and Python compilation also passed. The
actual Qwen calibration, all-pair analysis, SVD sweep, and model evaluation
were intentionally not run for this analysis task.

The later layer-12 representative-pair run is published under
`results/base_bundling_analysis/`. Its CSV, JSON, plots, and report are
versioned. The 22,992 individual spectrum NPZ files are stored in nine
`spectra_archives/*.tar.gz` archives (one per calibration size and projection);
their hashes and member counts are in `spectra_archives/MANIFEST.json`. To
restore the paths referenced by `residual_metrics.csv`, run:

```bash
mkdir -p results/base_bundling_analysis/spectra
for archive in results/base_bundling_analysis/spectra_archives/*.tar.gz; do
  tar -xzf "$archive" -C results/base_bundling_analysis/spectra
done
```

The 5.7 GB routed covariance cache and source Wikipedia JSONL files are not
versioned. The report and tabular metrics do not require them.

## Activation-aware grouped QJL Base and residual ablations

### Joint orthogonal Butterfly alignment for Case E

Case E also supports `--alignment butterfly` with `--butterfly-depth 1` or `2`.
Each expert in a fixed similarity group learns its own FP32 Givens angles;
all experts are optimized jointly and none is held fixed. The 11 stages pair
coordinates at distances 1 through 1024. Gate/Up use 11,264 angles per
Butterfly; Down uses 7,104 valid pairs without padding or cropping. Inference
applies the inverse stages to the input before both the shared QJL base and
the expert residual factor. Checkpoints store angles only, with no dense Q.

Set `--butterfly-steps` (default 700), `--butterfly-lr` (default 0.01),
`--butterfly-patience` (default 50), and `--butterfly-improvement-tol`
(default 1e-5) to change optimization. FP32 Adam uses CosineAnnealingLR and
zero weight decay; the best measured angles are restored. The separate
`--mode alignment-study` compares depths 1/2 and learning rates
0.001/0.01/0.05 on layer 12 without compression or evaluation. Use separate
output directories for the unaligned,
depth-1, and depth-2 runs, while sharing the same calibration cache and seeds.
Each Butterfly run records optimization history per layer, alignment and
compression metrics, checkpoint bytes, inference latency, and resident GPU
memory. The exact commands for all three full Case E runs are in
[ALIGNMENT_EXPERIMENT.md](scripts/QJL/ALIGNMENT_EXPERIMENT.md). Full benchmark
evaluation is run only when the user invokes those commands.

Butterfly now also supports `--butterfly-optimizer coordinate` with
`--butterfly-max-sweeps 50 --butterfly-sweep-tol 1e-5`. The default Adam path
uses batched expert rotations and a normalized Frobenius loss. Use
`--mode alignment-compare` to compare historical Adam, batched Adam, and
coordinate ascent on layer 12 before a full compression run. This mode saves
per-step histories, checkpoint-step bit metrics, timing profiles, and runtime
convergence plots without running Case E compression or evaluation. The
commands and shape-matched synthetic timings are in the experiment guide.

Server GPU validation: the full test suite completed with `202 passed,
20 subtests passed, 1 warning`. The focused Butterfly, GPA, and no-alignment
tests in `tests/test_activation_butterfly.py`,
`tests/test_activation_alignment.py`, and `tests/test_activation_bundle.py`
completed with `48 passed`, including scheduler, early stopping, best-angle
restoration, coordinate ascent, and alignment comparison resume checks.

### Optional block-wise GPA alignment for Case E

Case E supports `--alignment True --alignment_block_size 128` (hyphenated
block-size alias also works). The default is False and retains existing
checkpoint behavior. Similarity grouping is fixed before alignment. Each
group's row-normalized weights are fitted with independent FP32 orthogonal
blocks (20 iterations, relative objective tolerance 1e-5), with the first
expert as an identity anchor. The other experts' Q blocks are stored in BF16.
The actual stored Q transforms weights and calibration covariance for
compression, and transforms inputs for both the base and residual at runtime.
Gate and Up use their own Q, so aligned experts use separate projection calls.
Block size 256 is supported. Down uses five full 256-column blocks plus one
128-column tail, stored with identity padding. The checkpoint byte count
includes that padding; use a separate output directory for each block size.

For the full K=3, D=2n, rank-256 comparison, using a separate output directory
and the same calibration cache and seeds as the unaligned control:

```bash
OUTPUT_DIR=results/activation_bundle/optimized_exact_k3_r256_align128 \
CACHE_DIR=results/activation_bundle/shared_cache_v2 \
GROUP_SIZE=3 PAIRING=similarity QJL_D_FACTOR=2 CASES=E RANK=256 \
SVD_METHOD=exact ALIGNMENT=True ALIGNMENT_BLOCK_SIZE=128 \
TASKS=arc_easy,arc_challenge,hellaswag,winogrande \
EVAL_BATCH_SIZE=1 EVAL_LIMIT=0 RESUME=1 PROFILE=1 \
bash scripts/QJL/run_activation_bundle_sweep.sh
```

The command compresses, evaluates, and reports. Set `SKIP_EVAL=1` to stop
after compression. The manifest checks resume settings, and evaluation checks
alignment settings. Aligned checkpoints store only E's group sketches, scales,
BF16 Q blocks, and BF16 rank factors. Per-expert CSV and spectrum NPZ include
FP32/BF16 rotation checks, before/after similarity, ordinary and
activation-aware residual spectrum, and original-coordinate reconstruction
errors. Summary JSONs cover all projections, layers, and groups; storage and
stage runtime appear in `alignment_storage.json` and `stage_profile.json`.
Further details are in [ALIGNMENT_EXPERIMENT.md](scripts/QJL/ALIGNMENT_EXPERIMENT.md).

Validation command: `.venv/bin/python -m pytest -q
tests/test_activation_alignment.py tests/test_activation_bundle.py`.

### Offline-only GPA for Case E

`--offline-gpa True` requires `--alignment True --cases E` and defaults to
`False`. Grouping, row-normalized GPA, Gaussian projection, activation-aware
voting, scaling, bit refinement, and rollback use the same aligned-space Case E
path. Once the final sketch and row scales are fixed, this option recomputes
the residual as `W - S` and runs its SVD with the original calibration
covariance. It does not re-optimize the final sketch or scales in original
space. The checkpoint contains packed shared sketches, row scales, and BF16
low-rank factors, with no Q tensors. At inference, `BundledBaseExpert` uses
the original input directly and shares Gate/Up Gaussian projection and the
Triton fused Gate/Up kernel.

The per-expert CSV and summary JSONs record original-space reconstruction
metrics, absolute weight and activation errors, similarity and bit metrics,
and ordinary and activation-aware spectra for the aligned residual,
`W(I-Q)` rotation correction, and original-space residual. Energy retention
is recorded at ranks 32, 64, 128, 256, 512, and 1024, with minimum rank for
80%, 90%, and 95% energy. By default, spectrum NPZ files and comparison plots
are written even with `--diagnostics minimal`. Storage and GPU resident byte reports count
zero alignment bytes for this option. Use separate output directories for No
GPA, standard GPA, and Offline-only GPA when comparing all three methods.

GPA performance options:

- `--gpa-solver {legacy,qr-reduced,auto}` defaults to `legacy`. Full Gate/Up
  GPA can use QR coordinates to run each polar step at 1408×1408 rather than
  2048×2048; the full orthogonal rotation is reconstructed afterward. Down
  and blockwise GPA keep the legacy path. `auto` compares both paths on its
  first group for each shape and falls back to legacy if the objective,
  aligned weights, or convergence check fails. On the current Qwen snapshot,
  Gate/Up QR GPA preserved the GPA objective but changed final refined sketches
  in the sampled groups, so `auto` conservatively selects legacy. Use explicit
  `qr-reduced` only when that different sketch is acceptable for a separate
  experiment.
- `--gpa-svd-driver {gesvdj,gesvd,auto}` defaults to `gesvdj`. `auto` times
  both CUDA drivers for each cross matrix shape and selects the faster driver
  only when its polar factor and Procrustes objective nearly match `gesvdj`.
  The sampled Qwen groups changed about 3–5% of final sketch bits with
  explicit `gesvd`, so `auto` preserves the Jacobi baseline there.
- `--gpa-polar-backend {svd,qdwh}` defaults to `svd`. QDWH is experimental;
  numerical failures fall back to exact SVD and are recorded in alignment
  metrics. Explicit `qr-reduced` with QDWH completed the sampled 0/12/23
  Gate/Up groups without fallback and reduced group compression time, but its
  final sketches differed from the Jacobi baseline. Validate full model
  quality before treating it as an interchangeable checkpoint.
- `--spectrum-analysis {none,sampled,full}` controls the extra Offline-only
  GPA comparison SVDs. Its default is `full` for compatibility. `sampled`
  runs them only for `--spectrum-layers` (default `0,12,23`), while required
  rank SVD and reconstruction metrics still run on every layer. The comparison
  spectra are computed after factor checkpoint creation and timed separately
  in `compression_layer_*.json`. `none` skips
  spectrum files. `--gpa-cache-dir` stores validated, atomic per-group GPA
  rotations outside the final checkpoint for resuming incomplete layers.
- `--profile` writes GPU stage times and wall time to each layer's
  `compression_layer_*.json`. Run `scripts/QJL/benchmark_gpa_svd.py` to time
  actual model expert weights and SVD drivers independently of calibration.

For the optimized 24-layer experiment, use a fresh output directory:

```bash
/venv/main/bin/python scripts/QJL/run_activation_bundle.py \
    --mode sweep --cases E --layers all --group-size 3 --pairing similarity \
    --qjl-d-factor 2 --rank 256 --svd-method exact \
    --alignment True --alignment-block-size 2048 --offline-gpa True \
    --gpa-solver auto --gpa-svd-driver auto --gpa-polar-backend svd \
    --diagnostics minimal --spectrum-analysis sampled --spectrum-layers 0,12,23 \
    --profile --backend triton --task arc_easy,arc_challenge --eval-batch-size 16 \
    --cache-dir results/activation_bundle/shared_cache_v2 \
    --gpa-cache-dir results/activation_bundle/gpa_cache \
    --output-dir results/activation_bundle/casee_full_gpa_offline_optimized_r256 --resume
```

The command above uses conservative `auto` settings to preserve the legacy
Jacobi sketch. To test the faster GPA path against **reconstruction and ARC
quality** instead of sketch-bit identity, run a separate experiment with
`--gpa-solver qr-reduced --gpa-svd-driver gesvd --gpa-polar-backend qdwh`.
Use these same three flags for both the standard GPA Case E run and the
Offline-only GPA Case E run, with separate output directories and the same
calibration cache, seeds, rank, and refinement settings. Their final shared
sketches and row scales then match each other; the Offline-only run still
stores no rotation. Keep the legacy GPA result as a third, separate baseline.
Compare calibration and held-out reconstruction errors before the full ARC
evaluation, then compare ARC-E/ARC-C `acc` and `acc_norm` after evaluation.
The 0/12/23 sampled groups had small reconstruction-loss differences, but
full-model ARC parity has not yet been measured.

```bash
python scripts/QJL/run_activation_bundle.py \
    --mode sweep --cases E --group-size 3 --pairing similarity \
    --qjl-d-factor 2 --rank 256 --svd-method exact \
    --alignment True --alignment-block-size 2048 --offline-gpa True \
    --diagnostics minimal --backend triton \
    --task arc_easy,arc_challenge --eval-batch-size 16 \
    --output-dir results/activation_bundle/casee_full_gpa_offline_r256 \
    --resume
```

Set `--model-path` and `--cache-dir` when the model snapshot and compatible
calibration cache are outside their defaults. The cache is verified against
the model, text sources, and selected layers before reuse. Add `--skip-eval`
to run compression and reporting while leaving ARC evaluation for later.
If the default model directory
`/home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat` is missing or incomplete,
the loader automatically downloads the safetensors, configuration, and
tokenizer files from `Qwen/Qwen1.5-MoE-A2.7B-Chat` at revision
`ec052fda178e241c7c443468d2fa1db6618996be` before loading. A custom
`--model-path` must already contain a complete snapshot. Interrupted default
downloads can be retried with the same command; existing complete files are
reused.

After all three runs finish, compare their overall and Gate/Up/Down metrics
with a new report directory:

```bash
python scripts/QJL/compare_offline_gpa.py \
    --no-gpa results/activation_bundle/casee_no_gpa_r256 \
    --gpa results/activation_bundle/casee_full_gpa_r256 \
    --offline-gpa results/activation_bundle/casee_full_gpa_offline_r256 \
    --output-dir results/activation_bundle/casee_gpa_comparison
```

The comparison checks matching model, calibration sources, ranks, seeds, and
compression settings, then verifies that standard GPA and Offline-only GPA
checkpoints have identical final sketches and scales. It writes CSV and JSON
reports; task metrics appear when evaluations are available. Use
`--diagnostics full` for the No GPA and standard GPA baseline runs when their
full ordinary spectra are needed; Offline-only GPA writes its required
spectra with `minimal` diagnostics.

`scripts/QJL/run_activation_bundle.py` implements five cases using one
calibration cache and one group map per layer/projection. A is seeded majority
voting. B uses the covariance-projected energy and original weight row norm in
the binary vote. C adds ordinary residual SVD to B, D adds covariance-aware
residual SVD to B, and E refines D's conflicting bits before recomputing its
scale and SVD. All cases use covariance-optimized, expert-specific FP32 row
scales. Original BF16 evaluation is also available. The default group size is
2, `D=2n`, and the default rank list is `32,64,128,256,352`. Rank 0, group
sizes 3/4/6, random grouping, randomized SVD, and all-bit refinement can be
selected by CLI. The default sweep evaluates A–E; Original BF16 is available
only when `--cases original,A,B,C,D,E` is requested. The new
`activation-aware-qjl-group-v1` checkpoint format is
separate from the existing pairwise and residual-bundle formats.

If no JSONL paths are supplied, the CLI prepares 512 calibration texts from
WikiText-103 train and 128 held-out texts from its validation split in
`OUTPUT_DIR/data/`. Custom `--calibration-jsonl` and `--heldout-jsonl` paths
must be supplied together; each file must contain disjoint nonempty
`{"text":"..."}` records. The calibration collector uses actual routed
Gate/Up and Down inputs and excludes padding. It stores per-layer covariance
shards on disk, along with input hashes and a source manifest; inference does
not load those shards.

```bash
# 1. Calibration. By default, prepare disjoint WikiText-103 JSONL files.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode calibrate \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --output-dir results/activation_bundle/d2n_k2 --layers all --resume

# 2. Compression only; one A/B base and one C/D SVD per matrix for all ranks.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode compress \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --output-dir results/activation_bundle/d2n_k2 \
  --ranks 32,64,128,256,352 --group-size 2 --qjl-d-factor 2 --resume

# 3. Evaluate a saved case/rank without recompression.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode eval --case D --rank 352 \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --checkpoint-dir results/activation_bundle/d2n_k2/checkpoint \
  --output-dir results/activation_bundle/d2n_k2 \
  --backend triton --task arc_easy,arc_challenge,hellaswag,winogrande \
  --eval-batch-size 16 --eval-limit 0

# 4. Full ablation sweep: calibrate if needed, compress, evaluate and report.
OUTPUT_DIR=results/activation_bundle/d2n_k2 RESUME=1 \
bash scripts/QJL/run_activation_bundle_sweep.sh

# Optional K/rank sweep. Each K has its own group map and checkpoint.
for K in 2 3 4 6; do
  GROUP_SIZE="$K" RANKS=0,32,64,128,256,352 \
  OUTPUT_DIR="results/activation_bundle/d2n_k${K}" \
  CACHE_DIR=results/activation_bundle/shared_cache \
  RESUME=1 \
  bash scripts/QJL/run_activation_bundle_sweep.sh
done
```

Use `SKIP_EVAL=1` for a compression-only sweep, `MODE=calibrate` for only
calibration, and `MODE=report` to rebuild tables without loading the model.
The shell wrapper forwards additional CLI options, including `--rank`,
`--ranks`, `--refine-sweeps`, `--refine-all-bits`, and `--svd-method randomized`.
The Python CLI accepts `--task` with any subset of the eight supported tasks.

The checkpoint directory contains `manifest.json`, `base_A_layer_N.pt`,
`base_B_layer_N.pt`, `factor_C_rR_layer_N.pt`, `factor_D_rR_layer_N.pt`, and
rank-specific `base_E_rR_layer_N.pt`/`factor_E_rR_layer_N.pt` shards. A/B
have no factor shards; C/D use B's base. Each base shard contains one packed
code per group, expert row scales and group IDs. Factors are BF16. Calibration
covariance cache, original dense weights and dense residuals are absent from
the compact checkpoints. `per_expert.csv`, `analysis_summary.json`,
`spectrum_layer_N.npz`, spectrum plots, per-case `eval_metrics.json`,
`summary.csv`/`summary.json` and `REPORT.md` contain measurements. Checkpoint
bytes and BPW count only the shards needed for a selected case/rank; calibration
cache and other sweep ranks are excluded. Full-model storage is estimated by
replacing the selected routed BF16 weights in the original safetensors with
the selected compact checkpoint bytes.

On the new server, `tests/test_activation_bundle.py` passed **12 synthetic/tiny
model tests**, including all K values, vote/tie behavior, covariance output
error, optimized scales, FP32 SVD roots, analytical bit delta, refinement
descent, checkpoint reload/storage sharing, a pipeline smoke test, and CUDA
Reference/Triton parity. Existing `test_base_bundle_lowrank.py` and
`test_residual_bundle.py` passed **13 tests**. Full Qwen compression, calibration,
large rank sweep, and full lm-eval were not run, as requested.
The Qwen BF16 snapshot was downloaded to the default server model path, and
the default 512/128 WikiText-103 JSONL inputs were prepared. Neither the
model weights nor generated JSONL files are versioned.

### Layer-wise calibration and performance options

The optimized collector passes cached hidden states through one decoder layer
at a time and accumulates uncentered Gate/Up and Down covariance on GPU in
FP32. Each layer's covariance is transferred to CPU once, normalized, and
atomically saved. The original `StreamingRoutedMoments` implementation remains
available as `CALIBRATION_BACKEND=reference`. The default is `layerwise`,
calibration batch size 8 with token-length bucketing, and automatic GPU/CPU/disk
hidden-state placement. `HIDDEN_CACHE=disk` saves hidden-state shards for direct
layer resume; GPU/CPU modes replay completed layers after interruption without
recomputing their covariance. The shared `CACHE_DIR` default is
`results/activation_bundle/shared_cache`, independent of group size, rank and
output directory. Its manifest checks the local model revision and weight
shards, dataset hashes, sample counts, maximum length, batch construction and
layer coverage before reuse. Existing manifested covariance shards remain
readable; unmanifested shards are rejected.
In an interactive terminal, calibration displays one updating `tqdm` bar across
layers and batches, and compression displays one across projection groups and
checkpoint writes. `lm-eval` retains its own request progress bar. Redirected
logs omit the interactive bars.

The default SVD method remains `exact` for accuracy and a full singular
spectrum. `SVD_METHOD=randomized` is an explicit truncated approximation with
configurable oversampling, power iterations and seed. Its spectrum records are
labeled as estimates and normalized by the **full** residual Frobenius energy.
Gate/Up share covariance roots, `CG` and projected energy; refinement reuses
the group's Gram geometry across ranks. `REFINE_ROW_CHUNK=0` uses all rows;
256 is the default. `REFINE_BLOCK` defaults to 32 and also accepts 64 or 128.

```bash
# Optimized A–E sweep at rank 256. This is approximate SVD by explicit choice.
OUTPUT_DIR=results/activation_bundle/optimized_k2_r256 \
CACHE_DIR=results/activation_bundle/shared_cache_v2 \
RANK=256 CASES=A,B,C,D,E \
CALIBRATION_BACKEND=layerwise CALIBRATION_BATCH_SIZE=8 \
SVD_METHOD=randomized SVD_OVERSAMPLE=16 SVD_NITER=2 \
REFINE_ROW_CHUNK=256 REFINE_BLOCK=32 RESUME=1 \
bash scripts/QJL/run_activation_bundle_sweep.sh

# Calibration only, with disk hidden states for direct layer resume.
MODE=calibrate CACHE_DIR=results/activation_bundle/shared_cache_v2 \
HIDDEN_CACHE=disk RESUME=1 bash scripts/QJL/run_activation_bundle_sweep.sh

# Reference collector comparison. Keep its cache separate.
MODE=calibrate CALIBRATION_BACKEND=reference \
CACHE_DIR=results/activation_bundle/reference_cache \
CALIBRATION_BATCH_SIZE=8 RESUME=1 \
bash scripts/QJL/run_activation_bundle_sweep.sh

# Compression only, using an already completed compatible covariance cache.
MODE=compress CACHE_DIR=results/activation_bundle/shared_cache_v2 \
OUTPUT_DIR=results/activation_bundle/optimized_k2_r256 \
RANK=256 SVD_METHOD=randomized RESUME=1 \
bash scripts/QJL/run_activation_bundle_sweep.sh

# Evaluation only; request signature is checked before a resumed result is reused.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --mode eval --case D --rank 256 --resume \
  --checkpoint-dir results/activation_bundle/optimized_k2_r256/checkpoint \
  --output-dir results/activation_bundle/optimized_k2_r256 \
  --model-path /home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat \
  --backend triton --task arc_easy,arc_challenge,hellaswag,winogrande \
  --eval-batch-size 16 --eval-limit 0

# Synthetic-only timing comparison.
.venv/bin/python scripts/QJL/benchmark_activation_bundle.py \
  --device cuda --output-dir results/activation_bundle/benchmark
```

`PROFILE=1` records CUDA-event stage times with one final layer synchronization,
peak CPU RSS, peak GPU allocation, checkpoint I/O and cache bytes in
`stage_profile.json`. Normal runs avoid profiling events. Inference still uses packed QJL Triton,
fused Gate/Up and BF16 low-rank factors; the evaluation wrapper does not force
full logits to FP32.

On the server's **tiny synthetic CUDA benchmark**, layer-wise calibration took
0.304 s versus 0.613 s for the reference collector, with identical routed
counts and a maximum covariance difference of `2.38e-7`. A 192×256 rank-48
activation-aware SVD took 0.005 s randomized versus 0.014 s exact; actual
activation relative errors were 0.00707 and 0.00702. Refinement took 0.004 s
optimized versus 0.019 s for the original block loop, with 100% bit agreement
and identical final loss. These timings describe only the benchmark shapes;
they do not predict full Qwen runtime. Full Qwen calibration, compression,
sweep and lm-eval were not run for this optimization task.
The optimized calibration and bundle tests passed 19/19 before the final cache
fingerprint change. The full suite was stopped at the user's request after
94 passes and one smoke-test fixture failure; the fixture was updated to
provide verifiable JSONL inputs, but the suite was not rerun.

### Fixed-code row scaling ablation (K=3, D=2n)

`scripts/QJL/run_activation_scaling_ablation.py` compares A0/A and B0/B. A0 and
B0 use the original BF16 weight's FP32 row L2 norm as the QJL scale. A and B
reuse the completed `optimized_exact_k3_r256` evaluation and per-expert
measurements, where row scales were optimized against calibration covariance.
The script reads the A/B packed sketches and group maps from the existing
`optimized_exact_k3_rank_sweep` checkpoint, verifies that its model, seeds,
grouping settings and covariance source match the A/B baseline, then changes
only the row-scale tensors. It performs no SVD or bit refinement. The deleted
large checkpoint shards from the older K=3 rank-256 run are not needed.

```bash
# Full 24-layer preparation, A0/B0 zero-shot ARC evaluation, and comparison report.
.venv/bin/python scripts/QJL/run_activation_scaling_ablation.py \
  --mode all --resume

# Separate stages, if needed:
.venv/bin/python scripts/QJL/run_activation_scaling_ablation.py --mode compress --resume
.venv/bin/python scripts/QJL/run_activation_scaling_ablation.py --mode eval --case A0 --resume
.venv/bin/python scripts/QJL/run_activation_scaling_ablation.py --mode eval --case B0 --resume
.venv/bin/python scripts/QJL/run_activation_scaling_ablation.py --mode report
```

Defaults are full ARC-Easy/ARC-Challenge, batch size 32 (matching the stored
A/B baseline), Triton, and `results/activation_bundle/scaling_ablation`.
`summary.csv`, `summary.json` and `REPORT.md` compare accuracy, acc_norm,
weight and activation errors, checkpoint bytes and BPW. `per_expert.csv` holds
the layer/projection/expert measurements; A0/B0 compact checkpoints and eval
metrics are saved under the same output directory. Source checkpoints, model
weights and the shared covariance cache are excluded from ablation BPW.

### Case E GPA-256 compression optimization

Use `--diagnostics minimal` for the Case E compression run with similarity
grouping, D=2n, exact rank-256 SVD and block-wise GPA. It skips ordinary SVD
diagnostics while retaining cosine, bit agreement, residual norm,
activation-aware energy, and held-out error. `--cases E` writes only Case E
base/factor shards. `--diagnostics full` remains the default and is compatible
with existing full-diagnostics manifests. See
[the alignment experiment guide](scripts/QJL/ALIGNMENT_EXPERIMENT.md) for the
full compression/evaluation commands, benchmark comparison, and validation.

Case E now stores its row scale for the raw sign projection
`H_g G^T`, without the QJL factor `sqrt(pi/2)/D`. The optimized scale absorbs
that factor, so the reconstructed base and output remain numerically the same.
Existing Case E checkpoints use the old scale convention and must be kept in
their original directory; new Case E runs need a new checkpoint directory.
The covariance calibration cache is unchanged and can be reused. A–D and all
other QJL formats retain their previous correction constant.

## OLMoE activation bundle experiments

The activation bundle CLI supports `allenai/OLMoE-1B-7B-0125` and
`allenai/OLMoE-1B-7B-0125-Instruct` through the same compression,
calibration and evaluation code as Qwen. Set `--model-path` to either local
snapshot name under `~/models/`; a missing known snapshot is downloaded before
compression or evaluation. The base and Instruct variants use separate cache
and result directories by default. OLMoE has 64 routed experts, so group sizes
2, 4 and 8 divide the expert count. `--layers all` uses the model config.
No GPU-memory-dependent rank, layer, calibration or evaluation limits are
applied. Set `RESCODE_SKIP_QWEN_DOWNLOAD=1 bash setup.sh` when creating an
OLMoE-only environment; the model is then downloaded by the experiment CLI.

```bash
MODEL=~/models/OLMoE-1B-7B-0125-Instruct
CACHE=results/olmoe/instruct/shared_cache

# Original BF16 evaluation (no compression).
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode eval --case original --layers all \
  --group-size 4 --task arc_easy,arc_challenge \
  --output-dir results/olmoe/instruct/original

# Case E without GPA: calibration -> compression -> evaluation -> report.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode sweep --layers all --cases E \
  --group-size 4 --qjl-d-factor 2 --rank 256 --alignment False \
  --cache-dir "$CACHE" --output-dir results/olmoe/instruct/casee_r256 --resume

# Case E with block GPA.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode sweep --layers all --cases E \
  --group-size 4 --qjl-d-factor 2 --rank 256 --alignment True \
  --alignment-block-size 256 --diagnostics minimal \
  --cache-dir "$CACHE" --gpa-cache-dir results/olmoe/instruct/gpa256 \
  --output-dir results/olmoe/instruct/casee_gpa256_r256 --resume

# Case E with Full GPA (2048 covers the widest routed input).
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode sweep --layers all --cases E \
  --group-size 4 --qjl-d-factor 2 --rank 256 --alignment True \
  --alignment-block-size 2048 --diagnostics minimal \
  --cache-dir "$CACHE" --gpa-cache-dir results/olmoe/instruct/gpa_full \
  --output-dir results/olmoe/instruct/casee_gpa_full_r256 --resume

# Full GPA plus binary merging (rank 0; no residual inference).
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode sweep --layers all --cases E \
  --group-size 4 --qjl-d-factor 2 --rank 0 --refine-sweeps 0 \
  --alignment True --alignment-block-size 2048 --diagnostics minimal \
  --cache-dir "$CACHE" --gpa-cache-dir results/olmoe/instruct/gpa_full \
  --output-dir results/olmoe/instruct/casee_gpa_full_r0 --resume

# GPA-only needs a compatible calibration manifest; calibrate once first.
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode calibrate --layers all --group-size 4 \
  --cache-dir "$CACHE" --output-dir results/olmoe/instruct/gpa_only --resume
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path "$MODEL" --mode compress --gpa-only --layers all --cases E \
  --group-size 4 --alignment True --alignment-block-size 2048 \
  --cache-dir "$CACHE" --gpa-cache-dir results/olmoe/instruct/gpa_full --resume
.venv/bin/python scripts/QJL/analyze_gpa_rotation_spectrum.py \
  --gpa-cache-dir results/olmoe/instruct/gpa_full \
  --output-dir results/olmoe/instruct/gpa_spectrum \
  --layers all --projections gate,up,down --ranks 16,32,64,128
```

`--gpa-solver`, `--gpa-polar-backend`, `--offline-gpa`, butterfly alignment,
diagnostics and the existing task/rank controls have the same meaning as in
Qwen experiments. Use a different output directory for each option set.

With Accelerate CPU offloading, compression reads meta expert weights from the
hook's backing `weights_map` (or the original safetensors snapshot) and moves
only the current projection or expert group to the execution device. Checkpoint
loading installs compact experts on that execution device while keeping the
original router, shared expert, and decoder hooks. A completed layer is still
skipped by `--resume` without reading its offloaded weights.

### Simple activation-aware block GPA

`--gpa-objective activation-simple` changes only the FP32 GPA fit. The default
`weight` keeps the existing cache fingerprint, checkpoint manifest, and GPA
solver behavior. For each expert, the new fit row-normalizes the weight `Z`,
uses its existing calibration covariance `C`, and forms each block's polar
cross matrix from the corresponding diagonal block of `C Zᵀ M`. Computing
`Z C` first retains contributions from covariance terms between blocks. All
blocks use the same center from the previous iteration; the first expert is
the identity anchor. The last partial block has identity padding. After GPA,
Case E still rotates weights and covariance, bundles, refines bits, and fits
the residual using the existing code. Held-out covariance is used only for
diagnostics. This objective currently requires `--alignment True`,
`--gpa-solver legacy`, and `--gpa-polar-backend svd`; it accepts the existing
SVD driver setting. Zero-token and all-zero covariance experts use identity
covariance and report the fallback in GPA metrics.

Run Qwen with a separate GPA cache and output directory:

```bash
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path ~/models/Qwen1.5-MoE-A2.7B-Chat \
  --mode sweep --layers all --cases E --group-size 3 --pairing similarity \
  --qjl-d-factor 2 --rank 256 --svd-method exact \
  --alignment True --alignment-block-size 256 \
  --gpa-objective activation-simple --diagnostics minimal \
  --task arc_easy,arc_challenge --backend triton \
  --cache-dir results/activation_bundle/shared_cache \
  --gpa-cache-dir results/gpa_cache/block256_activation_simple \
  --output-dir results/activation_bundle/casee_activation_simple_r256 --resume
```

Run OLMoE through the same pipeline, using a model-specific cache:

```bash
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path ~/models/OLMoE-1B-7B-0125-Instruct \
  --mode sweep --layers all --cases E --group-size 4 --pairing similarity \
  --qjl-d-factor 2 --rank 256 --svd-method exact \
  --alignment True --alignment-block-size 256 \
  --gpa-objective activation-simple --diagnostics minimal \
  --task arc_easy,arc_challenge --backend triton \
  --cache-dir results/olmoe/instruct/shared_cache \
  --gpa-cache-dir results/olmoe/instruct/gpa_activation_simple \
  --output-dir results/olmoe/instruct/casee_activation_simple_r256 --resume
```

To fit rotations only, first create a compatible calibration cache with the
same model and `--mode calibrate`. Then run, for example, Qwen GPA-only:

```bash
.venv/bin/python scripts/QJL/run_activation_bundle.py \
  --model-path ~/models/Qwen1.5-MoE-A2.7B-Chat \
  --mode compress --gpa-only --layers all --cases E \
  --group-size 3 --pairing similarity --qjl-d-factor 2 \
  --alignment True --alignment-block-size 256 \
  --gpa-objective activation-simple \
  --cache-dir results/activation_bundle/shared_cache \
  --gpa-cache-dir results/gpa_cache/block256_activation_simple --resume
```

For a fair comparison, use the same model, grouping, seeds, calibration cache,
rank, refinement, and evaluation settings for a `weight` run in its own GPA
cache and output directory. Compare the saved FP32 rotations without refitting:

```bash
.venv/bin/python scripts/QJL/analyze_gpa_rotation_spectrum.py \
  --gpa-cache-dir results/gpa_cache/block256_svd \
  --compare-gpa-cache-dir results/gpa_cache/block256_activation_simple \
  --calibration-cache-dir results/activation_bundle/shared_cache \
  --checkpoint-dir results/activation_bundle/block256_svd_r256/checkpoint \
  --output-dir results/gpa_spectrum/block256_weight_vs_activation_simple \
  --layers all --projections gate,up,down \
  --ranks 16,32,64,128,192,256
```

`--checkpoint-dir` supplies group membership for older weight GPA caches that
do not store it. When comparing two compressed runs, add
`--compare-checkpoint-dir` to check their manifests too. The analyzer writes
per-block and layer/projection CSVs, anchor CSVs, covariance eigenvalue NPZ,
raw/normalized `Q-I` spectra NPZ, and 300 dpi PNG/PDF plots. It reports
rotation truncation error under calibration and held-out covariance separately.
The compression output additionally records iteration history in
`checkpoint/alignment_history_layer_*.json`, FP32 center losses in the per
expert CSV, and theoretical absolute activation-aware residual SVD tail error
in the ridge-regularized covariance geometry. Rotation
spectrum or truncation error does not establish downstream accuracy; run the
normal evaluation workflow for that measurement.

## Tests and attribution

```bash
PYTHONPATH=. .venv/bin/python tests/test_codebook_base_qjl.py
PYTHONPATH=. .venv/bin/python tests/test_exponent_mantissa_base_qjl.py
```

The source code includes work derived from ResCode and its dependencies.
Retain the included [MIT license](LICENSE) and any file-level notices when
redistributing it. The original documentation lists additional upstream
attributions.

## Global expert alignment and FP32 decomposition (`alignment` branch)

`scripts/QJL/run_global_expert_alignment.py` is an independent experiment for
Qwen1.5-MoE-A2.7B-Chat and OLMoE-1B-7B-0125-Instruct. It does not use Gaussian
projection, binary sketches, bit flipping, or the activation bundle compressor.
It reuses the model adapter, local snapshot loader, layerwise routed covariance
collector, GPA solver, and lm-eval entry point. Existing `run_activation_bundle.py`
commands retain their behavior.

The [MC-SMoE implementation](https://github.com/UNITES-Lab/MC-SMoE/blob/main/mcsmoe/merging/permutation.py)
uses Hungarian weight matching on the input projection and optionally the output
projection of a two-matrix Switch expert. For SwiGLU this experiment maximizes
`<Gate_ref,Gate_target> + <Up_ref,Up_target> + <Down_ref,Down_target>` per neuron.
The resulting single permutation reorders Gate/Up rows and Down columns, so
expert output is unchanged. Expert 0 is the fixed reference. GPA calls the
existing row-normalized, weight-objective `block_gpa` once per projection over
**all** experts in the layer. `gpa256` uses 256-column blocks; `gpafull` uses
that projection's complete input width. GPA inference uses `(S + AB)Qᵀx`.

Following [HC-SMoE's grouping code](https://github.com/wazenmai/HC-SMoE/blob/main/hcsmoe/merging/grouping_qwen.py),
calibration evaluates **every expert on the same MoE layer inputs**, averages
its outputs over valid tokens, and separately counts actual router top-k
assignments. Euclidean distance with average-linkage clustering forms 30
Qwen or 32 OLMoE groups per layer, with no group-size constraint. The grouping
and frequencies are cached once from the original model and shared across
alignment methods. A group with zero total frequency uses an unweighted mean;
singletons store their original BF16 weights and no residual or rotation.

Calibration defaults to 32 C4 train sequences of exactly 2048 tokens and 8
separate C4 validation sequences of the same length. Original routed router,
shared expert, and top-k behavior are retained. The cache fingerprint includes
model revision/shard identity, architecture, token settings, alignment solver,
methods, ranks, and grouping settings. Use a separate output directory when any
of these settings change.

Alignment diagnostics use matrix rows as the sample axis for centered linear
CKA. Singular-vector alignment is `||U_i[:, :k]ᵀU_j[:, :k]||²/k` for left vectors,
with the analogous expression for right vectors. Full SVD is used when the
matrix's largest dimension is at most 512; larger matrices use a deterministic
rank-`k+8` randomized SVD for this *diagnostic only*. Distances to the fixed
original-expert center and the method's own center are reported separately.
Pairwise cosine, CKA, and Frobenius distance use chunked matrix multiplication.
The original before-alignment NPZ is computed once per layer/projection and
shared by every method; the no-alignment after metrics reuse it. All layers
write NPZ and per-expert `center_distances.csv`; `--heatmap-layers 0,8,15`
selects which layers also render PNG. `--exact-svd-check-layers 0` compares
the randomized top-k diagnostic with exact SVD on two experts. GPA metadata
records objective loss, convergence, iterations, iteration history, and
CKA/singular-value invariance checks.

Alignment timing includes weight staging and fitting, with CUDA synchronized
at the boundaries; diagnostics and file writes are excluded. Alignment and
compression load model weights on CPU, then stage only the current projection
or compression workspace on GPU. `--workspace-gpu-gib` remains accepted by the
existing CLI; CPU staging now leaves the whole available GPU for these stages.
Cached CUDA allocations are returned before device selection and after
each GPA projection; allocated, reserved, and free memory are logged separately.
`--full-gpa-device cuda` requires CUDA and raises an error instead of falling
back to CPU. `auto` reports any CPU fallback. Full GPA keeps the legacy
row-normalized objective and anchor center. Its SVD driver (`gesvdj`, `gesvd`,
or `auto`) and expert chunk size (`1,4,8,16,64`) can be selected independently;
each iteration updates the center only after all chunks finish. The default is
legacy SVD with `gesvdj` and chunk 64. Full GPA tuning has a method-specific
fingerprint: changing it invalidates only Full GPA alignment, compression, and
evaluation, while completed calibration, grouping, none, permutation, and
gpa256 stages remain reusable. Compression uses
exact FP32 residual SVD and stores BF16 bases/factors; GPA rotations remain
FP32. `storage_summary.csv` counts rank-specific stored tensor bytes, while
`checkpoint_file_bytes` is the actual max-rank `.pt` file size. Theoretical
FP32 truncation and output errors are separate from errors measured after
storing the BF16 representation. Rank-zero stored error equals base-only
stored error.

Evaluation reconstructs dense BF16 expert weights layer by layer and uses the
native MoE forward. The routed-expert BPW and compression ratio count the
compressed representation, **not** the dense evaluation model; evaluation GPU
memory/time describes the dense evaluation only. CPU offload is retained for
originally offloaded expert modules. Full pretrained runs have not been made
as part of this implementation.

### OLMoE full experiment

```bash
.venv/bin/python scripts/QJL/run_global_expert_alignment.py \
  --model-path ~/models/OLMoE-1B-7B-0125-Instruct \
  --mode sweep --layers all \
  --methods none,permutation,gpa256,gpafull \
  --ranks 256 \
  --heatmap-layers 0,8,15 \
  --exact-svd-check-layers 0 \
  --full-gpa-solver legacy --full-gpa-polar-backend svd \
  --full-gpa-svd-driver gesvdj --full-gpa-expert-chunk-size 8 \
  --full-gpa-device cuda \
  --output-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --task arc_easy,arc_challenge --eval-batch-size 16 --resume
```

Single-layer, real-weight Full GPA SVD benchmark (no calibration or evaluation):

```bash
.venv/bin/python scripts/QJL/benchmark_global_gpa.py \
  --model-path ~/models/OLMoE-1B-7B-0125-Instruct \
  --layer 0 --projection gate --iterations 2 --device cuda \
  --drivers gesvdj,gesvd,auto --chunk-sizes 1,4,8,16,64 \
  --workspace-gpu-gib 10 \
  --output-dir results/global_gpa_benchmark/olmoe_layer0_gate
```

`summary.csv` records total/iteration time, peak GPU allocation, objective,
orthogonality, and aligned-weight similarity against the first configuration.
`iterations.csv` records per-iteration time and GPU memory. The benchmark uses
the actual layer weights but does not write alignment or compression caches.

### Independent stages and resume

Use the same model, output directory, methods, ranks, and calibration options
for every stage. The `--resume` flag validates the manifest and skips completed
layer checkpoints or evaluations.

```bash
COMMON="--model-path $HOME/models/OLMoE-1B-7B-0125-Instruct --layers all --methods none,permutation,gpa256,gpafull --ranks 256 --full-gpa-solver legacy --full-gpa-polar-backend svd --full-gpa-svd-driver gesvdj --full-gpa-expert-chunk-size 8 --full-gpa-device cuda --heatmap-layers 0,8,15 --exact-svd-check-layers 0 --output-dir results/global_expert_alignment/olmoe_instruct_v2 --resume"
.venv/bin/python scripts/QJL/run_global_expert_alignment.py --mode calibrate $COMMON
.venv/bin/python scripts/QJL/run_global_expert_alignment.py --mode align $COMMON
.venv/bin/python scripts/QJL/run_global_expert_alignment.py --mode group $COMMON
.venv/bin/python scripts/QJL/run_global_expert_alignment.py --mode compress $COMMON
.venv/bin/python scripts/QJL/run_global_expert_alignment.py --mode eval $COMMON
.venv/bin/python scripts/QJL/run_global_expert_alignment.py --mode report $COMMON
```

`--mode sweep --skip-eval` stops after compression and reporting. Results include
`config.json`, `manifest.json`, calibration/group/alignment/base/compression/
expert FFN/storage/evaluation CSV files, `summary.csv`,
`summary_by_group_size.csv`, selected `alignment_matrices/` PNG and all-layer
NPZ files, `residual_spectrum/` NPZ files, GPA metadata, per-layer checkpoints
and completion markers under `checkpoints/`, and `SUMMARY.md`. A checkpoint is
considered complete only after its metrics and spectrum are saved. Generated
tensors are under ignored `results/`
and are not intended for Git.

### Approximate Full GPA (`gpaapprox` extension)

`scripts/QJL/run_global_gpa_approx.py` adds the
[ReSpinQuant Section 3.3](https://arxiv.org/html/2604.11080v1#S3.SS3)
subspace rotation to an existing
Global Full GPA experiment. For each cached FP32 rotation, it computes the SVD
of `Q-I` once per expert and projection, takes the leading left singular vectors
`P`, and stores `P` with the polar factor `R` of `P.T @ Q @ P`. The emitted
rotation is `I + P @ (R-I) @ P.T`. Gate, Up, and Down remain independent.
Rank zero is identity. The source experiment's manifest, calibration, grouping,
and Full GPA checkpoint remain unchanged. New outputs live under
`<source-dir>/gpaapprox/gpaapprox_r<rotation-rank>/`; completion markers and
source fingerprints are checked independently for each layer and rotation rank.

Each rotation rank recomputes its own frequency-weighted shared bases and exact
residual SVD. Compressed checkpoints contain FP32 `P`/`R` only for non-singleton
experts, BF16 bases and residual factors, and no dense Full GPA rotations.
`rotation-rank` and residual `rank` are separate in every metric and cache path.
Dense BF16 reconstruction is used for ARC evaluation, while storage and MAC
figures describe the factorized representation. Actual factorized expert FFN
latency is measured separately by `benchmark-forward`.

```bash
COMMON=(
  --source-dir results/global_expert_alignment/olmoe_instruct_v2
  --output-dir results/global_expert_alignment/olmoe_instruct_v2/gpaapprox
  --methods gpaapprox --layers all
  --rotation-ranks 0,16,32,64,128,256,512
  --ranks 0,64,128,256
  --device cuda --resume
)
.venv/bin/python scripts/QJL/run_global_gpa_approx.py --mode align "${COMMON[@]}"
.venv/bin/python scripts/QJL/run_global_gpa_approx.py --mode compress "${COMMON[@]}"
.venv/bin/python scripts/QJL/run_global_gpa_approx.py --mode eval "${COMMON[@]}" \
  --task arc_easy,arc_challenge --eval-batch-size 16
.venv/bin/python scripts/QJL/run_global_gpa_approx.py --mode report "${COMMON[@]}"
.venv/bin/python scripts/QJL/run_global_gpa_approx.py --mode benchmark-forward \
  "${COMMON[@]}" --benchmark-rotation-rank 64 --benchmark-residual-rank 256
```

Use `--mode sweep "${COMMON[@]}"` for the entire sequence, or add `--skip-eval`
to stop after compression. The alignment stage writes per-expert rotation
diagnostics, Q-I spectra, pairwise similarity matrices, and PNG/PDF figures.
`comparison_summary.csv` includes the source methods and all completed
approximate variants. On OLMoE layer 0 Gate expert 1, the observed Q-I energy
retention at rank 512 was only about 47.5%; inspect the alignment diagnostics
before committing to full-model compression or evaluation.
For a subset evaluation, keep the original `--ranks` list and add, for example,
`--eval-ranks 256`; the compression cache fingerprint still checks the full list.
Limited smoke tests (`--eval-limit` greater than zero) are recorded separately
from full accuracy in `comparison_summary.csv`.

### Direct rank-constrained selective GPA

`--methods gpa_direct_selective` fits a rotation budget directly on the existing
non-singleton expert set. Each Gate, Up, and Down projection has its own center,
shared across the active experts in that layer. The sorted active set fixes its
first expert at identity. The solver row-normalizes in FP32 using an epsilon of
`1e-12` and uses that expert to seed the center.

For support `P` with orthonormal columns and an orthogonal reduced rotation
`R`, the solver applies `Z + ((Z @ P) @ (R - I)) @ P.T`. It seeds the support
from a deterministic sketch of the skew cross-gradient. A symmetric Ritz
search can find reflection directions when the skew sketch has insufficient
rank. The reduced Procrustes step uses the full orthogonal group, including
reflections. The support step applies the analytical Stiefel-projected gradient,
QR retraction, and backtracking with a fresh reduced Procrustes solve for each
candidate. The initial step size multiplies the unscaled gradient. Each outer
iteration recomputes the common mean and accepts the result when the
energy-normalized global objective is nonincreasing.

Each rotation rank is optimized independently. Rank zero uses identity and skips
the solver. The fixed-anchor constraint defines a different finite-rank feasible
set from multiplying post-fit Full GPA rotations by the inverse of the anchor
rotation. Products of two rotations with a rank-`r` deviation can have
deviation rank up to `2r`. The ambient-rank test compares against a dense
Procrustes reference whose anchor is fixed throughout.

For a weight with shape `m × d`, support rank `r`, and sketch width `s`,
support initialization costs approximately `O(m d s + d s²)` per expert.
A reduced solve and an update trial each use
`O(m d r + (m + d) r² + r³)` work, with the number of trials bounded by
the inner-iteration and line-search limits. For an expert chunk of size `c`,
working memory scales as `O(c m d + m d + (m + d) s + s²)` plus library SVD
workspace. Normalized weights and inter-iteration factors are staged on CPU.
A CUDA out-of-memory error identifies the layer, projection, and rank and
suggests a smaller expert chunk.

Compression applies the fitted FP32 factors to the original weights and
uses the existing BF16 shared-base and residual checkpoints. ARC evaluation
runs on dense BF16 reconstructed weights. `benchmark-forward` reports
factorized and dense forward times separately.

The default output directory is `<source-dir>/gpa_direct_selective`.
It contains the scoped cosine and compression CSVs, optimization profile,
objective history, rotation diagnostics, and comparison figures.
Cosine retention reads the Selective Full GPA diagnostic matrices if present.
Missing references or incomparable evaluation conditions appear as N/A.
The solver and its resume fingerprints are independent of Full GPA caches.

A short CUDA check on the local OLMoE cache runs a single layer without ARC
evaluation:

```bash
.venv/bin/python scripts/QJL/run_global_gpa_approx.py \
  --mode sweep --source-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --methods gpa_direct_selective --layers 0 --rotation-ranks 0,16 --ranks 128 \
  --device cuda --direct-outer-iters 2 --direct-inner-iters 2 --skip-eval --resume \
  --output-dir /tmp/qjl-direct-gpa-smoke
```

For a production sweep, use `--layers all --rotation-ranks 0,16,32,64,128,256,512`,
the default solver settings, and `--task arc_easy,arc_challenge --eval-batch-size 16`.
Use the default output directory or a fresh output path for those settings.

#### Batched Direct GPA execution

The sequential backend remains the default. Its existing caches still resume
under `--direct-backend sequential`. The batched backend has a separate
algorithm fingerprint and defaults to the `gpa_direct_selective_batched`
output directory. Keep the backend and execution options consistent when
resuming or running a later stage.

The batched solver holds one center of shape `[m, d]` through an entire outer
iteration. In each non-anchor batch it uses `Z [B, m, d]`, `P [B, d, r]`,
`R [B, r, r]`, and a reduced cross matrix `[B, r, r]`. It batches the
matrix-free skew initialization, reduced SVD, gradient, and thin QR. Each
expert draws the same shape of random sketch in the same order as the
sequential backend. The projection-wide rollback and all default optimization
parameters are shared with the sequential algorithm.

`--direct-expert-chunk-size` is the requested number of concurrent non-anchor
experts. Compact line search gathers only unresolved experts.
`--direct-line-search-mode masked` retains the fixed batch shape for comparison
and masks every state update. Both use FP64 loss reductions and the same
per-expert acceptance rule. An odd rank can cut a nearly tied skew singular
pair, and CUDA kernels and SVD drivers can choose different bases within such
a pair. Compare aligned weights, objective, and reconstruction as well as
support projectors.

`--direct-memory-mode resident` keeps normalized weights and current factors
on the GPU for the current projection. Staged mode transfers one batch per
outer pass and preserves accepted factors on the host. Auto mode prefers
resident for a given batch size and tries staged before reducing the batch.
It estimates the normalized weights, old and candidate factors, loss and
gradient buffers, and QR/SVD workspace against available memory and
`--gpu-memory-fraction`. A CUDA OOM restarts the projection with the same
seed and a smaller batch. A failed or nonfinite CUDA SVD is retried with
`gesvd` on the failing batch or affected subset. Forced CUDA runs stay on
CUDA.

`direct_backend_profile.csv` records actual batch and memory mode, update and
fallback counts, and allocator peaks. `alignment_seconds` is CPU wall time for
the fit, including normalization, transfers, and OOM retries. It excludes
post-fit alignment diagnostics and compression. `gpu_stream_seconds` is CUDA
event elapsed time on the fit's stream, which can include time between kernel
launches. `transfer_seconds` is the sum of stream intervals around copies.
`initialization_seconds` is host wall time and
`initialization_stream_seconds` is its stream interval. Detailed profiling
adds Procrustes, QR, line-search, and P-optimization stream intervals. Line
search includes QR and Procrustes calls, and P optimization includes line
search. These nested intervals should not be summed. Detailed event timings
are resolved at the end of a fit. CUDA linear algebra and compact-mask
selection can still synchronize internally. Sequential timing retains its existing
wall-time definitions, and unavailable metrics from legacy caches are blank.

Run a single-layer CUDA smoke with explicit short iteration limits:

```bash
.venv/bin/python scripts/QJL/run_global_gpa_approx.py \
  --mode sweep --source-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --methods gpa_direct_selective --layers 0 --rotation-ranks 0,16 --ranks 128 \
  --device cuda --direct-backend batched --direct-memory-mode auto \
  --direct-expert-chunk-size 32 --svd-driver gesvd \
  --direct-outer-iters 2 --direct-inner-iters 2 --skip-eval --resume \
  --output-dir /tmp/qjl-direct-batched-smoke
```

Compare execution settings with one warmup, two repeats, and an optional
BF16 reconstruction check outside fit timing:

```bash
.venv/bin/python scripts/QJL/benchmark_direct_gpa.py \
  --source-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --output-dir /tmp/qjl-direct-gpa-benchmark \
  --layer 0 --projections gate up down --ranks 256 --residual-rank 128 \
  --scenarios sequential batched:4:staged batched:16:resident batched:32:auto \
    batched:32:resident:gesvdj batched:32:resident:gesvd:masked
```

Use the default iteration limits for a full sweep:

```bash
.venv/bin/python scripts/QJL/run_global_gpa_approx.py \
  --mode sweep --source-dir results/global_expert_alignment/olmoe_instruct_v2 \
  --methods gpa_direct_selective --layers all \
  --rotation-ranks 0,16,32,64,128,256,512 --ranks 128 --device cuda \
  --direct-backend batched --direct-memory-mode auto \
  --direct-expert-chunk-size 32 --svd-driver gesvd \
  --task arc_easy,arc_challenge --eval-batch-size 16 \
  --output-dir results/global_expert_alignment/olmoe_instruct_v2/gpa_direct_selective_batched \
  --resume
```

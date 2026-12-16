# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/dev/QJLdecomposition/results/olmoe/casee_loco_k4_q256/checkpoint`

Calibrated layer count: 16

Per-expert records: 12288

Compression time across completed layers: 4534.4 s.
Peak GPU allocation during compression: 3180713472 bytes.
Peak GPU reserved during compression: 3231711232 bytes.
Peak CPU RSS during compression: 11386765312 bytes.
Selected covariance cache bytes: 42950988776.

Calibration backend: layerwise.
Calibration cache bytes: 43485808912.

| Compression stage | Seconds |
|---|---:|
| checkpoint_io_seconds | 11.243 |
| loco_fitting_seconds | 2208.854 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.2459 | 0.2683 | 2436965080 | 3.026 |
| E | 0.2960 | 0.3095 | 3645021080 | 4.526 |

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

LoCO base metrics use the stored binary base and fitted row scale. Final metrics also include the BF16 residual. Held-out projection errors use routed input covariances. SwiGLU errors use a shared cache of the first 128 valid routed inputs per expert.
Spectrum retention is relative to residual energy. Normalized tail energy is relative to the original weight or routed activation energy. Group, projection and global summaries use arithmetic means of available expert rows.
Rotation factors are shared on disk across residual ranks. Per-variant BPW charges the actual rotation shard and the selected base and factor shards once.

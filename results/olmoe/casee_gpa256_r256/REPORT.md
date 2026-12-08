# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/olmoe/casee_gpa256_r256/checkpoint`

Calibrated layer count: 16

Per-expert records: 3072

Compression time across completed layers: 3230.2 s.
Peak GPU allocation during compression: 15765173760 bytes.
Peak CPU RSS during compression: 6406692864 bytes.
Selected covariance cache bytes: 42950982440.

Calibration backend: layerwise.
Calibration cache bytes: 42950984523.

| Compression stage | Seconds |
|---|---:|
| checkpoint_io_seconds | 8.707 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.4823 | 0.4761 | 7268192441 | 9.025 |

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

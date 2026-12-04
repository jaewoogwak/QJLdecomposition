# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/activation_bundle/casee_full_gpa_r256/checkpoint`

Calibrated layer count: 24

Per-expert records: 4320

Compression time across completed layers: 20295.4 s.
Peak GPU allocation during compression: 30812544512 bytes.
Peak CPU RSS during compression: 7513227264 bytes.
Selected covariance cache bytes: 71158212024.

| Compression stage | Seconds |
|---|---:|
| checkpoint_io_seconds | 29.834 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.5324 | 0.5407 | 32874565102 | 21.112 |

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

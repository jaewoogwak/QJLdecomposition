# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/activation_bundle/casee_full_gpa_binary_r0/checkpoint`

Calibrated layer count: 24

Per-expert records: 4320

Compression time across completed layers: 18519.4 s.
Peak GPU allocation during compression: 30341371904 bytes.
Peak CPU RSS during compression: 7774273536 bytes.
Selected covariance cache bytes: 71158212024.

Calibration backend: layerwise.
Calibration cache bytes: 71158214679.

| Compression stage | Seconds |
|---|---:|
| checkpoint_io_seconds | 29.413 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.2902 | 0.3051 | 25230299045 | 16.203 |

Case E stores refined shared packed sketches, expert scales, alignment rotations (no residual correction). Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

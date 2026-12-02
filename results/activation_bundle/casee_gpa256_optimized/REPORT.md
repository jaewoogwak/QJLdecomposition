# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/activation_bundle/casee_gpa256_optimized/checkpoint`

Calibrated layer count: 24

Per-expert records: 4320

Compression time across completed layers: 5081.9 s.
Peak GPU allocation during compression: 30735605248 bytes.
Peak CPU RSS during compression: 6358671360 bytes.
Selected covariance cache bytes: 71158212024.

Calibration backend: layerwise.
Calibration cache bytes: 71158214695.

| Compression stage | Seconds |
|---|---:|
| checkpoint_io_seconds | 10.210 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.5077 | 0.5091 | 11483611600 | 7.375 |

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

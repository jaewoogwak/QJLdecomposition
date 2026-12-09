# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/dev/QJLdecomposition/results/olmoe/casee_full_gpa_r256/checkpoint`

Calibrated layer count: 16

Per-expert records: 3072

Compression time across completed layers: 23991.6 s.
Peak GPU allocation during compression: 13250045952 bytes.
Peak CPU RSS during compression: 11828137984 bytes.
Selected covariance cache bytes: 42950982440.

Calibration backend: layerwise.
Calibration cache bytes: 42950984538.

| Compression stage | Seconds |
|---|---:|
| checkpoint_io_seconds | 9.829 |

Evaluation has not been run.

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

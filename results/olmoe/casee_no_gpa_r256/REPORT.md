# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/dev/QJLdecomposition/results/olmoe/casee_no_gpa_r256/checkpoint`

Calibrated layer count: 16

Per-expert records: 3072

Compression time across completed layers: 613.5 s.
Peak GPU allocation during compression: 15436851200 bytes.
Peak CPU RSS during compression: 10812059648 bytes.
Selected covariance cache bytes: 42950982440.

Calibration backend: layerwise.
Calibration cache bytes: 42950984538.

| Compression stage | Seconds |
|---|---:|
| base_voting_and_scale_seconds | 15.580 |
| bit_refinement_seconds | 66.105 |
| checkpoint_io_seconds | 2.409 |
| covariance_eigendecomposition_and_projection_seconds | 49.983 |
| covariance_eigendecomposition_seconds | 54.741 |
| covariance_transformation_seconds | 0.023 |
| encoding_and_grouping_seconds | 22.765 |
| refinement_geometry_seconds | 10.148 |
| residual_reoptimization_seconds | 9.214 |
| svd_D_seconds | 172.630 |
| svd_E_seconds | 174.769 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.4581 | 0.4674 | 5254235986 | 6.525 |

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

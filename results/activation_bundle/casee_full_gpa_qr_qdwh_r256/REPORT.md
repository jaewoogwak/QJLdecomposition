# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/activation_bundle/casee_full_gpa_qr_qdwh_r256/checkpoint`

Calibrated layer count: 24

Per-expert records: 4320

Compression time across completed layers: 1082.5 s.
Peak GPU allocation during compression: 30905737216 bytes.
Peak CPU RSS during compression: 8686346240 bytes.
Selected covariance cache bytes: 71158212024.

Calibration backend: layerwise.
Calibration cache bytes: 71158214685.

| Compression stage | Seconds |
|---|---:|
| alignment_diagnostics_seconds | 45.363 |
| alignment_seconds | 0.096 |
| base_voting_and_scale_seconds | 27.410 |
| checkpoint_io_seconds | 19.256 |
| covariance_eigendecomposition_and_projection_seconds | 2.986 |
| covariance_eigendecomposition_seconds | 90.490 |
| covariance_transformation_seconds | 2.034 |
| encoding_and_grouping_seconds | 24.790 |
| gpa_fitting_seconds | 19.999 |
| refinement_geometry_seconds | 6.499 |
| residual_reoptimization_seconds | 5.243 |
| svd_D_seconds | 401.990 |
| svd_E_seconds | 404.182 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.5046 | 0.5072 | 32874565301 | 21.112 |

Case E stores refined shared packed sketches, expert scales, alignment rotations, and low-rank factors. Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

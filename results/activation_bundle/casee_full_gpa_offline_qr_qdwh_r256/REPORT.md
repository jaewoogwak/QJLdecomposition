# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/activation_bundle/casee_full_gpa_offline_qr_qdwh_r256/checkpoint`

Calibrated layer count: 24

Per-expert records: 4320

Compression time across completed layers: 3193.7 s.
Peak GPU allocation during compression: 33908536832 bytes.
Peak CPU RSS during compression: 9561493504 bytes.
Selected covariance cache bytes: 71158212024.

Calibration backend: layerwise.
Calibration cache bytes: 71158214685.

| Compression stage | Seconds |
|---|---:|
| alignment_diagnostics_seconds | 40.034 |
| alignment_seconds | 0.112 |
| base_voting_and_scale_seconds | 29.316 |
| bit_refinement_seconds | 247.338 |
| checkpoint_io_seconds | 8.088 |
| covariance_eigendecomposition_and_projection_seconds | 57.671 |
| covariance_eigendecomposition_seconds | 90.373 |
| covariance_transformation_seconds | 2.021 |
| encoding_and_grouping_seconds | 35.376 |
| gpa_fitting_seconds | 1131.036 |
| offline_original_svd_seconds | 399.710 |
| refinement_geometry_seconds | 6.461 |
| residual_reoptimization_seconds | 17.560 |
| svd_D_seconds | 401.703 |
| svd_E_seconds | 403.946 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.4215 | 0.4118 | 8714511952 | 5.597 |

Case E stores refined shared packed sketches, expert scales, and original-space low-rank factors (no rotations). Intermediate B/D checkpoints are not saved. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

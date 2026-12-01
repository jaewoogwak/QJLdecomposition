# Activation-aware QJL binary bundling

Checkpoint: `/home/jaewoo/QJLdecomposition/results/activation_bundle/butterfly_coordinate_d1/checkpoint`

Calibrated layer count: 24

Per-expert records: 17280

Compression time across completed layers: 5237.5 s.
Peak GPU allocation during compression: 30794905600 bytes.
Peak CPU RSS during compression: 6262505472 bytes.
Selected covariance cache bytes: 71158212024.

Calibration backend: layerwise.
Calibration cache bytes: 71158214681.

| Compression stage | Seconds |
|---|---:|
| activation_aware_residual_svd_seconds | 789.539 |
| alignment_diagnostics_seconds | 858.586 |
| alignment_seconds | 1899.721 |
| base_voting_and_scale_seconds | 74.956 |
| bit_refinement_seconds | 1245.870 |
| butterfly_backward_seconds | 0.000 |
| butterfly_coordinate_update_seconds | 1021.627 |
| butterfly_forward_seconds | 0.000 |
| butterfly_loss_seconds | 11.310 |
| butterfly_optimizer_update_seconds | 0.000 |
| checkpoint_io_seconds | 12.275 |
| covariance_eigendecomposition_and_projection_seconds | 106.397 |
| covariance_eigendecomposition_seconds | 89.061 |
| covariance_transformation_seconds | 14.060 |
| encoding_and_grouping_seconds | 216.486 |
| refinement_geometry_seconds | 6.621 |
| residual_reoptimization_seconds | 409.756 |
| svd_D_seconds | 393.528 |
| svd_E_seconds | 396.010 |

| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |
|---|---:|---:|---:|---:|
| E | 0.2319 | 0.2606 | 8886525755 | 5.707 |

A and B contain packed group sketches and expert scales only. C and D use B's base; E uses a refined code. Calibration cache bytes are excluded from inference checkpoint bytes. Original checkpoint bytes count the whole BF16 model, while compressed checkpoint bytes count routed weights of selected layers.

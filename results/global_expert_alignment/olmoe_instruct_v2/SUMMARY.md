# Global expert alignment and decomposition

Model: `/home/jaewoo/models/OLMoE-1B-7B-0125-Instruct`

## Downstream and storage

| method | rank | arc_easy_acc | arc_easy_acc_norm | arc_challenge_acc | arc_challenge_acc_norm | average_accuracy | average_acc_norm | effective_bpw | compression_ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | pending | pending | pending | pending | pending | pending | pending | pending |
| none | 256 | pending | pending | pending | pending | pending | pending | 11.107 | 1.4405 |
| permutation | 256 | pending | pending | pending | pending | pending | pending | pending | pending |
| gpa256 | 256 | pending | pending | pending | pending | pending | pending | pending | pending |
| gpafull | 256 | pending | pending | pending | pending | pending | pending | pending | pending |

## Alignment diagnostics

| method | rank | alignment_before_cosine | alignment_after_cosine | alignment_before_cka | alignment_after_cka | alignment_before_frobenius | alignment_after_frobenius | alignment_before_distance_fixed_center | alignment_after_distance_fixed_center | alignment_before_distance_own_center | alignment_after_distance_own_center | alignment_before_left_topk | alignment_after_left_topk | alignment_before_right_topk | alignment_after_right_topk | alignment_seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| none | 256 | 0.0016977 | 0.0016977 | 0.42739 | 0.42739 | 33.082 | 33.082 | 23.201 | 23.201 | 23.201 | 23.201 | 0.034228 | 0.034228 | 0.031977 | 0.031977 | 0 |
| permutation | 256 | 0.0016977 | 0.0083317 | 0.42739 | 0.43083 | 33.082 | 32.97 | 23.201 | 23.54 | 23.201 | 23.123 | 0.034228 | 0.03685 | 0.031977 | 0.032772 | 52.028 |
| gpa256 | 256 | 0.0016977 | 0.21164 | 0.42739 | 0.42739 | 33.082 | 29.387 | 23.201 | 23.477 | 23.201 | 20.61 | 0.034228 | 0.035858 | 0.031977 | 0.052425 | 2157.7 |
| gpafull | 256 | 0.0016977 | 0.68425 | 0.42739 | 0.42739 | 33.082 | 17.883 | 23.201 | 23.311 | 23.201 | 12.529 | 0.034228 | 0.037445 | 0.031977 | 0.056164 | 3396.6 |

## Base and residual errors

| method | rank | all_base_calibration_l2_fp32 | all_base_calibration_l2_bf16 | all_base_heldout_l2_fp32 | all_base_heldout_l2_bf16 | all_calibration_base_ffn_relative_l2 | all_residual_norm_ratio | all_energy_retention | all_svd_truncation_relative_original | all_theoretical_calibration_l2_fp32 | all_final_calibration_l2_bf16 | all_final_heldout_l2_bf16 | all_heldout_final_ffn_relative_l2 | non_singleton_final_calibration_l2_bf16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| none | 256 | 0.49246 | pending | 0.49291 | pending | 0.51745 | 0.50947 | 0.77626 | 0.33474 | 0.28636 | 0.28636 | 0.28658 | 0.44772 | 0.55298 |
| permutation | 256 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| gpa256 | 256 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| gpafull | 256 | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

## Group-size means

| Method | Rank | Group size | Residual norm | Energy retained | Final calibration L2 (BF16) | Final held-out L2 (BF16) |
|---|---:|---:|---:|---:|---:|---:|
| none | 256 | 1 | 0.0 | 1.0 | 0.0 | 0.0 |
| none | 256 | 2 | 0.7073295017083486 | 0.5829144219557444 | 0.38599494347969693 | 0.3848444844285647 |
| none | 256 | 32 | 0.9870758106311163 | 0.5812562461942434 | 0.5423168699877957 | 0.5429077177929381 |
| none | 256 | 33 | 0.9860651026470493 | 0.5656586208628485 | 0.5563899681523994 | 0.5567998393918528 |

Layer/projection means: `compression_aggregate.csv`; per-expert center distances: alignment NPZ and CSV files.


Dense BF16 reconstruction is used for evaluation. BPW counts the compressed base, low-rank factors, and GPA rotations, not dense evaluation weights.

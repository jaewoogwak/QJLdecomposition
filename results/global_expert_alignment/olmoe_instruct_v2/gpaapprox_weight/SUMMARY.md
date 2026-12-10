# Weight-aware Approximate Full GPA

Source: `/home/jaewoo/dev/QJLdecomposition/results/global_expert_alignment/olmoe_instruct_v2`

Dense BF16 reconstruction is used for downstream evaluation. Rotation storage and MACs describe factorized inference.

Fixed-center distances use the original expert-weight mean. Legacy approximate GPA distances to the aligned mean are labeled separately.

| Method | Rotation rank | Residual rank | Layers | BPW | Held-out L2 | ARC-E | ARC-C |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpaapprox_weight_r0 | 0 | 128 | 16 | 9.5674 | 0.3533 | 0.5981 | 0.3439 |
| gpaapprox_weight_r16 | 16 | 128 | 16 | 9.7859 | 0.3536 | 0.5993 | 0.3413 |
| gpaapprox_weight_r32 | 32 | 128 | 16 | 10.0084 | 0.3541 | 0.5960 | 0.3362 |
| gpaapprox_weight_r64 | 64 | 128 | 16 | 10.4657 | 0.3554 | 0.5783 | 0.3311 |
| gpaapprox_weight_r128 | 128 | 128 | 16 | 11.4290 | 0.3545 | 0.5842 | 0.3370 |
| gpaapprox_weight_r256 | 256 | 128 | 16 | 13.5505 | 0.3395 | 0.6145 | 0.3439 |
| gpaapprox_weight_r512 | 512 | 128 | 16 | 18.5726 | 0.2867 | 0.6641 | 0.3712 |
| gpaapprox_r0 | 0 | 128 | 16 | 9.5674 | 0.3533 | 0.5981 | 0.3439 |
| gpaapprox_r16 | 16 | 128 | 16 | 9.7859 | 0.3533 | 0.5896 | 0.3345 |
| gpaapprox_r32 | 32 | 128 | 16 | 10.0084 | 0.3531 | 0.5951 | 0.3439 |
| gpaapprox_r64 | 64 | 128 | 16 | 10.4657 | 0.3523 | 0.5981 | 0.3319 |
| gpaapprox_r128 | 128 | 128 | 16 | 11.4290 | 0.3494 | 0.5960 | 0.3319 |
| gpaapprox_r256 | 256 | 128 | 16 | 13.5505 | 0.3389 | 0.6010 | 0.3422 |
| gpaapprox_r512 | 512 | 128 | 16 | 18.5726 | 0.3059 | 0.6330 | 0.3532 |
| original |  | 0 | 16 | pending | pending | 0.7630 | 0.4744 |
| none |  | 128 | 16 | 9.5674 | pending | 0.5981 | 0.3439 |
| permutation |  | 128 | 16 | 9.5674 | pending | 0.5821 | 0.3430 |
| gpa256 |  | 128 | 16 | 13.0309 | pending | 0.6473 | 0.3558 |
| gpafull | dense | 128 | 16 | 34.5049 | pending | 0.7378 | 0.4343 |

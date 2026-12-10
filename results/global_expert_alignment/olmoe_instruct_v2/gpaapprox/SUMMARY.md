# Approximate Full GPA

Source: `/home/jaewoo/dev/QJLdecomposition/results/global_expert_alignment/olmoe_instruct_v2`

Dense BF16 reconstruction is used for downstream evaluation. Rotation storage and MACs describe factorized inference.

| Method | Rotation rank | Residual rank | Layers | BPW | Held-out L2 | ARC-E | ARC-C |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpaapprox_r0 | 0 | 128 | 16 | pending | pending | pending | pending |
| gpaapprox_r16 | 16 | 128 | 16 | pending | pending | pending | pending |
| gpaapprox_r32 | 32 | 128 | 16 | pending | pending | pending | pending |
| gpaapprox_r64 | 64 | 128 | 16 | 10.4385 | 0.3330 | pending | pending |
| gpaapprox_r128 | 128 | 128 | 16 | pending | pending | pending | pending |
| gpaapprox_r256 | 256 | 128 | 16 | pending | pending | pending | pending |
| gpaapprox_r512 | 512 | 128 | 16 | pending | pending | pending | pending |
| original |  | 0 | 16 | pending | pending | 0.7630 | 0.4744 |
| none |  | 0 | 16 | 8.0000 | pending | 0.5269 | 0.2986 |
| none |  | 64 | 16 | 8.7837 | pending | 0.5408 | 0.3089 |
| none |  | 128 | 16 | 9.5674 | pending | 0.5981 | 0.3439 |
| none |  | 256 | 16 | 11.1348 | pending | 0.6772 | 0.3908 |
| permutation |  | 0 | 16 | 8.0000 | pending | 0.5206 | 0.2918 |
| permutation |  | 64 | 16 | 8.7837 | pending | 0.5501 | 0.3029 |
| permutation |  | 128 | 16 | 9.5674 | pending | 0.5821 | 0.3430 |
| permutation |  | 256 | 16 | 11.1348 | pending | 0.6789 | 0.3865 |
| gpa256 |  | 0 | 16 | 11.4635 | pending | 0.5261 | 0.2995 |
| gpa256 |  | 64 | 16 | 12.2472 | pending | 0.5901 | 0.3396 |
| gpa256 |  | 128 | 16 | 13.0309 | pending | 0.6473 | 0.3558 |
| gpa256 |  | 256 | 16 | 14.5983 | pending | 0.7033 | 0.3746 |
| gpafull | dense | 0 | 16 | 32.9375 | pending | 0.5951 | 0.3379 |
| gpafull | dense | 64 | 16 | 33.7212 | pending | 0.7062 | 0.4087 |
| gpafull | dense | 128 | 16 | 34.5049 | pending | 0.7378 | 0.4343 |
| gpafull | dense | 256 | 16 | 36.0723 | pending | 0.7475 | 0.4394 |

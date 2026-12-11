# Weight-aware Approximate Selective Full GPA

Source: `/home/jaewoo/dev/QJLdecomposition/results/global_expert_alignment/olmoe_instruct_v2`

Dense BF16 reconstruction is used for downstream evaluation. Rotation storage and MACs describe factorized inference.

Full GPA fits one center per layer and projection across all non-singleton experts. Cosine retention uses this selective Full GPA reference. Singleton weights enter all-expert metrics in their original coordinates.

See `selective_alignment_profile.csv` for expert counts and timings. Full GPA and shared approximation timings are reused across rank rows.

| Method | Rotation rank | Residual rank | Layers | BPW | Held-out L2 | ARC-E | ARC-C |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpaapprox_weight_selective_r0 | 0 | 128 | 16 | 9.5674 | 0.3533 | 0.5981 | 0.3439 |
| gpaapprox_weight_selective_r16 | 16 | 128 | 16 | 9.7805 | 0.3535 | 0.5888 | 0.3336 |
| gpaapprox_weight_selective_r32 | 32 | 128 | 16 | 9.9977 | 0.3540 | 0.5989 | 0.3353 |
| gpaapprox_weight_selective_r64 | 64 | 128 | 16 | 10.4438 | 0.3550 | 0.6002 | 0.3558 |
| gpaapprox_weight_selective_r128 | 128 | 128 | 16 | 11.3835 | 0.3533 | 0.5905 | 0.3353 |
| gpaapprox_weight_selective_r256 | 256 | 128 | 16 | 13.4531 | 0.3371 | 0.6166 | 0.3353 |
| gpaapprox_weight_selective_r512 | 512 | 128 | 16 | 18.3525 | 0.2835 | 0.6490 | 0.3729 |
| original |  | 0 | 16 | pending | pending | 0.7630 | 0.4744 |
| none |  | 128 | 16 | 9.5674 | pending | 0.5981 | 0.3439 |
| permutation |  | 128 | 16 | 9.5674 | pending | 0.5821 | 0.3430 |
| gpa256 |  | 128 | 16 | 13.0309 | pending | 0.6473 | 0.3558 |
| gpafull | dense | 128 | 16 | 34.5049 | pending | 0.7378 | 0.4343 |

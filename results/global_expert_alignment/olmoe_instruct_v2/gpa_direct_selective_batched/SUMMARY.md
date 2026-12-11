# Direct Rank-constrained Selective GPA

Each projection has a fixed first active anchor and one center shared by the non-singleton experts.
The objective uses row-normalized weights. Compression applies FP32 rotation factors to original weights.
Evaluation uses dense BF16 reconstruction. Factorized latency is available through benchmark-forward.
Cosine retention uses the saved Selective Full GPA reference. N/A denotes missing or undefined values.
Total alignment time for historical approximation methods covers the saved Full GPA and measured approximation stages. Shared work is charged once per rank for a stand-alone comparison.

| Method | Rotation rank | Residual rank | Layers | Non-singleton cosine | Retention | BPW | ARC-E | ARC-C | Average |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpa_direct_selective_r0 | 0 | 128 | 16 | 0.0016 | 0.0000 | 9.5674 | 0.5981 | 0.3439 | 0.4710 |
| gpa_direct_selective_r16 | 16 | 128 | 16 | 0.0235 | 0.0313 | 9.7805 | 0.6006 | 0.3498 | 0.4752 |
| gpa_direct_selective_r32 | 32 | 128 | 16 | 0.0427 | 0.0590 | 9.9977 | 0.6023 | 0.3464 | 0.4743 |
| gpa_direct_selective_r64 | 64 | 128 | 16 | 0.0789 | 0.1111 | 10.4438 | 0.5989 | 0.3319 | 0.4654 |
| gpa_direct_selective_r128 | 128 | 128 | 16 | 0.1476 | 0.2096 | 11.3835 | 0.6250 | 0.3404 | 0.4827 |
| gpa_direct_selective_r256 | 256 | 128 | 16 | 0.2764 | 0.3947 | 13.4531 | 0.6423 | 0.3549 | 0.4986 |
| gpa_direct_selective_r512 | 512 | 128 | 16 | 0.4926 | 0.7052 | 18.3525 | 0.6953 | 0.3976 | 0.5464 |
| original |  | 0 | 16 | 0.0016 | 0.0000 | N/A | 0.7630 | 0.4744 | 0.6187 |
| none | 0 | 128 | 16 | 0.0016 | 0.0000 | 9.5674 | 0.5981 | 0.3439 | 0.4710 |
| permutation |  | 128 | 16 | 0.0062 | 0.0066 | 9.5674 | 0.5821 | 0.3430 | 0.4625 |
| gpa256 | 256 | 128 | 16 | 0.2111 | 0.3009 | 13.0309 | 0.6473 | 0.3558 | 0.5016 |
| gpafull | dense | 128 | 16 | 0.6931 | 0.9933 | 34.5049 | 0.7378 | 0.4343 | 0.5860 |
| gpaapprox_r0 | 0 | 128 | 16 | 0.0016 | 0.0000 | 9.5674 | 0.5981 | 0.3439 | 0.4710 |
| gpaapprox_r16 | 16 | 128 | 16 | 0.0020 | 0.0006 | 9.7859 | 0.5896 | 0.3345 | 0.4621 |
| gpaapprox_r32 | 32 | 128 | 16 | 0.0030 | 0.0020 | 10.0084 | 0.5951 | 0.3439 | 0.4695 |
| gpaapprox_r64 | 64 | 128 | 16 | 0.0065 | 0.0070 | 10.4657 | 0.5981 | 0.3319 | 0.4650 |
| gpaapprox_r128 | 128 | 128 | 16 | 0.0199 | 0.0263 | 11.4290 | 0.5960 | 0.3319 | 0.4639 |
| gpaapprox_r256 | 256 | 128 | 16 | 0.0693 | 0.0973 | 13.5505 | 0.6010 | 0.3422 | 0.4716 |
| gpaapprox_r512 | 512 | 128 | 16 | 0.2243 | 0.3199 | 18.5726 | 0.6330 | 0.3532 | 0.4931 |
| gpaapprox_weight_r0 | 0 | 128 | 16 | 0.0016 | 0.0000 | 9.5674 | 0.5981 | 0.3439 | 0.4710 |
| gpaapprox_weight_r16 | 16 | 128 | 16 | 0.0053 | 0.0053 | 9.7859 | 0.5993 | 0.3413 | 0.4703 |
| gpaapprox_weight_r32 | 32 | 128 | 16 | 0.0096 | 0.0115 | 10.0084 | 0.5960 | 0.3362 | 0.4661 |
| gpaapprox_weight_r64 | 64 | 128 | 16 | 0.0221 | 0.0295 | 10.4657 | 0.5783 | 0.3311 | 0.4547 |
| gpaapprox_weight_r128 | 128 | 128 | 16 | 0.0591 | 0.0826 | 11.4290 | 0.5842 | 0.3370 | 0.4606 |
| gpaapprox_weight_r256 | 256 | 128 | 16 | 0.1613 | 0.2293 | 13.5505 | 0.6145 | 0.3439 | 0.4792 |
| gpaapprox_weight_r512 | 512 | 128 | 16 | 0.3931 | 0.5622 | 18.5726 | 0.6641 | 0.3712 | 0.5177 |
| gpaapprox_weight_selective_r0 | 0 | 128 | 16 | 0.0016 | 0.0000 | 9.5674 | 0.5981 | 0.3439 | 0.4710 |
| gpaapprox_weight_selective_r16 | 16 | 128 | 16 | 0.0067 | 0.0073 | 9.7805 | 0.5888 | 0.3336 | 0.4612 |
| gpaapprox_weight_selective_r32 | 32 | 128 | 16 | 0.0122 | 0.0152 | 9.9977 | 0.5989 | 0.3353 | 0.4671 |
| gpaapprox_weight_selective_r64 | 64 | 128 | 16 | 0.0267 | 0.0360 | 10.4438 | 0.6002 | 0.3558 | 0.4780 |
| gpaapprox_weight_selective_r128 | 128 | 128 | 16 | 0.0664 | 0.0930 | 11.3835 | 0.5905 | 0.3353 | 0.4629 |
| gpaapprox_weight_selective_r256 | 256 | 128 | 16 | 0.1713 | 0.2437 | 13.4531 | 0.6166 | 0.3353 | 0.4760 |
| gpaapprox_weight_selective_r512 | 512 | 128 | 16 | 0.4028 | 0.5763 | 18.3525 | 0.6490 | 0.3729 | 0.5109 |

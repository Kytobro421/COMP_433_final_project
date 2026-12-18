# Challenge 2 comparison

## Full 10-seed comparison

| Configuration | Accuracy mean (%) | Accuracy std (%) | Training mean (s) | Training std (s) | Inference mean (ms/image) | Inference std (ms/image) |
|---|---:|---:|---:|---:|---:|---:|
| vit_linear_probe | 98.96 | 0.69 | 4.14 | 0.90 | 3.85 | 0.36 |
| vit_partial_ft | 99.17 | 0.48 | 4.61 | 0.81 | 3.71 | 0.30 |
| convnext_linear_probe | 99.30 | 0.45 | 13.01 | 1.79 | 12.81 | 1.60 |

## Focused ablations

| Configuration | Accuracy mean (%) | Accuracy std (%) | Training mean (s) | Training std (s) | Inference mean (ms/image) | Inference std (ms/image) |
|---|---:|---:|---:|---:|---:|---:|
| vit_linear_lr_3e-4 | 95.67 | 2.45 | 2.26 | 0.18 | 2.38 | 0.74 |
| vit_linear_lr_1e-3 | 98.96 | 0.69 | 2.26 | 0.19 | 2.13 | 0.10 |
| vit_partial_backbone_lr_1e-5 | 98.97 | 0.70 | 2.57 | 0.09 | 2.08 | 0.04 |
| vit_partial_backbone_lr_1e-4 | 99.17 | 0.48 | 2.55 | 0.06 | 2.10 | 0.05 |
| vit_partial_no_augment | 99.17 | 0.48 | 2.77 | 0.11 | 2.33 | 0.14 |
| vit_partial_augment | 99.10 | 0.68 | 3.10 | 0.09 | 2.44 | 0.08 |

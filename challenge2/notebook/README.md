# COMP 433 — Challenge 2: linear probe, LP-FT and larger backbones (notebook)

Binary classification of two CIFAR-10 classes from 50 training images per class, using models pretrained on
external data. In the team report this notebook provides **Method 3 (LP-FT)** and **Method 4 (larger backbones and
feature ensembles)**; Methods 1–2 (linear probe, partial fine-tuning) are the scripts in `challenge2/` above.
The notebook also re-runs a linear probe and plain fine-tuning under its own setup, as baselines for Methods 3–4. No model or image used here comes from CIFAR-10 other than the 100 training images of each instance.

## Methods

| ID | Method | Idea |
|---|---|---|
| — | Testbed baseline | Frozen ViT-Tiny + new linear head trained with AdamW for 10 epochs (exact copy of the provided testbed). |
| C2-A | Linear probe | Frozen ViT-Tiny features → standardised logistic regression, `C` chosen by 5-fold CV inside the 100 training images, flip-augmented features. Also compared: linear SVM, kNN, nearest centroid, fixed `C` values. |
| C2-B | Fine-tuning + LP-FT | Unfreeze the last *k* ∈ {0, 2, 4, 12} transformer blocks of ViT-Tiny; separate head/backbone learning rates, one-cycle schedule, flip + crop augmentation. **LP-FT** (Kumar et al., 2022) initialises the head from the fitted linear probe before fine-tuning. |
| C2-C | Larger backbones + ensemble | Linear probe on ViT-S, ViT-B and ConvNeXt-T features, and on concatenated features (ViT-B + ConvNeXt-T, all four). |

### Pretrained checkpoints (timm)

| Key | Checkpoint | Params | Pretraining data |
|---|---|---|---|
| `vit_tiny` | `vit_tiny_patch16_224.augreg_in21k_ft_in1k` | 5.7M | ImageNet-21k → ImageNet-1k |
| `vit_small` | `vit_small_patch16_224.augreg_in21k_ft_in1k` | 22M | ImageNet-21k → ImageNet-1k |
| `vit_base` | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | 86M | ImageNet-21k → ImageNet-1k |
| `convnext_tiny` | `convnext_tiny.fb_in22k_ft_in1k` | 28M | ImageNet-22k → ImageNet-1k |

Each model uses its own timm preprocessing (`resolve_model_data_config` + `create_transform`, resize to 224×224).

## Validation

- **Development:** 30 instances generated exactly like the provided testbed (`split_indices`, seeds 0–29):
  2 random classes, 50 training + 350 validation images per class, all from the CIFAR-10 *training* set.
  The official test set is never used during development.
- **Pair-type weighting:** pairs of two animals or two vehicles ("same-type", e.g. cat–dog) are much harder.
  A random pair is same-type with probability 21/45 ≈ 0.47, but only 7 of the 30 dev seeds are. Methods are
  compared on `0.47 · mean(same-type) + 0.53 · mean(cross-type)`.
- **Hyperparameters of sklearn classifiers** are chosen by 5-fold CV inside each instance's 100 training images.
- **Feature caching:** frozen-backbone sweeps reuse cached features (allowed by the project instructions). The
  same methods were also run end-to-end on 5 seeds for timing; accuracy matched the cached runs exactly.
- **Final model selection** is a fixed rule applied to dev results before the test set is loaded:
  *best* = highest weighted dev accuracy (ties within 0.1 points go to the cheaper method);
  *fast alternative* = cheapest method within 0.5 points of the best; plus the testbed baseline.

## Development results (30 instances, Tesla T4)

Accuracy in %. Train = fit on 100 images incl. loading the checkpoint; infer = per image incl. preprocessing.
Timing for frozen-feature methods comes from end-to-end runs on 5 seeds.

| Method | Mean ± std | Same-type | Cross-type | Weighted | Train (s) | Infer (ms/img) |
|---|---|---|---|---|---|---|
| Testbed: frozen ViT-Tiny + SGD head | 98.08 ± 3.17 | 94.20 | 99.26 | 96.90 | 1.66 | 3.34 |
| C2-A ViT-Tiny + logreg | 98.54 ± 2.67 | 95.47 | 99.47 | 97.60 | 0.83 | 2.97 |
| C2-A ViT-Tiny + kNN (k=5) | 95.30 ± 4.14 | 90.57 | 96.75 | 93.86 | — | — |
| C2-B FT last 0 blocks | 97.48 ± 3.18 | 93.67 | 98.64 | 96.32 | 1.94 | 3.12 |
| C2-B FT last 12 blocks | 98.00 ± 2.74 | 94.37 | 99.11 | 96.89 | 5.00 | 3.14 |
| C2-B LP-FT last 2 blocks | 98.30 ± 3.63 | 94.29 | 99.53 | 97.08 | 3.38 | 3.15 |
| C2-B LP-FT last 12 blocks | 98.96 ± 2.89 | 96.18 | 99.80 | 98.11 | 5.87 | 3.10 |
| C2-C ViT-S + logreg | 99.26 ± 1.46 | 97.71 | 99.73 | 98.79 | 0.89 | 3.24 |
| C2-C ViT-B + logreg | 99.56 ± 1.00 | 98.59 | 99.86 | 99.27 | 1.53 | 4.88 |
| C2-C ConvNeXt-T + logreg | 99.06 ± 2.10 | 97.14 | 99.64 | 98.47 | 1.22 | 3.97 |
| C2-C ensemble ViT-B + ConvNeXt-T | 99.53 ± 1.09 | 98.55 | 99.83 | 99.23 | 2.51 | 8.96 |
| C2-C ensemble all four | 99.57 ± 1.09 | 98.59 | 99.87 | 99.27 | 3.19 | 14.60 |

All 27 configurations: `results/dev_summary_c2.csv`; per-seed results: `results/dev_results_c2.csv`.

Main observations:
- Fine-tuning with a randomly initialised head never beats the linear probe; **LP-FT** with all 12 blocks does
  (98.11 vs 97.60), consistent with Kumar et al. (2022).
- The linear probe beats the testbed head on the same frozen features and trains in half the time.
- Larger backbones give the biggest gain, almost entirely on same-type pairs (94.2 → 98.6 from testbed to ViT-B).
- Ensembles add nothing over ViT-B alone at 2–3× the inference cost.

Selected for the final evaluation: **ViT-B + logreg** (best), **ViT-S + logreg** (fast alternative), testbed baseline.

## Final evaluation (50 official instances)

All 50 instances were evaluated for every method (100 training images, 2,000 official test images each), Tesla T4.
Each instance restarts from the pretrained checkpoint. The three methods were fixed by the selection rule above
before the test set was loaded.

| Method | Mean ± std (%) | Same-type (23 inst.) | Cross-type (27 inst.) | Train (s) | Infer (ms/img) |
|---|---|---|---|---|---|
| Testbed: frozen ViT-Tiny + SGD head | 97.17 ± 2.91 | 95.49 | 98.61 | 2.52 | 3.39 |
| **ViT-B + logreg (best)** | **99.26 ± 1.03** | **98.72** | **99.71** | 1.44 | 4.93 |
| ViT-S + logreg (fast alternative) | 98.88 ± 1.45 | 98.10 | 99.54 | 1.01 | 3.38 |

- The pair-type-weighted dev accuracy predicted the final results closely (testbed 96.90 → 97.17,
  ViT-B 99.27 → 99.26, ViT-S 98.79 → 98.88); the unweighted dev mean over-estimated the testbed by about 1 point.
- The hardest instances are the two dog–cat pairs (9 and 26): 85.1 / 86.2 for the testbed, 94.8 / 95.0 for ViT-B.

Per-instance results: `results/final_results_c2.csv`; summary: `results/final_summary_c2.csv`;
figure: `figures/fig_c2_final_instances.png`.

## How to run (Google Colab)

1. Runtime → Change runtime type → **T4 GPU**.
2. Upload `COMP433-Challenge2.ipynb` and the professor's `COMP433-Final-Project-Splits-2026.zip`
   (when running from a checkout of this repo, the notebook also finds the splits in `../../provided`).
3. In the setup cell, set `FINAL_RUN = True` to include the final evaluation (leave `False` for development only).
4. Runtime → Run all. Outputs (CSVs and figures) are zipped to `c2_outputs.zip` and downloaded.

Approximate runtime on a T4: about 1–1.5 h for all development experiments, plus about 20 min for the final
evaluation. Results are appended to `dev_results_c2.csv` after each experiment; re-running skips finished
experiments if that file is present.

Dependencies: see `requirements.txt` (`timm==1.0.30`; everything else is preinstalled on Colab).

## Files

```
challenge2/notebook/
├── COMP433-Challenge2.ipynb   all experiments, figures and the final evaluation
├── requirements.txt
├── results/                   dev and final CSVs
└── figures/                   figures used in the report
```

## References

- Dosovitskiy et al. An Image is Worth 16x16 Words. ICLR 2021.
- Steiner et al. How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers. TMLR 2022.
- Kornblith, Shlens, Le. Do Better ImageNet Models Transfer Better? CVPR 2019.
- Kumar et al. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. ICLR 2022.
- Kolesnikov et al. Big Transfer (BiT): General Visual Representation Learning. ECCV 2020.
- Liu et al. A ConvNet for the 2020s. CVPR 2022.
- Wightman. PyTorch Image Models (timm). GitHub, 2019.

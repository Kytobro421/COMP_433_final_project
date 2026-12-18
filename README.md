# COMP 433 Final Project: Learning from Limited Data (Fall 2026)
 
Binary classification of two CIFAR-10 classes from only 50 training images per class.
 
- **Challenge 1:** no external data and no pretrained models.
- **Challenge 2:** pretrained models are allowed, but none trained on CIFAR-10.
 
**Video presentation:** https://youtu.be/3ykkyZ7rSWY
**Report:** submitted as a PDF together with this code.
 
## Team
 
| Name | Student ID | Main contribution |
|---|---|---|
| Alex Luangxay | 40278361 | Challenge 2, Methods 1–2 (`challenge2/`) |
| Yifu Li | 40286100 | Challenge 2, Methods 3–4 (`challenge2/notebook/`) |
| Sheldon Z. Soudin | 40068843 | Challenge 1, scattering transform (`challenge1/scattering.py`) |
| Leon Robert-Hosein | 40092184 | Challenge 1, CNN and ViT (`challenge1/cnn.py`, `challenge1/vit.py`) |
 
## Repository structure
 
```
challenge1/          Challenge 1: ViT, CNN and scattering transform, trained from scratch
                     -> see challenge1/README.md for setup and all commands
challenge2/          Challenge 2, Methods 1–2: ViT linear probe, ViT partial fine-tuning,
                     ConvNeXt-Tiny comparison, ablations, final-split evaluation
                     -> see challenge2/README.md
challenge2/notebook/ Challenge 2, Methods 3–4: LP-FT, larger backbones (ViT-S, ViT-B,
                     ConvNeXt-T) and feature ensembles; 30-seed development protocol
                     and the final evaluation of the selected methods
                     -> see challenge2/notebook/README.md
provided/            Official final splits from the instructor (final_splits.npz), unchanged
```
 
Each folder has its own `requirements.txt` and README with the exact commands to reproduce its results. CIFAR-10 and the pretrained timm weights are downloaded automatically on first run, so they are not stored in the repository.
 
## Final results (50 official instances, 100 train / 2,000 test images each)
 
| Challenge | Method | Mean ± std accuracy (%) |
|---|---|---|
| 1 | Vision Transformer (from scratch) | 72.72 ± 9.41 |
| 1 | CNN (from scratch) | 79.89 ± 9.21 |
| 1 | Scattering transform + linear classifier | **80.33 ± 7.78** |
| 2 | Testbed / Method 1 configuration (ViT-Tiny, frozen) | 97.17 ± 2.91 |
| 2 | Method 2: ViT-Tiny partial fine-tuning | 97.43 ± 2.69 |
| 2 | Method 4: ViT-B + linear probe (best) | **99.26 ± 1.03** |
| 2 | Method 4: ViT-S + linear probe (fast) | 98.88 ± 1.45 |
 
Training and inference times are given in the report. Challenge 1 CNN/ViT were run on an Apple M1 CPU; the scattering transform and all Challenge 2 final results were run on a Tesla T4 (Google Colab).
 
## Rules followed
 
- Development and hyperparameter selection used only CIFAR-10 training images; the official test images were used once, for the final evaluation, after all choices were fixed.
- Challenge 1 uses no external data and no pretrained weights.
- Challenge 2 uses only ImageNet-pretrained timm checkpoints (ImageNet-21k/22k, fine-tuned on ImageNet-1k); none were trained on CIFAR-10.
- Every final instance starts from a freshly initialised (Challenge 1) or freshly loaded pretrained (Challenge 2) model.
 

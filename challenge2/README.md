# Challenge 2: Transfer Learning with Limited CIFAR-10 Data

This experiment compares pretrained image classifiers while limiting each seed to
50 CIFAR-10 training images from each of two selected classes. A separate set of
350 images per class from the CIFAR-10 training partition is used only for
validation and hyperparameter selection. No CIFAR-10 test images or other
CIFAR-10 training images are used.

The ViT checkpoint follows the project testbed:
`vit_tiny_patch16_224.augreg_in21k_ft_in1k`. The additional ConvNeXt checkpoint,
`convnext_tiny.fb_in22k_ft_in1k`, is pretrained on ImageNet-22k and fine-tuned
on ImageNet-1k. Neither checkpoint is trained on CIFAR-10. Both use the
checkpoint's preprocessing configuration provided by `timm`.

## Setup

From this directory, install the dependencies and run the smoke test:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.run_experiments \
  --seeds 0 1 --epochs 3 --methods vit_linear_probe
```

The CIFAR-10 dataset is downloaded under `./data/`. Pretrained weights are
cached by `timm` in the user's cache directory. Neither data nor cached weights
are included in version control. Results are written to
`results/c2_results.json` by default.

## Methods

- `vit_linear_probe`: freezes the pretrained ViT and trains its two-class head.
- `vit_partial_ft`: trains the ViT's final transformer block, final norm, and
  two-class head.
- `convnext_linear_probe`: freezes a distinct pretrained ConvNeXt-Tiny
  backbone and trains a two-class linear classifier.

Select one or more with `--methods`; `--seeds` takes one or more integer seeds.
`--epochs`, `--batch-size`, `--lr-head`, `--lr-backbone`, and `--output` control
the training run. `--augment` enables `timm`'s training-time transforms; by
default, training and validation use the checkpoint's non-augmented transform.
Head and backbone learning rates are applied separately for partial fine-tuning.

The JSON records each seed's selected classes, validation accuracy and loss,
training and inference durations, and inference time per image. It also reports
mean and population standard deviation for accuracy, training time, and
inference time across seeds.

## Full and ablation runs

Run the 10-seed method comparison and focused ablations with:

```bash
python -m experiments.run_experiments \
  --seeds 0 1 2 3 4 5 6 7 8 9 --epochs 10 \
  --methods vit_linear_probe vit_partial_ft convnext_linear_probe \
  --output results/c2_full_10seeds.json

python -m experiments.run_ablations

python -m experiments.summarize_results
```

The ablation script uses seeds 0–9 and compares two ViT linear head rates,
two ViT partial-fine-tuning backbone rates, and partial-fine-tuning with and
without training augmentation. It writes `results/c2_ablations.json`. The
summary script writes clean PNG plots, `results/c2_comparison.md`, and
`results/c2_comparison.json`.

## Fixed final-split evaluation

After validation and hyperparameters are finalized, evaluate a selected method
on the instructor-provided fixed NPZ splits without tuning or training on test
images:

```bash
python -m experiments.evaluate_final \
  --method vit_partial_ft \
  --splits ../provided/final_splits.npz \
  --instances 1 2 3 \
  --epochs 10 \
  --lr-head 1e-3 \
  --lr-backbone 1e-4 \
  --output results/c2_final_evaluation.json
```

For the complete 50-split run, omit `--instances`. The final runner creates a
fresh pretrained checkpoint for every instance, trains only the supplied 100
training images, evaluates the 2,000 official test images for that instance,
and reports accuracy mean/std plus training and inference times. Test images
are never augmented, shuffled into training, or used to choose hyperparameters.

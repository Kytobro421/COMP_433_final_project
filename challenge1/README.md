# COMP 433 - Challenge 1

## 1. Installation

Install PyTorch and torchvision appropriate for your machine,
then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

For final evaluation, copy the professor's `final_splits.npz`
into this directory or specify its location using `--splits`.

## 2. File Structure

- `experiment.py`: Shared experimental framework.
- `vit.py`: Vision Transformer implementation.
- `cnn.py`: CNN implementation (pending).
- `scattering.py`: Fixed scattering transform (Kymatio, J=2, L=8) + BatchNorm + linear classifier.
- `requirements.txt`: Project dependencies.
- `results/`: Automatically generated experimental results.

## 3. Running Experiments

### Debugging

Run one development instance for one epoch:

```bash
python vit.py --dev-runs 1 --epochs 1 --output results/debug.csv
```

### Development Evaluation

```bash
python vit.py --output results/vit_dev.csv
```

Scattering:

```bash
python scattering.py --output results/scattering_dev.csv
```

### Final Evaluation

Only run after finalizing the architecture and hyperparameters:

```bash
python vit.py --stage final --output results/vit_final.csv
```

```bash
python scattering.py --stage final --output results/scattering_final.csv
```

Specify any hyperparameters that differ from the defaults.
Use a different output filename for each experiment.

## 4. Experimental Setup

| Stage | Training Images | Evaluation Images | Instances |
|-------|-----------------|-------------------|-----------|
| Development | 100 | 700 (validation) | 10 (default) |
| Final | 100 | 2,000 (test) | 50 |

- Each instance uses two CIFAR-10 classes.
- A fresh model is initialized for each instance.
- Pixel values are normalized to [-1, 1].
- Final evaluation uses the professor's official splits.
- No final test data is used during development.

## 5. Performance Metrics

- Classification accuracy
- Mean accuracy and standard deviation
- Training time
- Inference/evaluation time

Training time includes model initialization.
Evaluation time includes data loading, device transfers
and accuracy computation.

Results are saved as CSV and JSON files.
Use the same hardware and batch size when comparing methods.

## 6. Model Integration

The ViT and CNN use the shared training and evaluation
functions from `experiment.py`.

The scattering transform can reuse the dataset preparation
functions but may require its own training and evaluation
procedure. Feature extraction must be included in timing.

## 7. Project Status

- [x] Experimental framework
- [x] Baseline ViT
- [ ] End-to-end testing
- [ ] Baseline CNN
- [x] Scattering transform
- [ ] Hyperparameter tuning
- [ ] Final evaluation
- [ ] Results analysis

## 8. Important Notes

- No external training data or pretrained models are permitted.
- Do not tune models using final test results.
- Keep the professor's original files unchanged.
- The current implementation has not been tested end-to-end.

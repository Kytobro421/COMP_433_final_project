# COMP 433 - Challenge 1

## 1. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

CIFAR-10 is downloaded automatically when running the experiments.

Run all commands from the `challenge1` directory. The professor's official splits are located at `../provided/final_splits.npz`.

## 2. File Structure

- `experiment.py`: Experimental framework used by the scattering transform.
- `experiment_update1.py`: Updated experimental framework used by the CNN and ViT.
- `vit.py`: Vision Transformer implementation.
- `cnn.py`: CNN implementation.
- `scattering.py`: Fixed scattering transform (Kymatio, J=2, L=8) + BatchNorm + linear classifier.
- `C1_Scattering.ipynb`: Scattering transform notebook.
- `plot_history.py`: Generates training and validation curves.
- `requirements.txt`: Project dependencies.
- `results/`: CNN and ViT experimental results and graphs.
- `results_scattering/`: Scattering transform experimental results.

## 3. Running Experiments

### Debugging

Run one development instance for one epoch:

```bash
python3 vit.py --dev-runs 1 --epochs 1 --output results/debug.csv
```

### Baseline Evaluation

```bash
python3 cnn.py --device cpu --output results/cnn_dev.csv
python3 vit.py --device cpu --output results/vit_dev.csv
```

### Learning Curves

```bash
python3 cnn.py --track-history --device cpu --output results/cnn_history.csv
python3 vit.py --track-history --device cpu --output results/vit_history.csv
python3 plot_history.py
```

### Experiment 1 - Data Augmentation

```bash
python3 cnn.py --augment --device cpu --output results/cnn_augmented.csv
python3 vit.py --augment --device cpu --output results/vit_augmented.csv
```

### Experiment 2 - Number of Epochs

```bash
python3 cnn.py --augment --epochs 50 --device cpu --output results/cnn_epochs50.csv
python3 vit.py --epochs 30 --device cpu --output results/vit_epochs30.csv
```

### Experiment 3 - Weight Decay

```bash
python3 cnn.py --augment --weight-decay 0.1 --device cpu --output results/cnn_weightdecay01.csv
python3 vit.py --weight-decay 0.1 --device cpu --output results/vit_weightdecay01.csv
```

### Experiment 4 - Architecture

```bash
python3 cnn.py --augment --filters 32 --device cpu --output results/cnn_filters32.csv
python3 vit.py --embed-dim 64 --device cpu --output results/vit_embed64.csv
```

### Selected Configuration Evaluation

```bash
python3 cnn.py --augment --filters 32 --device cpu --output results/cnn_selected_dev.csv
python3 vit.py --device cpu --output results/vit_selected_dev.csv
python3 scattering.py --output results_scattering/scattering_dev.csv
```

### Final Evaluation

```bash
python3 cnn.py --stage final --augment --filters 32 --device cpu --splits ../provided/final_splits.npz --output results/cnn_final.csv

python3 vit.py --stage final --device cpu --splits ../provided/final_splits.npz --output results/vit_final.csv

python3 scattering.py --stage final --splits ../provided/final_splits.npz --output results_scattering/scattering_final.csv
```

Use a different output filename when reproducing experiments, as existing CSV files cannot be overwritten.

## 4. Experimental Setup

| Stage | Training Images | Evaluation Images | Instances |
|-------|-----------------|-------------------|-----------|
| Development | 100 | 700 (validation) | 10 |
| Final | 100 | 2,000 (test) | 50 |

- Each instance uses two CIFAR-10 classes.
- A fresh model is initialized for each instance.
- CNN and ViT inputs are normalized to [-1, 1].
- Final evaluation uses the professor's official splits.
- No final test data is used during development.

### Default CNN and ViT Hyperparameters

| Hyperparameter | Default |
|----------------|---------|
| Epochs | 100 |
| Batch size | 32 |
| Learning rate | 0.0003 |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| CNN filters | 16/32 |
| ViT embedding dimension | 128 |
| Data augmentation | Disabled |

### Selected Configurations

- CNN: 32/64 filters with data augmentation.
- ViT: Embedding dimension of 128 without data augmentation.
- All other CNN and ViT hyperparameters remain at their default values.

## 5. Performance Metrics

- Classification accuracy
- Mean and standard deviation
- Training time
- Inference time
- Inference time per image

For the CNN and ViT, training time includes model initialization. Inference time includes data loading, device transfers and accuracy computation.

Scattering transform timing must include feature extraction.

Results are saved as CSV and JSON files. Learning curves are saved as CSV and PNG files.

CNN and ViT experiments were conducted on an Apple M1 CPU.

## 6. Important Notes

- No external training data or pretrained models are used.
- Final test results are not used for hyperparameter tuning.
- The professor's original split files are kept unchanged.
- Training and inference times may vary depending on hardware.
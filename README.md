# Investigating and Mitigating Spurious Visual Features in Deep Learning for Paddy Disease Classification

## 1. Project Overview

This project investigates whether a deep learning model for paddy disease classification learns disease-specific visual features or relies on spurious correlations such as rice variety, crop age, leaf appearance, and background characteristics.

The project uses the Paddy Doctor dataset and an ImageNet-pretrained EfficientNet-B0 classifier as the baseline. We evaluate the model under both in-distribution and out-of-distribution (OOD) conditions and investigate methods for improving generalization.

### Research Question

Does a deep learning model actually learn disease-specific visual features, or does it rely on spurious characteristics such as background, leaf appearance, variety, and crop age?

### Working Hypothesis

A standard image classifier may exploit correlations that are useful in the training distribution but unreliable under distribution shifts. Reducing dependence on these correlations may improve OOD generalization while preserving competitive in-distribution performance.

## 2. Dataset

We use the **Paddy Doctor: Paddy Disease Classification** dataset.

- Dataset source: https://www.kaggle.com/competitions/paddy-disease-classification
- 10,407 labeled training images.
- 10 classes: 9 disease categories and normal.
- Metadata: rice variety and crop age.
- An additional unlabeled test set is provided by the competition.

The original images are not included in this repository. Users must download the dataset separately and follow its usage and redistribution rules.

### Dataset Directory Structure

After downloading and extracting the dataset, arrange the files as follows:

```text
data/
├── raw/
│   └── paddy-disease-classification/
│       ├── train.csv
│       ├── train_images/
│       │   ├── bacterial_leaf_blight/
│       │   ├── bacterial_leaf_streak/
│       │   ├── bacterial_panicle_blight/
│       │   ├── blast/
│       │   ├── brown_spot/
│       │   ├── dead_heart/
│       │   ├── downy_mildew/
│       │   ├── hispa/
│       │   ├── tungro/
│       │   └── normal/
│       ├── test_images/
│       └── sample_submission.csv/
├── manifest.csv
└── splits/
    ├── random/
    ├── variety/
    ├── age_old/
    └── age_young/
```

The committed split manifests are already included in `data/splits/`. The raw image files must be downloaded separately.

For detailed dataset preparation and split information, see [data/README.md](data/README.md).

## 3. Environment Setup

### Requirements

- Python environment compatible with PyTorch and torchvision.
- PyTorch
- torchvision
- NumPy
- Pandas
- Pillow
- PyYAML
- scikit-learn
- SciPy
- Matplotlib
- Seaborn
- tqdm

### Installation

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch and torchvision build compatible with the installed NVIDIA driver and CUDA environment. Refer to the official installation selector:

https://pytorch.org/get-started/locally/

Verify the environment:

```powershell
python scripts/smoke_test.py
```

The smoke test checks imports, model construction, and device detection without requiring the dataset.

## 4. Project Architecture

```text
paddy-disease-spurious-features/
│
├── configs/                 # Experiment configurations
├── data/
│   ├── manifest.csv         # Dataset manifest
│   └── splits/              # Leakage-safe data splits
├── docs/                    # Research and method documentation
├── experiments/             # Local experiment outputs
├── reports/
│
```

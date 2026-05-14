# EO-SAR Binary Change Detection — GalaxEye Technical Assignment

Binary pixel-level change detection on co-registered Electro-Optical (EO) and Synthetic Aperture Radar (SAR) image pairs. Built for disaster response and urban monitoring scenarios.

---

## Approach

A **Siamese U-Net** with a shared ResNet-34 encoder. Pre-event and post-event image pairs (each composed of 3 EO channels + 1 SAR channel = 4 channels) are passed through the same encoder. Absolute difference features are computed at every scale and decoded through an attention-gated U-Net decoder to produce a binary change mask.

**Loss:** Combined Dice + Focal loss to handle severe class imbalance (change pixels are a minority).

---

## Requirements

- Python 3.10+
- CUDA 11.8+

```
torch>=2.2.0
torchvision>=0.17.0
albumentations>=1.4.0
numpy>=1.26.0
Pillow>=10.0.0
PyYAML>=6.0
tensorboard>=2.14.0
matplotlib>=3.8.0
scikit-learn>=1.4.0
tqdm>=4.66.0
```

---

## Environment Setup

```bash
# Clone the repository
git clone https://github.com/unsainted26/galaxeye.git
cd galaxeye

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate.bat       # Windows

# Install dependencies
pip install -r requirements.txt
```

Or with conda:

```bash
conda create -n galaxeye python=3.10 -y
conda activate galaxeye
pip install -r requirements.txt
```

---

## Dataset Structure

Place the dataset so the directory tree looks like:

```
dataset/
├── train/
│   ├── pre-event/     # pre-event images  (*.png / *.tif)
│   ├── post-event/    # post-event images (*.png / *.tif)
│   └── target/        # annotation masks  (*.png / *.tif)
├── val/
│   ├── pre-event/
│   ├── post-event/
│   └── target/
└── test/
    ├── pre-event/
    ├── post-event/
    └── target/
```

Update `data.root` in `config.yaml` to point at this folder, or pass `--data_root` at runtime.

### Label Remapping

Applied automatically by the dataloader before any training or metric computation:

| Original Class | Original Value | Remapped Value | Remapped Class |
|----------------|----------------|----------------|----------------|
| Background     | 0              | 0              | No-Change      |
| Intact         | 1              | 0              | No-Change      |
| Damaged        | 2              | 1              | Change         |
| Destroyed      | 3              | 1              | Change         |

---

## Exploratory Data Analysis

Run this before training to understand class distribution and verify the dataset:

```bash
python explore_data.py --data_root ./dataset --out_dir ./eda
```

Outputs: class distribution charts, sample image grids, per-split statistics.

---

## Training

```bash
python train.py --config config.yaml
```

Override data path:

```bash
python train.py --config config.yaml --data_root /path/to/dataset
```

Checkpoints are saved to `./checkpoints/`. The best model (by val F1) is saved as `checkpoints/best_model.pth`.

Monitor training:

```bash
tensorboard --logdir ./logs
```

All hyperparameters are in `config.yaml`.

---

## Evaluation

```bash
# Evaluate on test split
python eval.py --weights checkpoints/best_model.pth --split test

# Evaluate on both val and test
python eval.py --weights checkpoints/best_model.pth --split both

# Override data path
python eval.py --weights checkpoints/best_model.pth --data_path /path/to/dataset --split test
```

Results are saved to `./visualisations/eval/results.json`. Prediction grids and confusion matrices are saved alongside.

---

## Model Weights

Download the final checkpoint from:

> **[Google Drive — best_model.pth](https://drive.google.com/file/d/1JTU-ZBgQUo2S8ZSLr69iYgDgDEGY3KdK/view?usp=sharing)**  ← replace with your actual link

Place it at `checkpoints/best_model.pth` and run eval as above.

---

## Results

| Split | IoU    | Precision | Recall | F1     |
|-------|--------|-----------|--------|--------|
| Val   | 0.4324 | 0.5121    | 0.7354 | 0.6038 |
| Test  | 0.1511 | 0.2008    | 0.3790 | 0.2625 |


---

## Repository Structure

```
galaxeye/
├── .venv
├── data/
│   ├── __init__.py
│   └── dataset.py          # EOSARDataset, label remapping, augmentations
├── models/
│   ├── __init__.py
│   └── siamese_unet.py     # Siamese U-Net with attention gates
├── losses/
│   ├── __init__.py
│   └── combined_loss.py    # Dice + Focal combined loss
├── utils/
│   ├── __init__.py
│   ├── metrics.py          # IoU, Precision, Recall, F1, confusion matrix
│   └── visualise.py        # Prediction grids, confusion matrix plots
├── train.py                # Training loop with early stopping and AMP
├── eval.py                 # Evaluation on val/test with visualisations
├── explore_data.py         # EDA script
├── diagnose_masks.py
├── config.yaml             # All hyperparameters
├── requirements.txt
└── README.md
```

---

## Citation / References

- He et al., "Deep Residual Learning for Image Recognition," CVPR 2016. (ResNet-34 backbone)
- Chen et al., "A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection," *Remote Sensing*, 2020.
- Lin et al., "Focal Loss for Dense Object Detection," ICCV 2017. (Focal loss)
- Milletari et al., "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation," 3DV 2016. (Dice loss)
- Shi et al., "A Deeply Supervised Attention Metric-Based Network and an Open Aerial Image Dataset for Remote Sensing Change Detection," *IEEE TGRS*, 2022.
- Fang et al., "SNUNet-CD: A Densely Connected Siamese Network for Change Detection of VHR Images," *IEEE GRSL*, 2021.
- Albumentations library: https://albumentations.ai

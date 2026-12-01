---
title: Brinjal Fruit Disease Classifier
emoji: 🍆
colorFrom: purple
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
---

# Brinjal (Eggplant) Fruit Disease Classification

Multi-model deep learning pipeline and interactive Streamlit web application for classifying brinjal diseases across 5 categories:

- `Brinjal_Fruit_Cracking`
- `Healthy`
- `Phomopsis_Blight`
- `Shoot_and_Fruit_Borer`
- `Wet_Rot`

## Trained Models & Test Accuracy (TTA)

Evaluated across `1,381` test images using Test-Time Augmentation (original + horizontal flip average):

| Model | TTA Test Accuracy | Macro Avg F1 | Weighted Avg F1 | Checkpoint |
| :--- | :---: | :---: | :---: | :--- |
| **ResNet50** | **97.10%** | **0.917** | **0.971** | `saved_models/ResNet50_best.keras` |
| **EfficientNetB0** | **96.89%** | 0.913 | 0.968 | `saved_models/EfficientNetB0_best.keras` |
| **MobileNetV2** | **96.52%** | 0.895 | 0.966 | `saved_models/MobileNetV2_best.keras` |
| **DenseNet121** | **96.38%** | 0.889 | 0.965 | `saved_models/DenseNet121_best.keras` |

> Model checkpoints in `saved_models/*.keras` are stored using **Git LFS**. Make sure Git LFS is installed (`git lfs pull`) after cloning.

## Setup

```bash
git lfs install
git lfs pull
pip install -r requirements.txt
```

## Run the Web Frontend

```bash
streamlit run app.py
```

Upload any brinjal image (`.jpg`, `.jpeg`, `.png`, `.webp`) to run inference across all saved models and view:
- Ensemble consensus prediction and agreement count
- Individual prediction and confidence score for each model
- Per-class probability breakdown and comparison chart

## Evaluate or Train Models (`ml model.py`)

Place your dataset folders in the project root as `train/<class_name>/*.jpg` and `test/<class_name>/*.jpg`.

- **Evaluate saved models** (default when checkpoints exist in `saved_models/`):
  ```bash
  python "ml model.py"
  ```
- **Train or retrain specific models**:
  ```bash
  python "ml model.py" --train --models ResNet50 EfficientNetB0
  ```

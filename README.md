# DefectIQ – Machine Learning Models

Machine learning models and training pipelines used for **DEFECT IQ**, a computer vision system designed to detect **post-manufactured plywood defects** using deep learning.

Dataset Size: **650 images**
Models Tested: **4 CNN architectures**
Final Model: **EfficientNet-B2 (Modified)**

---

# Project Overview

DefectIQ is a **computer vision inspection system** designed to automatically detect defects in plywood sheets after the manufacturing process.

The system analyzes plywood images captured from the factory environment and identifies common production defects using **deep learning classification models**.

Detected defects are later connected to a **knowledge base** to help explain possible manufacturing causes and recommend corrective actions.

This repository contains:

- Machine learning model implementations
- Dataset preprocessing pipeline
- Data augmentation methods
- Training scripts
- Evaluation metrics and visualization tools

---

# Defect Classes

The system detects **six types of plywood defects**.

| Defect             | Description                                       |
| ------------------ | ------------------------------------------------- |
| bubbling           | Surface bubble defects caused by trapped moisture |
| delamination       | Separation between plywood layers                 |
| imprint_on_surface | Machine imprint marks on plywood surface          |
| missing_edges      | Broken or missing edges                           |
| missing_top_face   | Top veneer layer missing                          |
| warping            | Structural bending of plywood                     |

The dataset originally contained **7 classes from Roboflow**, but the **normal plywood class was removed**, leaving only defect classes for classification.

---

# Dataset

The dataset was collected from a **real plywood manufacturing environment**.

Total dataset size:

**650 annotated images**

Annotations were created using **YOLO bounding box format**.

The dataset is organized into:

```
datasets/defects
 ├── train
 ├── valid
 └── test
```

Each split contains:

```
images/
labels/
```

---

# Dataset Preprocessing

The training pipeline converts **YOLO bounding box annotations into defect image crops**.

### Crop Generation Pipeline

1. Load plywood image
2. Read YOLO annotation file
3. Convert normalized bounding box coordinates into pixel coordinates
4. Expand bounding boxes by **35%** to capture surrounding context
5. Extract image crops containing the defect
6. Assign labels for classification

---

# Multi-Label Annotation Strategy

Real-world plywood defects can **overlap physically**.

For example:

- Delamination + Warping
- Bubbling + Delamination

To capture this behaviour, the dataset pipeline supports **multi-label classification**.

### Process

1. Each crop receives a **primary label** from its bounding box.
2. The algorithm checks **overlap with other defect boxes**.
3. If overlap **IoU ≥ 0.3**, additional labels are assigned.

This produces **multi-hot label vectors** for training.

Example:

```
[delamination, warping] → [0,1,0,0,0,1]
```

---

# Data Augmentation

To improve model generalization, multiple augmentation techniques are applied during training.

### Image Augmentations

- Random resized crop
- Horizontal flip
- Vertical flip
- Random rotation (±15°)
- Color jitter
- Random grayscale
- Gaussian blur
- Random erasing (coarse dropout)

Images are normalized using **ImageNet statistics**.

---

# Advanced Regularization

Two advanced augmentation strategies are applied during training.

### MixUp

MixUp blends two training images:

```
image = λ * imageA + (1 − λ) * imageB
```

Labels are blended accordingly.

### CutMix

CutMix replaces a random image region with a patch from another image and mixes labels proportionally.

These methods help improve:

- generalization
- robustness
- training stability

---

# Model Architecture

The final model uses **EfficientNet-B2**.

EfficientNet was selected because it provides strong performance while maintaining reasonable computational efficiency.

The classifier head was modified to support **multi-label classification**.

Architecture:

```
EfficientNet-B2 Backbone
        ↓
Dropout (0.4)
        ↓
Fully Connected Layer
        ↓
Sigmoid Output (6 defect classes)
```

---

# Loss Function

The model uses **Focal Binary Cross Entropy Loss**.

This improves learning for **rare defects** by focusing more on difficult examples.

Features:

- Focal loss (γ = 2)
- Class imbalance weighting
- Label smoothing

---

# Training Strategy

Training is performed in **three progressive phases**.

---

## Phase 1 – Train Classification Head

Backbone is frozen.

Only the final classifier layers are trained.

Purpose:

- learn defect classification features
- stabilize the model

---

## Phase 2 – Partial Fine Tuning

The **last 3 EfficientNet blocks** are unfrozen.

Discriminative learning rates are used:

- backbone LR: lower
- classifier LR: higher

CutMix and MixUp are enabled during this phase.

---

## Phase 3 – Deep Fine Tuning

The **last 5 backbone blocks** are unfrozen.

This allows deeper features to adapt to the plywood defect dataset.

Learning rate is reduced further for stable fine-tuning.

---

# Learning Rate Scheduling

The training uses **Cosine Annealing with Warm Restarts**.

Benefits:

- smoother convergence
- better escape from local minima
- improved training stability

---

# Evaluation Metrics

The model is evaluated using **multi-label classification metrics**.

Metrics include:

- Hamming Loss
- Subset Accuracy
- Macro F1 Score
- Weighted F1 Score
- Precision
- Recall

---

# Additional Evaluation Methods

### Image-Level Accuracy

Defects are aggregated across crops to determine if a defect is detected within an entire image.

---

### Co-Occurrence Analysis

The system generates a **defect co-occurrence matrix** to analyze which defects frequently appear together.

This helps understand real-world manufacturing defect relationships.

---

# Test Time Augmentation (TTA)

During inference, predictions are averaged across **multiple augmented views**.

Transformations include:

- horizontal flip
- vertical flip
- brightness change
- resized crop

This improves prediction stability.

---

# Model Explainability

The system uses **Grad-CAM** to visualize which image regions influenced model predictions.

Grad-CAM generates heatmaps highlighting defect areas that contributed to the classification result.

These visualizations help validate that the model focuses on **actual defect regions** rather than background features.

---

# Repository Structure

```
DefectIQ-Models
│
├── datasets
│
├── models
│   └── defect_classifier_v6
│
├── metrics
│
├── training
│
├── preprocessing
│
└── README.md
```

---

# Technology Stack

Machine Learning

- Python
- PyTorch
- OpenCV
- NumPy
- Scikit-learn

Visualization

- Matplotlib
- Seaborn

Explainability

- Grad-CAM

---

# Future Improvements

Planned improvements include:

- Larger dataset collection
- Real-time factory camera integration
- Object detection models for full-image inference
- Edge device deployment
- Mobile inspection applications

---

# Author

Chandupa Marapana
BEng (Hons) Software Engineering
IIT – University of Westminster

Final Year Project – 2026

Project Title:
**DefectIQ – A Computer Vision System for Detecting Post-Manufactured Plywood Defects**

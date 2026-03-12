# DefectIQ – Model Training & Machine Learning Pipeline

Machine learning models and training pipelines used for **DEFECT IQ**, a computer vision system designed to detect **post-manufactured plywood defects** using deep learning.

**Dataset Size:** 650 images
**Models Tested:** 4 CNN architectures
**Best Performing Model:** Modified EfficientNet-B2

---

# Project Overview

**DefectIQ** is a near real-time **computer vision inspection system** designed to automatically detect plywood defects after manufacturing.

The system captures **two perspectives of plywood sheets**:

- Top View (≈45° angle)
- Side View

Images are analyzed using deep learning models to identify defects.
Detected defects are then linked to a **knowledge base** that explains possible manufacturing causes and suggests corrective actions.

This repository contains:

- Model training scripts
- Dataset preprocessing pipeline
- Training experiments
- Model architecture implementations
- Trained model weights

---

# Problem Statement

Manual plywood inspection in factories suffers from several problems:

- Human fatigue
- Inconsistent inspection quality
- Slow inspection process
- Difficulty identifying small defects

Many automated systems focus on **raw wood inspection**, but very few systems analyze **post-manufactured plywood defects**.

**DefectIQ addresses this gap by providing:**

- Automated defect detection
- Dual-view inspection
- Deep learning based classification
- Explainable defect reasoning

---

# Defect Classes

The model classifies plywood image patches into **7 classes**.

| Class            | Description                       |
| ---------------- | --------------------------------- |
| plywood_sheet    | Normal plywood surface            |
| bubbling         | Surface bubble defects            |
| delamination     | Separation between plywood layers |
| warping          | Structural bending of plywood     |
| imprint          | Machine imprint marks             |
| missing_edge     | Broken or missing plywood edges   |
| missing_top_face | Missing top veneer layer          |

Some defects appear only in certain views:

**Top View Defects**

- bubbling
- delamination
- imprint
- missing_top_face

**Side View Defects**

- warping

**Both Views**

- missing_edge

---

# Dataset

The dataset was collected from a **real plywood manufacturing environment**.

Two types of images are captured:

- **Top-view images** for detecting surface defects
- **Side-view images** for detecting structural defects

### Dataset Details

- Total images: **650**
- Annotation format: **YOLO**
- Images later converted into **training crops for classification**

The dataset includes examples of all defined defect classes and normal plywood surfaces.

---

# Dataset Processing Pipeline

The dataset is prepared using the following steps:

1. Capture plywood images from factory environment
2. Annotate defects using YOLO bounding boxes
3. Convert bounding boxes into training crops
4. Apply data augmentation
5. Train classification models

---

# Crop Generation

Training images are generated from YOLO annotations.

Steps:

1. Load image and annotation file
2. Convert normalized YOLO coordinates to pixel values
3. Expand bounding boxes to capture surrounding context
4. Extract defect patches for classification training

---

# Data Augmentation

To improve generalization, the following augmentations are applied:

- Random resized crop
- Horizontal flipping
- Color jitter
- Image normalization (ImageNet statistics)

Validation data uses deterministic preprocessing only.

---

# Model Training Experiments

Multiple deep learning models were trained and evaluated during development.

Four different CNN architectures were tested.

---

## Version 1 – EfficientNet-B2 (Baseline)

The initial model used **EfficientNet-B2** with transfer learning.

Characteristics:

- Pretrained on ImageNet
- Input size: 224 × 224
- Custom classification head

This model served as the **baseline model**.

---

## Version 2 – Modified EfficientNet-B2

An improved version of EfficientNet-B2 was created by adding **additional fully connected layers** to enhance feature learning.

Enhancements include:

- Additional dense layers
- Regularization
- Improved representation of plywood defect patterns

This model achieved the **best performance**.

---

## Version 3 – AlexNet

The classic **AlexNet architecture** was tested to evaluate performance of a traditional deep CNN on the plywood dataset.

Characteristics:

- Deep convolutional architecture
- Strong feature extraction capability

---

## Version 4 – LeNet

A lightweight **LeNet CNN** was implemented for comparison.

Purpose:

- Compare lightweight models with deeper architectures
- Evaluate computational efficiency

---

# Final Model Selection

After evaluating all architectures, the **Modified EfficientNet-B2 model produced the best results**, balancing:

- Accuracy
- Generalization
- Feature extraction capability

This model is used in the final **DefectIQ inference pipeline**.

---

# Inference Pipeline

The system uses a **sliding window classification approach**.

### Sliding Window Detection

Parameters:

- Window size: 300 × 300
- Stride: 200

Each window is independently classified by the trained model.

---

### Confidence Filtering

Predictions are filtered using:

- Top-2 prediction probabilities
- Confidence threshold: **0.35**

---

### Non-Maximum Suppression

Overlapping detections are reduced using **Non-Maximum Suppression (NMS)** to retain only the most confident predictions.

---

# Defect Reasoning System

DefectIQ includes a **knowledge-based reasoning system**.

Each detected defect is linked to:

- Possible manufacturing causes
- Recommended corrective actions

Example:

```
{
 "delamination": {
   "cause": "Insufficient adhesive bonding between plywood layers",
   "recommendation": "Check glue spread rate and hot press pressure"
 }
}
```

This provides **explainable AI feedback for factory operators**.

---

# Technology Stack

Machine Learning

- Python
- PyTorch
- OpenCV
- NumPy
- Scikit-learn

Backend

- Flask REST API

Frontend

- React

Dataset Tools

- Roboflow
- YOLO annotation format

---

# Repository Structure

```
DefectIQ-Models
│
├── training
│   ├── train_model.py
│
├── preprocessing
│   └── crop_generator.py
│
├── models
│   └── trained_models
│
├── notebooks
│
├── reasons.json
│
├── requirements.txt
│
└── README.md
```

---

# Future Improvements

Planned improvements include:

- Larger dataset collection
- Improved defect localization
- Real-time camera integration
- Edge deployment for factory environments
- Performance optimization

---

# Author

**Chandupa Marapana**
BEng (Hons) Software Engineering
IIT – University of Westminster

Final Year Project – 2026

Project: **DEFECT IQ – Plywood Defect Detection System**

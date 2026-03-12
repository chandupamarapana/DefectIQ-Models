"""
DefectIQ v7 — Multi-Label Defect Classifier with Switchable Backbone
====================================================================
Supports:
  - AlexNet (transfer learning)
  - LeNet-5 style CNN (trained from scratch)

This script keeps your latest v6 pipeline ideas:
  * YOLO crop generation with 35% context expansion
  * Multi-label targets for overlapping/co-occurring defects
  * Focal BCE loss with label smoothing
  * WeightedRandomSampler for imbalance
  * CutMix / MixUp
  * TTA evaluation
  * Confusion matrix, co-occurrence matrix, training curves, sample predictions

Author: Chandupa Marapana (adapted for AlexNet / LeNet comparison)
"""

import os
import cv2
import json
import math
import random
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    hamming_loss,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


# ================= CONFIG =================
# Choose one: "alexnet" or "lenet"
MODEL_NAME = "alexnet"  # preset script

DATASET_ROOT = "datasets/defects"   # should contain train/ valid/ test/
IMAGE_SIZE = 224
BATCH_SIZE = 16
SEED = 42
IOU_OVERLAP_TH = 0.30
CONF_THRESHOLD = 0.50
LABEL_SMOOTHING = 0.05
NUM_WORKERS = 0

# Training schedules
ALEXNET_PHASE1_EPOCHS = 8
ALEXNET_PHASE2_EPOCHS = 12
ALEXNET_PHASE3_EPOCHS = 10
LENET_EPOCHS = 30

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VERSION = f"v7_{MODEL_NAME}"
SAVE_MODEL = f"models/defect_classifier_{VERSION}/defect_classifier.pt"
METRICS_DIR = f"metrics/defect_classifier_{VERSION}"
SAMPLE_DIR = f"{METRICS_DIR}/samples"
for d in [SAMPLE_DIR, os.path.dirname(SAVE_MODEL), METRICS_DIR]:
    os.makedirs(d, exist_ok=True)

CLASSES = [
    "bubbling",
    "delamination",
    "imprint_on_surface",
    "missing_edges",
    "missing_top_face",
    "warping",
]
NUM_CLASSES = len(CLASSES)

# Roboflow YAML has 7 classes including plywood_sheet.
# This keeps parity with your current v6 code by training ONLY the 6 defect classes.
ROBOFLOW_CLASSES = [
    "bubbling",
    "delamination",
    "imprint_on_surface",
    "missing_edges",
    "missing_top_face",
    "plywood_sheet",
    "warping",
]
ROBOFLOW_TO_DEFECT = {i: (CLASSES.index(name) if name in CLASSES else -1) for i, name in enumerate(ROBOFLOW_CLASSES)}

KNOWN_COOCCURRENCES = {
    ("delamination", "warping"): "Glue bond failure causes layer separation and board distortion",
    ("bubbling", "delamination"): "Steam trapped between layers causes both surface blistering and layer separation",
    ("missing_edges", "delamination"): "Edge delamination can progress to material loss at board edges",
    ("missing_top_face", "delamination"): "Severe delamination can cause top veneer to detach entirely",
}


# ================= LOSS =================
class FocalBCEWithLogitsLoss(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        return (focal_weight * bce_loss).mean()


# ================= CUTMIX / MIXUP =================
class CutMixMixUp:
    def __init__(self, cutmix_alpha=1.0, mixup_alpha=0.2, prob=0.5, switch_prob=0.5):
        self.cutmix_alpha = cutmix_alpha
        self.mixup_alpha = mixup_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    def __call__(self, images, labels):
        if random.random() > self.prob:
            return images, labels

        batch_size = images.size(0)
        indices = torch.randperm(batch_size, device=images.device)

        if random.random() < self.switch_prob:
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            _, _, h, w = images.shape
            cut_ratio = math.sqrt(1.0 - lam)
            cut_w = int(w * cut_ratio)
            cut_h = int(h * cut_ratio)
            cx = random.randint(0, w)
            cy = random.randint(0, h)
            x1 = max(0, cx - cut_w // 2)
            y1 = max(0, cy - cut_h // 2)
            x2 = min(w, cx + cut_w // 2)
            y2 = min(h, cy + cut_h // 2)
            images[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]
            lam = 1 - ((x2 - x1) * (y2 - y1) / (w * h))
        else:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            images = lam * images + (1 - lam) * images[indices]

        labels = lam * labels + (1 - lam) * labels[indices]
        return images, labels


# ================= TRANSFORMS =================
train_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

eval_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

tta_tfms_list = [
    eval_tfms,
    transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ColorJitter(brightness=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
]


# ================= DATASET =================
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


class MultiLabelYOLODataset(Dataset):
    def __init__(self, split, transform, expand_ratio=0.35, overlap_iou_th=0.3):
        self.samples = []
        self.transform = transform
        self.expand = expand_ratio
        self.overlap_th = overlap_iou_th
        self.multi_label_count = 0

        img_dir = os.path.join(DATASET_ROOT, split, "images")
        lbl_dir = os.path.join(DATASET_ROOT, split, "labels")
        if not os.path.exists(img_dir):
            print(f"[WARN] Directory not found: {img_dir}")
            return

        for img_name in sorted(os.listdir(img_dir)):
            img_path = os.path.join(img_dir, img_name)
            base_name = os.path.splitext(img_name)[0]
            lbl_path = os.path.join(lbl_dir, base_name + ".txt")
            if not os.path.exists(lbl_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w, _ = img.shape

            annotations = []
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])
                    cls = ROBOFLOW_TO_DEFECT.get(cls, -1)
                    if cls == -1:
                        continue

                    orig_x1 = int((xc - bw / 2) * w)
                    orig_y1 = int((yc - bh / 2) * h)
                    orig_x2 = int((xc + bw / 2) * w)
                    orig_y2 = int((yc + bh / 2) * h)

                    exp_bw = bw * (1 + self.expand)
                    exp_bh = bh * (1 + self.expand)
                    exp_x1 = int((xc - exp_bw / 2) * w)
                    exp_y1 = int((yc - exp_bh / 2) * h)
                    exp_x2 = int((xc + exp_bw / 2) * w)
                    exp_y2 = int((yc + exp_bh / 2) * h)

                    annotations.append({
                        "cls": cls,
                        "orig_box": [orig_x1, orig_y1, orig_x2, orig_y2],
                        "exp_box": [exp_x1, exp_y1, exp_x2, exp_y2],
                    })

            for i, ann in enumerate(annotations):
                exp = ann["exp_box"]
                crop = img[max(0, exp[1]):min(h, exp[3]), max(0, exp[0]):min(w, exp[2])]
                if crop.size == 0:
                    continue

                multi_hot = np.zeros(NUM_CLASSES, dtype=np.float32)
                multi_hot[ann["cls"]] = 1.0

                for j, other_ann in enumerate(annotations):
                    if i == j or other_ann["cls"] == ann["cls"]:
                        continue
                    iou = compute_iou(ann["orig_box"], other_ann["orig_box"])
                    if iou >= self.overlap_th:
                        multi_hot[other_ann["cls"]] = 1.0

                if multi_hot.sum() > 1:
                    self.multi_label_count += 1

                self.samples.append((crop, multi_hot, img_name))

        total = len(self.samples)
        pct = 100.0 * self.multi_label_count / max(total, 1)
        print(f"[{split.upper()}] Loaded {total} crops | {self.multi_label_count} multi-label ({pct:.1f}%)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label, img_id = self.samples[idx]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), img_id


# ================= MODELS =================
class LeNetMultiLabel(nn.Module):
    """LeNet-style CNN adapted for RGB 224x224 inputs and multi-label outputs."""
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.gap = nn.AdaptiveAvgPool2d((5, 5))
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.dropout = nn.Dropout(0.3)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)


def build_model(model_name: str):
    model_name = model_name.lower().strip()

    if model_name == "alexnet":
        print("[MODEL] Loading AlexNet with custom multi-label head")
        try:
            weights = models.AlexNet_Weights.IMAGENET1K_V1
        except AttributeError:
            weights = "IMAGENET1K_V1"
        model = models.alexnet(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, NUM_CLASSES)
        return model

    if model_name == "lenet":
        print("[MODEL] Loading custom LeNet-style CNN")
        return LeNetMultiLabel(NUM_CLASSES)

    raise ValueError(f"Unsupported MODEL_NAME: {model_name}")


def get_trainable_layers_info(model_name: str):
    if model_name == "alexnet":
        return {
            "gradcam_target": lambda model: [model.features[10]],
        }
    return {
        "gradcam_target": lambda model: [model.conv2],
    }


def configure_phase(model, model_name: str, phase: int):
    model_name = model_name.lower().strip()

    if model_name == "alexnet":
        if phase == 1:
            for p in model.features.parameters():
                p.requires_grad = False
            for p in model.classifier.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=ALEXNET_PHASE1_EPOCHS, T_mult=1, eta_min=1e-5
            )
            return {
                "name": "phase1",
                "epochs": ALEXNET_PHASE1_EPOCHS,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "cutmix": None,
                "description": "Classifier head only",
            }

        if phase == 2:
            for p in model.features.parameters():
                p.requires_grad = False
            for p in model.features[8:].parameters():
                p.requires_grad = True
            for p in model.classifier.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.features[8:].parameters(), "lr": 1e-4},
                {"params": model.classifier.parameters(), "lr": 5e-4},
            ], weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=ALEXNET_PHASE2_EPOCHS, T_mult=1, eta_min=1e-6
            )
            return {
                "name": "phase2",
                "epochs": ALEXNET_PHASE2_EPOCHS,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "cutmix": cutmix_mixup,
                "description": "Unfreeze late AlexNet conv blocks",
            }

        if phase == 3:
            for p in model.features.parameters():
                p.requires_grad = True
            for p in model.classifier.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": model.features[:8].parameters(), "lr": 1e-5},
                {"params": model.features[8:].parameters(), "lr": 5e-5},
                {"params": model.classifier.parameters(), "lr": 1e-4},
            ], weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=ALEXNET_PHASE3_EPOCHS, T_mult=1, eta_min=1e-7
            )
            return {
                "name": "phase3",
                "epochs": ALEXNET_PHASE3_EPOCHS,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "cutmix": cutmix_mixup,
                "description": "Full AlexNet fine-tuning",
            }

    elif model_name == "lenet":
        for p in model.parameters():
            p.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=1, eta_min=1e-5
        )
        return {
            "name": "phase1",
            "epochs": LENET_EPOCHS,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "cutmix": cutmix_mixup,
            "description": "Single-stage LeNet training from scratch",
        }

    raise ValueError(f"Unsupported MODEL_NAME: {model_name}")


# ================= TRAINING =================
def train_one_epoch(model, loader, optimizer, criterion, cutmix_fn=None):
    model.train()
    running_loss = 0.0
    num_batches = 0

    for imgs, labels, _ in loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)

        if cutmix_fn is not None:
            imgs, labels = cutmix_fn(imgs, labels)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)


def evaluate_crop_level(model, eval_loader):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels, _ in eval_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= CONF_THRESHOLD).astype(np.float32)
            all_labels.append(labels.numpy())
            all_preds.append(preds)
            all_probs.append(probs)

    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)
    all_probs = np.vstack(all_probs)
    return all_labels, all_preds, all_probs


def evaluate_tta(model, tta_ds):
    model.eval()
    tta_labels, tta_preds = [], []

    with torch.no_grad():
        for idx in range(len(tta_ds)):
            _, label, _ = tta_ds[idx]
            underlying_ds = tta_ds.datasets[0] if idx < len(tta_ds.datasets[0]) else tta_ds.datasets[1]
            local_idx = idx if idx < len(tta_ds.datasets[0]) else idx - len(tta_ds.datasets[0])
            raw_crop, _, _ = underlying_ds.samples[local_idx]
            raw_crop_rgb = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2RGB)

            probs_list = []
            for tfm in tta_tfms_list:
                aug_tensor = tfm(raw_crop_rgb).unsqueeze(0).to(DEVICE)
                logits = model(aug_tensor)
                probs = torch.sigmoid(logits).cpu().numpy()[0]
                probs_list.append(probs)

            avg_probs = np.mean(probs_list, axis=0)
            pred = (avg_probs >= CONF_THRESHOLD).astype(np.float32)
            tta_labels.append(label.numpy())
            tta_preds.append(pred)

    return np.array(tta_labels), np.array(tta_preds)


def save_training_curves(history):
    losses = history["losses"]
    lrs = history["lrs"]
    phase_boundaries = history["phase_boundaries"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(range(1, len(losses) + 1), losses, linewidth=2)
    for boundary in phase_boundaries[:-1]:
        axes[0].axvline(boundary + 0.5, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_title(f"Training Loss — {MODEL_NAME}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(range(1, len(lrs) + 1), lrs, linewidth=2)
    for boundary in phase_boundaries[:-1]:
        axes[1].axvline(boundary + 0.5, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_title(f"Learning Rate — {MODEL_NAME}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("LR")
    axes[1].set_yscale("log")

    plt.tight_layout()
    out_path = os.path.join(METRICS_DIR, "training_curves.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] Training curves: {out_path}")


def save_sample_predictions(model, val_ds):
    saved = defaultdict(int)
    max_per_class = 3
    model.eval()
    with torch.no_grad():
        for idx in range(len(val_ds)):
            raw_crop, gt_label, img_id = val_ds.samples[idx]
            primary_gt = CLASSES[int(gt_label.argmax())]
            if saved[primary_gt] >= max_per_class:
                continue

            rgb_crop = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2RGB)
            input_tensor = eval_tfms(rgb_crop).unsqueeze(0).to(DEVICE)
            logits = model(input_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
            pred_classes = [CLASSES[i] for i in range(NUM_CLASSES) if probs[i] >= CONF_THRESHOLD]
            gt_classes = [CLASSES[i] for i in range(NUM_CLASSES) if gt_label[i] > 0.5]

            vis_img = raw_crop.copy()
            cv2.putText(vis_img, f"GT: {', '.join(gt_classes)}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(vis_img, f"PRED: {', '.join(pred_classes) if pred_classes else 'None'}", (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            out_dir = os.path.join(SAMPLE_DIR, primary_gt)
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, f"sample_{img_id}_{idx}.jpg"), vis_img)
            saved[primary_gt] += 1
            if all(saved[c] >= max_per_class for c in CLASSES):
                break
    print(f"[SAVED] Sample predictions: {SAMPLE_DIR}")


# ================= MAIN =================
print("\n" + "=" * 70)
print(f"DEFECTIQ TRAINING — BACKBONE: {MODEL_NAME.upper()}")
print("=" * 70)
print(f"Device: {DEVICE}")
print(f"Classes: {CLASSES}")
print(f"Dataset root: {DATASET_ROOT}")
print(f"Multi-label IoU threshold: {IOU_OVERLAP_TH}")
print()

train_ds = MultiLabelYOLODataset("train", train_tfms, overlap_iou_th=IOU_OVERLAP_TH)
if len(train_ds) == 0:
    raise RuntimeError("Training dataset is empty. Check DATASET_ROOT and train/images + train/labels.")

all_train_labels = np.array([lbl for _, lbl, _ in train_ds.samples])
pos_counts = all_train_labels.sum(axis=0)
neg_counts = len(all_train_labels) - pos_counts
pos_weight = torch.tensor(neg_counts / np.maximum(pos_counts, 1), dtype=torch.float32).to(DEVICE)

print("[CLASS DISTRIBUTION]")
for i, cls in enumerate(CLASSES):
    print(f"  {cls:>20s}: {int(pos_counts[i]):4d} positive | pos_weight: {pos_weight[i]:.2f}")

class_weights_np = 1.0 / np.maximum(pos_counts, 1)
sample_weights = []
for _, lbl, _ in train_ds.samples:
    active = np.where(lbl > 0.5)[0]
    weight = max(class_weights_np[c] for c in active) if len(active) > 0 else 1.0
    sample_weights.append(weight)

sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE == "cuda"),
)

cutmix_mixup = CutMixMixUp(cutmix_alpha=1.0, mixup_alpha=0.2, prob=0.5, switch_prob=0.5)
model = build_model(MODEL_NAME).to(DEVICE)
criterion = FocalBCEWithLogitsLoss(gamma=2.0, pos_weight=pos_weight, label_smoothing=LABEL_SMOOTHING)

history = {"losses": [], "lrs": [], "phase_boundaries": []}
total_epochs_done = 0

if MODEL_NAME == "alexnet":
    phases = [1, 2, 3]
else:
    phases = [1]

for phase_idx in phases:
    phase_cfg = configure_phase(model, MODEL_NAME, phase_idx)
    optimizer = phase_cfg["optimizer"]
    scheduler = phase_cfg["scheduler"]
    print("\n" + "=" * 70)
    print(f"[{phase_cfg['name'].upper()}] {phase_cfg['description']}")
    print(f"Epochs: {phase_cfg['epochs']}")
    print("=" * 70)

    for epoch in range(phase_cfg["epochs"]):
        avg_loss = train_one_epoch(model, train_loader, optimizer, criterion, cutmix_fn=phase_cfg["cutmix"])
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        history["losses"].append(avg_loss)
        history["lrs"].append(current_lr)
        print(f"  Epoch {epoch + 1:2d}/{phase_cfg['epochs']} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")

    total_epochs_done += phase_cfg["epochs"]
    history["phase_boundaries"].append(total_epochs_done)

# Save checkpoint
checkpoint = {
    "model_state_dict": model.state_dict(),
    "classes": CLASSES,
    "version": VERSION,
    "model_name": MODEL_NAME,
    "config": {
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "conf_threshold": CONF_THRESHOLD,
        "multi_label": True,
    },
}
torch.save(checkpoint, SAVE_MODEL)
print(f"\n[SAVED] Model checkpoint: {SAVE_MODEL}")

save_training_curves(history)

print("\n" + "=" * 70)
print("EVALUATION")
print("=" * 70)

eval_ds = ConcatDataset([
    MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
    MultiLabelYOLODataset("test", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
])
eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

all_labels, all_preds, all_probs = evaluate_crop_level(model, eval_loader)

print("\n[CROP-LEVEL MULTI-LABEL METRICS]")
print("-" * 50)
for i, cls_name in enumerate(CLASSES):
    y_true = all_labels[:, i]
    y_pred = all_preds[:, i]
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    support = int(y_true.sum())
    print(f"  {cls_name:>20s}  P:{prec:.3f}  R:{rec:.3f}  F1:{f1:.3f}  Support:{support}")

h_loss = hamming_loss(all_labels, all_preds)
subset_acc = (all_labels == all_preds).all(axis=1).mean()
prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
    all_labels, all_preds, average="macro", zero_division=0
)
prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
    all_labels, all_preds, average="weighted", zero_division=0
)

print(f"\n  {'Hamming Loss':>20s}: {h_loss:.4f}")
print(f"  {'Subset Accuracy':>20s}: {subset_acc:.4f}")
print(f"  {'Macro F1':>20s}: {f1_macro:.4f}")
print(f"  {'Weighted F1':>20s}: {f1_weighted:.4f}")
print(f"  {'Macro Precision':>20s}: {prec_macro:.4f}")
print(f"  {'Macro Recall':>20s}: {rec_macro:.4f}")

single_label_true = all_labels.argmax(axis=1)
single_label_pred = all_probs.argmax(axis=1)
report = classification_report(single_label_true, single_label_pred, target_names=CLASSES, digits=4, zero_division=0)
print("\n[SINGLE-LABEL EQUIVALENT REPORT]")
print(report)

with open(os.path.join(METRICS_DIR, "crop_level_metrics.txt"), "w", encoding="utf-8") as f:
    f.write("===== MULTI-LABEL METRICS =====\n")
    f.write(f"Hamming Loss: {h_loss:.4f}\n")
    f.write(f"Subset Accuracy: {subset_acc:.4f}\n")
    f.write(f"Macro F1: {f1_macro:.4f}\n")
    f.write(f"Weighted F1: {f1_weighted:.4f}\n\n")
    f.write("===== SINGLE-LABEL EQUIVALENT =====\n")
    f.write(report)

cm = confusion_matrix(single_label_true, single_label_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel("Predicted (argmax)")
plt.ylabel("Ground Truth (primary)")
plt.title(f"Crop-Level Confusion Matrix — {MODEL_NAME}")
plt.tight_layout()
cm_path = os.path.join(METRICS_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"[SAVED] Confusion matrix: {cm_path}")

co_gt = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
co_pred = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
for label_vec in all_labels:
    active = np.where(label_vec > 0.5)[0]
    for a in active:
        for b in active:
            co_gt[a][b] += 1
for pred_vec in all_preds:
    active = np.where(pred_vec > 0.5)[0]
    for a in active:
        for b in active:
            co_pred[a][b] += 1

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(co_gt, annot=True, fmt="d", cmap="YlOrRd", xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[0])
axes[0].set_title("Ground Truth Co-occurrence")
sns.heatmap(co_pred, annot=True, fmt="d", cmap="YlOrRd", xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[1])
axes[1].set_title("Predicted Co-occurrence")
plt.tight_layout()
co_path = os.path.join(METRICS_DIR, "cooccurrence_matrix.png")
plt.savefig(co_path, dpi=150)
plt.close()
print(f"[SAVED] Co-occurrence matrix: {co_path}")

print("\n[TTA EVALUATION]")
print("-" * 50)
tta_ds = ConcatDataset([
    MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
    MultiLabelYOLODataset("test", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
])
tta_labels, tta_preds = evaluate_tta(model, tta_ds)
tta_h_loss = hamming_loss(tta_labels, tta_preds)
tta_subset_acc = (tta_labels == tta_preds).all(axis=1).mean()
_, _, tta_f1_macro, _ = precision_recall_fscore_support(tta_labels, tta_preds, average="macro", zero_division=0)
_, _, tta_f1_weighted, _ = precision_recall_fscore_support(tta_labels, tta_preds, average="weighted", zero_division=0)
print(f"  {'Hamming Loss':>20s}: {tta_h_loss:.4f}  (no TTA: {h_loss:.4f})")
print(f"  {'Subset Accuracy':>20s}: {tta_subset_acc:.4f}  (no TTA: {subset_acc:.4f})")
print(f"  {'Macro F1':>20s}: {tta_f1_macro:.4f}  (no TTA: {f1_macro:.4f})")
print(f"  {'Weighted F1':>20s}: {tta_f1_weighted:.4f}  (no TTA: {f1_weighted:.4f})")

val_vis_ds = MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH)
save_sample_predictions(model, val_vis_ds)

summary = {
    "version": VERSION,
    "model": MODEL_NAME,
    "multi_label": True,
    "dataset_size": len(train_ds),
    "eval_size": len(eval_ds),
    "total_epochs": total_epochs_done,
    "metrics_no_tta": {
        "hamming_loss": float(h_loss),
        "subset_accuracy": float(subset_acc),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
    },
    "metrics_with_tta": {
        "hamming_loss": float(tta_h_loss),
        "subset_accuracy": float(tta_subset_acc),
        "macro_f1": float(tta_f1_macro),
        "weighted_f1": float(tta_f1_weighted),
    },
    "config": {
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "label_smoothing": LABEL_SMOOTHING,
        "overlap_iou_threshold": IOU_OVERLAP_TH,
        "conf_threshold": CONF_THRESHOLD,
    },
}
summary_path = os.path.join(METRICS_DIR, "metrics_summary.json")
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"[SAVED] Metrics summary: {summary_path}")

print("\n" + "=" * 70)
print("DONE")
print(f"Backbone: {MODEL_NAME}")
print(f"Model: {SAVE_MODEL}")
print(f"Metrics: {METRICS_DIR}")
print("=" * 70)

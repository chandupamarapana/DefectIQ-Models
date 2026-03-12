"""
DefectIQ v6 — Multi-Label Defect Classifier with Advanced Training Pipeline
=============================================================================
Key improvements over v5:
  1. Multi-label classification (sigmoid + BCEWithLogitsLoss) for co-occurring defects
  2. Focal Loss variant of BCE for hard-example mining
  3. CutMix + MixUp augmentation for regularization
  4. 3-phase progressive unfreezing with discriminative learning rates
  5. Cosine annealing with warm restarts scheduler
  6. Enhanced augmentation pipeline (rotation, Gaussian noise, coarse dropout)
  7. Increased dropout (0.4) in classifier head
  8. Label smoothing (built into BCE loss)
  9. Test-Time Augmentation (TTA) at inference
  10. Grad-CAM visualization for model explainability
  11. Multi-label aware evaluation metrics
  12. Training loss curve logging
  13. Co-occurrence matrix for defect analysis

Author: Chandupa Marapana (w1998720)
Project: DefectIQ — Post-Manufactured Plywood Defect Detection
"""

import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, ConcatDataset
from torchvision import models, transforms
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, hamming_loss
)
from collections import defaultdict
import seaborn as sns
import matplotlib.pyplot as plt
import random
import json
import time

# ================= CONFIG =================
DATASET_ROOT = "datasets/defects"
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS_PHASE1 = 10   # Head only
EPOCHS_PHASE2 = 15   # Last 3 backbone blocks
EPOCHS_PHASE3 = 10   # Last 5 backbone blocks (deeper fine-tuning)
SEED = 42
IOU_OVERLAP_TH = 0.3  # IoU threshold for assigning multiple labels to a crop
CONF_THRESHOLD = 0.5  # Sigmoid threshold for multi-label prediction
LABEL_SMOOTHING = 0.05  # Smoothing factor for BCE targets

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VERSION = "v6"
SAVE_MODEL = f"models/defect_classifier_{VERSION}/defect_classifier.pt"
METRICS_DIR = f"metrics/defect_classifier_{VERSION}"
SAMPLE_DIR = f"{METRICS_DIR}/samples"
GRADCAM_DIR = f"{METRICS_DIR}/gradcam"
for d in [SAMPLE_DIR, GRADCAM_DIR, os.path.dirname(SAVE_MODEL), METRICS_DIR]:
    os.makedirs(d, exist_ok=True)

CLASSES = [
    "bubbling",
    "delamination",
    "imprint_on_surface",
    "missing_edges",
    "missing_top_face",
    "warping"
]
NUM_CLASSES = len(CLASSES)

# Roboflow exports 7 classes (including plywood_sheet at index 5).
# This map converts Roboflow YOLO indices → our 6 defect-only indices.
# plywood_sheet (index 5) is mapped to -1 and skipped during loading.
ROBOFLOW_CLASSES = ['bubbling', 'delamination', 'imprint_on_surface',
                    'missing_edges', 'missing_top_face', 'plywood_sheet', 'warping']
ROBOFLOW_TO_DEFECT = {}
for rf_idx, rf_name in enumerate(ROBOFLOW_CLASSES):
    if rf_name in CLASSES:
        ROBOFLOW_TO_DEFECT[rf_idx] = CLASSES.index(rf_name)
    else:
        ROBOFLOW_TO_DEFECT[rf_idx] = -1  # skip (plywood_sheet)

# Defect co-occurrence pairs (known from domain knowledge)
# These pairs are causally linked and can co-occur in the same region
KNOWN_COOCCURRENCES = {
    ("delamination", "warping"): "Glue bond failure causes layer separation and board distortion",
    ("bubbling", "delamination"): "Steam trapped between layers causes both surface blistering and layer separation",
    ("missing_edges", "delamination"): "Edge delamination can progress to material loss at board edges",
    ("missing_top_face", "delamination"): "Severe delamination can cause top veneer to detach entirely",
}


# ================= FOCAL BCE LOSS (Multi-Label) =================
class FocalBCEWithLogitsLoss(nn.Module):
    """
    Focal Loss adapted for multi-label classification using BCE.
    Focuses training on hard-to-classify examples by down-weighting
    easy (well-classified) examples.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    Adapted from single-label (CE-based) to multi-label (BCE-based).

    Args:
        gamma (float): Focusing parameter. Higher = more focus on hard examples.
                        gamma=0 is equivalent to standard BCE. Default: 2.0
        pos_weight (Tensor): Per-class positive weight for imbalance handling.
        label_smoothing (float): Smooths targets from {0,1} to {eps, 1-eps}.
    """
    def __init__(self, gamma=2.0, pos_weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        # Apply label smoothing: targets go from {0,1} to {eps, 1-eps}
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Standard BCE with logits (numerically stable)
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=self.pos_weight,
            reduction='none'
        )

        # Focal modulation: down-weight easy examples
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        loss = focal_weight * bce_loss
        return loss.mean()


# ================= CUTMIX / MIXUP =================
class CutMixMixUp:
    """
    Applies CutMix or MixUp augmentation to a batch of images and multi-hot labels.

    CutMix: Cuts a rectangular patch from one image and pastes onto another,
            mixing labels proportionally to the patch area.
    MixUp:  Linearly blends two images and their labels with a random ratio.

    Reference:
        CutMix - Yun et al., "CutMix: Regularization Strategy to Train Strong
                 Classifiers with Localizable Features", ICCV 2019
        MixUp  - Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018

    Args:
        cutmix_alpha (float): Beta distribution parameter for CutMix. Default: 1.0
        mixup_alpha (float): Beta distribution parameter for MixUp. Default: 0.2
        prob (float): Probability of applying augmentation per batch. Default: 0.5
        switch_prob (float): Probability of choosing CutMix over MixUp. Default: 0.5
    """
    def __init__(self, cutmix_alpha=1.0, mixup_alpha=0.2, prob=0.5, switch_prob=0.5):
        self.cutmix_alpha = cutmix_alpha
        self.mixup_alpha = mixup_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    def __call__(self, images, labels):
        if random.random() > self.prob:
            return images, labels

        batch_size = images.size(0)
        # Shuffle indices for pairing
        indices = torch.randperm(batch_size, device=images.device)

        if random.random() < self.switch_prob:
            # CutMix
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
            _, _, H, W = images.shape

            # Random box
            cut_ratio = np.sqrt(1.0 - lam)
            cut_w = int(W * cut_ratio)
            cut_h = int(H * cut_ratio)
            cx = random.randint(0, W)
            cy = random.randint(0, H)
            x1 = max(0, cx - cut_w // 2)
            y1 = max(0, cy - cut_h // 2)
            x2 = min(W, cx + cut_w // 2)
            y2 = min(H, cy + cut_h // 2)

            images[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]

            # Adjust lambda based on actual area
            lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
        else:
            # MixUp
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            images = lam * images + (1 - lam) * images[indices]

        # Mix labels (multi-hot vectors)
        labels = lam * labels + (1 - lam) * labels[indices]
        return images, labels


# ================= TRANSFORMS =================
# Enhanced augmentation pipeline for better generalization
train_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2,
        hue=0.05
    ),
    transforms.RandomGrayscale(p=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),  # Coarse dropout
])

eval_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# TTA augmentations (applied at inference time)
tta_tfms_list = [
    eval_tfms,  # Original
    transforms.Compose([  # Horizontal flip
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    transforms.Compose([  # Vertical flip
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    transforms.Compose([  # Slight brightness increase
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ColorJitter(brightness=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    transforms.Compose([  # Slight scale change
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.9, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
]


# ================= DATASET (Multi-Label Aware) =================
def compute_iou(box1, box2):
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


class MultiLabelYOLODataset(Dataset):
    """
    Dataset that loads YOLO-format annotations and creates multi-label crops.

    For each annotated bounding box, this creates a crop with expanded context.
    The PRIMARY label is the annotation's own class. ADDITIONAL labels are
    assigned if other bounding boxes from different classes overlap significantly
    (IoU > threshold), reflecting co-occurring defects in the same region.

    This handles the real-world scenario where warping and delamination, or
    bubbling and delamination, physically overlap on the same plywood region.

    Args:
        split (str): 'train', 'valid', or 'test'
        transform: torchvision transforms to apply
        expand_ratio (float): How much to expand bounding box for context (0.35 = 35%)
        overlap_iou_th (float): IoU threshold for assigning additional labels
    """
    def __init__(self, split, transform, expand_ratio=0.35, overlap_iou_th=0.3):
        self.samples = []       # (crop_image, multi_hot_label, img_name)
        self.transform = transform
        self.expand = expand_ratio
        self.overlap_th = overlap_iou_th
        self.multi_label_count = 0  # Track how many crops got multiple labels

        img_dir = f"{DATASET_ROOT}/{split}/images"
        lbl_dir = f"{DATASET_ROOT}/{split}/labels"

        if not os.path.exists(img_dir):
            print(f"[WARN] Directory not found: {img_dir}")
            return

        for img_name in sorted(os.listdir(img_dir)):
            img_path = os.path.join(img_dir, img_name)
            # Support both .jpg and .png
            base_name = os.path.splitext(img_name)[0]
            lbl_path = os.path.join(lbl_dir, base_name + ".txt")

            if not os.path.exists(lbl_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w, _ = img.shape

            # Parse all annotations for this image
            annotations = []
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])

                    # Remap Roboflow index to defect-only index
                    # Skips plywood_sheet (mapped to -1)
                    cls = ROBOFLOW_TO_DEFECT.get(cls, -1)
                    if cls == -1:
                        continue

                    # Convert YOLO normalized to pixel coords (without expansion)
                    orig_x1 = int((xc - bw / 2) * w)
                    orig_y1 = int((yc - bh / 2) * h)
                    orig_x2 = int((xc + bw / 2) * w)
                    orig_y2 = int((yc + bh / 2) * h)

                    # Expanded box for cropping (adds surrounding context)
                    exp_bw = bw * (1 + self.expand)
                    exp_bh = bh * (1 + self.expand)
                    exp_x1 = int((xc - exp_bw / 2) * w)
                    exp_y1 = int((yc - exp_bh / 2) * h)
                    exp_x2 = int((xc + exp_bw / 2) * w)
                    exp_y2 = int((yc + exp_bh / 2) * h)

                    annotations.append({
                        'cls': cls,
                        'orig_box': [orig_x1, orig_y1, orig_x2, orig_y2],
                        'exp_box': [exp_x1, exp_y1, exp_x2, exp_y2],
                    })

            # For each annotation, create a crop with multi-hot labels
            for i, ann in enumerate(annotations):
                exp = ann['exp_box']
                crop = img[
                    max(0, exp[1]):min(h, exp[3]),
                    max(0, exp[0]):min(w, exp[2])
                ]

                if crop.size == 0:
                    continue

                # Start with the primary label
                multi_hot = np.zeros(NUM_CLASSES, dtype=np.float32)
                multi_hot[ann['cls']] = 1.0

                # Check overlap with OTHER annotations of DIFFERENT classes
                for j, other_ann in enumerate(annotations):
                    if i == j or other_ann['cls'] == ann['cls']:
                        continue

                    iou = compute_iou(ann['orig_box'], other_ann['orig_box'])
                    if iou >= self.overlap_th:
                        multi_hot[other_ann['cls']] = 1.0

                if multi_hot.sum() > 1:
                    self.multi_label_count += 1

                self.samples.append((crop, multi_hot, img_name))

        total = len(self.samples)
        print(f"[{split.upper()}] Loaded {total} crops | "
              f"{self.multi_label_count} multi-label ({self.multi_label_count/max(1,total)*100:.1f}%)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label, img_id = self.samples[idx]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32), img_id


# ================= LOAD DATA =================
print("\n" + "="*60)
print("DEFECT IQ v6 — Multi-Label Training Pipeline")
print("="*60)
print(f"Device: {DEVICE}")
print(f"Classes: {CLASSES}")
print(f"Multi-label IoU threshold: {IOU_OVERLAP_TH}")
print()

train_ds = MultiLabelYOLODataset("train", train_tfms, overlap_iou_th=IOU_OVERLAP_TH)

# Compute per-class positive weights for imbalanced data
# pos_weight = num_negatives / num_positives for each class
all_labels = np.array([lbl for _, lbl, _ in train_ds.samples])
pos_counts = all_labels.sum(axis=0)
neg_counts = len(all_labels) - pos_counts
pos_weight = torch.tensor(neg_counts / np.maximum(pos_counts, 1), dtype=torch.float32).to(DEVICE)
print(f"\n[CLASS DISTRIBUTION]")
for i, cls in enumerate(CLASSES):
    print(f"  {cls:>20s}: {int(pos_counts[i]):4d} positive | pos_weight: {pos_weight[i]:.2f}")

# Weighted sampler — sample proportionally to rarest class in each crop
# For multi-label: weight by the rarest class present in the label vector
class_weights_np = 1.0 / np.maximum(pos_counts, 1)
sample_weights = []
for _, lbl, _ in train_ds.samples:
    # Use the maximum class weight among all positive classes
    active_classes = np.where(lbl > 0.5)[0]
    weight = max(class_weights_np[c] for c in active_classes) if len(active_classes) > 0 else 1.0
    sample_weights.append(weight)

sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=True if DEVICE == "cuda" else False
)

# CutMix/MixUp augmentor
cutmix_mixup = CutMixMixUp(cutmix_alpha=1.0, mixup_alpha=0.2, prob=0.5, switch_prob=0.5)


# ================= MODEL =================
print("\n[MODEL] Loading EfficientNet-B2 with custom multi-label head")
model = models.efficientnet_b2(weights="IMAGENET1K_V1")

# Replace classifier with dropout + linear for multi-label
# No softmax — sigmoid will be applied in the loss function (BCEWithLogitsLoss)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(in_features, NUM_CLASSES)  # Raw logits output, one per class
)
model.to(DEVICE)

# Loss function: Focal BCE with per-class weights and label smoothing
criterion = FocalBCEWithLogitsLoss(
    gamma=2.0,
    pos_weight=pos_weight,
    label_smoothing=LABEL_SMOOTHING
)

# Training history for loss curves
history = {
    'phase1_loss': [], 'phase2_loss': [], 'phase3_loss': [],
    'phase1_lr': [], 'phase2_lr': [], 'phase3_lr': []
}


# ================= TRAINING FUNCTION =================
def train_one_epoch(model, loader, optimizer, scheduler, criterion, cutmix_fn=None):
    """Train for one epoch with optional CutMix/MixUp."""
    model.train()
    running_loss = 0.0
    num_batches = 0

    for imgs, labels, _ in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        # Apply CutMix/MixUp augmentation
        if cutmix_fn is not None:
            imgs, labels = cutmix_fn(imgs, labels)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping for training stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)


# ================= PHASE 1: Train classifier head only =================
print("\n" + "="*60)
print("[PHASE 1] Training classifier head (backbone frozen)")
print(f"  Epochs: {EPOCHS_PHASE1} | LR: 1e-3 | CutMix/MixUp: OFF")
print("="*60)

# Freeze entire backbone
for p in model.features.parameters():
    p.requires_grad = False

optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=EPOCHS_PHASE1, T_mult=1, eta_min=1e-5
)
# Note: step scheduler per-epoch in Phase 1
scheduler_per_epoch = True

for epoch in range(EPOCHS_PHASE1):
    avg_loss = train_one_epoch(model, train_loader, optimizer, None, criterion, cutmix_fn=None)
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    history['phase1_loss'].append(avg_loss)
    history['phase1_lr'].append(current_lr)
    print(f"  Epoch {epoch+1:2d}/{EPOCHS_PHASE1} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")


# ================= PHASE 2: Unfreeze last 3 backbone blocks =================
print("\n" + "="*60)
print("[PHASE 2] Fine-tuning last 3 backbone blocks")
print(f"  Epochs: {EPOCHS_PHASE2} | Backbone LR: 1e-4 | Head LR: 5e-4 | CutMix/MixUp: ON")
print("="*60)

# Unfreeze last 3 feature blocks
for p in model.features[-3:].parameters():
    p.requires_grad = True

# Discriminative learning rates: lower for backbone, higher for head
optimizer = torch.optim.AdamW([
    {'params': model.features[-3:].parameters(), 'lr': 1e-4},
    {'params': model.classifier.parameters(), 'lr': 5e-4},
], weight_decay=0.01)

total_steps_p2 = EPOCHS_PHASE2 * len(train_loader)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=EPOCHS_PHASE2, T_mult=1, eta_min=1e-6
)

for epoch in range(EPOCHS_PHASE2):
    avg_loss = train_one_epoch(model, train_loader, optimizer, None, criterion, cutmix_fn=cutmix_mixup)
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    history['phase2_loss'].append(avg_loss)
    history['phase2_lr'].append(current_lr)
    print(f"  Epoch {epoch+1:2d}/{EPOCHS_PHASE2} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")


# ================= PHASE 3: Deeper fine-tuning =================
print("\n" + "="*60)
print("[PHASE 3] Deep fine-tuning (last 5 blocks)")
print(f"  Epochs: {EPOCHS_PHASE3} | Backbone LR: 1e-5 | Head LR: 1e-4 | CutMix/MixUp: ON")
print("="*60)

# Unfreeze last 5 blocks
for p in model.features[-5:].parameters():
    p.requires_grad = True

optimizer = torch.optim.AdamW([
    {'params': model.features[-5:-3].parameters(), 'lr': 1e-5},
    {'params': model.features[-3:].parameters(), 'lr': 5e-5},
    {'params': model.classifier.parameters(), 'lr': 1e-4},
], weight_decay=0.01)

scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=EPOCHS_PHASE3, T_mult=1, eta_min=1e-7
)

for epoch in range(EPOCHS_PHASE3):
    avg_loss = train_one_epoch(model, train_loader, optimizer, None, criterion, cutmix_fn=cutmix_mixup)
    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    history['phase3_loss'].append(avg_loss)
    history['phase3_lr'].append(current_lr)
    print(f"  Epoch {epoch+1:2d}/{EPOCHS_PHASE3} | Loss: {avg_loss:.4f} | LR: {current_lr:.2e}")


# ================= SAVE MODEL =================
torch.save({
    'model_state_dict': model.state_dict(),
    'classes': CLASSES,
    'version': VERSION,
    'config': {
        'image_size': IMAGE_SIZE,
        'num_classes': NUM_CLASSES,
        'conf_threshold': CONF_THRESHOLD,
        'multi_label': True,
    }
}, SAVE_MODEL)
print(f"\n[SAVED] Model checkpoint: {SAVE_MODEL}")


# ================= SAVE TRAINING CURVES =================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss curve
all_losses = history['phase1_loss'] + history['phase2_loss'] + history['phase3_loss']
epochs_range = range(1, len(all_losses) + 1)
colors = (['#3498db'] * EPOCHS_PHASE1 +
          ['#e67e22'] * EPOCHS_PHASE2 +
          ['#e74c3c'] * EPOCHS_PHASE3)

axes[0].bar(epochs_range, all_losses, color=colors, alpha=0.7)
axes[0].axvline(x=EPOCHS_PHASE1 + 0.5, color='gray', linestyle='--', alpha=0.5, label='Phase 2 start')
axes[0].axvline(x=EPOCHS_PHASE1 + EPOCHS_PHASE2 + 0.5, color='gray', linestyle=':', alpha=0.5, label='Phase 3 start')
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss (Focal BCE)")
axes[0].set_title("Training Loss Across 3 Phases")
axes[0].legend()

# Learning rate curve
all_lrs = history['phase1_lr'] + history['phase2_lr'] + history['phase3_lr']
axes[1].plot(epochs_range, all_lrs, color='#2ecc71', linewidth=2)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Learning Rate")
axes[1].set_title("Learning Rate Schedule (Cosine Annealing)")
axes[1].set_yscale('log')

plt.tight_layout()
plt.savefig(f"{METRICS_DIR}/training_curves.png", dpi=150)
plt.close()
print(f"[SAVED] Training curves: {METRICS_DIR}/training_curves.png")


# ================= EVALUATION =================
print("\n" + "="*60)
print("EVALUATION")
print("="*60)

eval_ds = ConcatDataset([
    MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
    MultiLabelYOLODataset("test", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
])
eval_loader = DataLoader(eval_ds, batch_size=16, shuffle=False, num_workers=0)

model.eval()


# ===== Standard evaluation (no TTA) =====
all_labels = []
all_preds = []
all_probs = []
image_preds = defaultdict(list)
image_gt = defaultdict(list)

with torch.no_grad():
    for imgs, labels, img_ids in eval_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= CONF_THRESHOLD).astype(np.float32)

        all_labels.append(labels.numpy())
        all_preds.append(preds)
        all_probs.append(probs)

        for p, gt, prob, img_id in zip(preds, labels.numpy(), probs, img_ids):
            image_preds[img_id].append(prob)
            image_gt[img_id].append(gt)

all_labels = np.vstack(all_labels)
all_preds = np.vstack(all_preds)
all_probs = np.vstack(all_probs)


# ===== Multi-Label Metrics =====
print("\n[CROP-LEVEL MULTI-LABEL METRICS]")
print("-" * 50)

# Per-class metrics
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

# Overall metrics
h_loss = hamming_loss(all_labels, all_preds)
# Subset accuracy (exact match — all labels correct for a sample)
subset_acc = (all_labels == all_preds).all(axis=1).mean()
# Sample-averaged F1
prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
    all_labels, all_preds, average='macro', zero_division=0
)
prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
    all_labels, all_preds, average='weighted', zero_division=0
)

print(f"\n  {'Hamming Loss':>20s}: {h_loss:.4f}  (lower is better)")
print(f"  {'Subset Accuracy':>20s}: {subset_acc:.4f}  (exact match)")
print(f"  {'Macro F1':>20s}: {f1_macro:.4f}")
print(f"  {'Weighted F1':>20s}: {f1_weighted:.4f}")
print(f"  {'Macro Precision':>20s}: {prec_macro:.4f}")
print(f"  {'Macro Recall':>20s}: {rec_macro:.4f}")


# ===== Also generate single-label metrics for backward compatibility with v5 =====
# (Convert multi-label predictions to single-label using argmax for comparison)
single_label_true = all_labels.argmax(axis=1)
single_label_pred = all_probs.argmax(axis=1)

crop_report = classification_report(
    single_label_true,
    single_label_pred,
    target_names=CLASSES,
    digits=4,
    zero_division=0
)
print("\n[SINGLE-LABEL EQUIVALENT REPORT (for v5 comparison)]")
print(crop_report)

with open(f"{METRICS_DIR}/crop_level_metrics.txt", "w") as f:
    f.write("===== MULTI-LABEL METRICS =====\n")
    f.write(f"Hamming Loss: {h_loss:.4f}\n")
    f.write(f"Subset Accuracy: {subset_acc:.4f}\n")
    f.write(f"Macro F1: {f1_macro:.4f}\n")
    f.write(f"Weighted F1: {f1_weighted:.4f}\n\n")
    f.write("===== SINGLE-LABEL EQUIVALENT (argmax) =====\n")
    f.write(crop_report)


# ================= CONFUSION MATRIX (single-label equivalent) =================
cm = confusion_matrix(single_label_true, single_label_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel("Predicted (argmax)")
plt.ylabel("Ground Truth (primary)")
plt.title(f"Crop-Level Confusion Matrix (v6 — single-label equivalent)")
plt.tight_layout()
plt.savefig(f"{METRICS_DIR}/confusion_matrix.png", dpi=150)
plt.close()


# ================= CO-OCCURRENCE ANALYSIS =================
print("\n[DEFECT CO-OCCURRENCE ANALYSIS]")
print("-" * 50)

# Count how often each pair of defects co-occurs in predictions
cooccurrence_pred = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
cooccurrence_gt = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

for label_vec in all_labels:
    active = np.where(label_vec > 0.5)[0]
    for a in active:
        for b in active:
            cooccurrence_gt[a][b] += 1

for pred_vec in all_preds:
    active = np.where(pred_vec > 0.5)[0]
    for a in active:
        for b in active:
            cooccurrence_pred[a][b] += 1

# Save co-occurrence heatmap (ground truth)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(cooccurrence_gt, annot=True, fmt="d", cmap="YlOrRd",
            xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[0])
axes[0].set_title("Ground Truth Co-occurrence")

sns.heatmap(cooccurrence_pred, annot=True, fmt="d", cmap="YlOrRd",
            xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[1])
axes[1].set_title("Predicted Co-occurrence")

plt.tight_layout()
plt.savefig(f"{METRICS_DIR}/cooccurrence_matrix.png", dpi=150)
plt.close()
print(f"[SAVED] Co-occurrence matrix: {METRICS_DIR}/cooccurrence_matrix.png")

# Print notable co-occurrences
for i in range(NUM_CLASSES):
    for j in range(i+1, NUM_CLASSES):
        if cooccurrence_gt[i][j] > 0:
            pair = (CLASSES[i], CLASSES[j])
            pair_rev = (CLASSES[j], CLASSES[i])
            reason = KNOWN_COOCCURRENCES.get(pair, KNOWN_COOCCURRENCES.get(pair_rev, ""))
            print(f"  {CLASSES[i]} + {CLASSES[j]}: {cooccurrence_gt[i][j]} GT / {cooccurrence_pred[i][j]} Pred")
            if reason:
                print(f"    Causal link: {reason}")


# ================= TEST-TIME AUGMENTATION EVALUATION =================
print("\n[TTA EVALUATION] (5 augmented views averaged)")
print("-" * 50)

# Reload eval dataset with raw images for TTA
tta_ds = ConcatDataset([
    MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
    MultiLabelYOLODataset("test", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH),
])

tta_labels = []
tta_preds = []

model.eval()
with torch.no_grad():
    for idx in range(len(tta_ds)):
        img_tensor, label, img_id = tta_ds[idx]

        # For TTA, we need the raw BGR crop — stored in the underlying dataset
        # Since we already have the transformed tensor, we'll use the raw samples
        # from the underlying datasets
        underlying_ds = tta_ds.datasets[0] if idx < len(tta_ds.datasets[0]) else tta_ds.datasets[1]
        local_idx = idx if idx < len(tta_ds.datasets[0]) else idx - len(tta_ds.datasets[0])

        raw_crop, _, _ = underlying_ds.samples[local_idx]
        raw_crop_rgb = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2RGB)

        # Apply each TTA transform and average predictions
        all_tta_probs = []
        for tfm in tta_tfms_list:
            aug_tensor = tfm(raw_crop_rgb).unsqueeze(0).to(DEVICE)
            logits = model(aug_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
            all_tta_probs.append(probs)

        avg_probs = np.mean(all_tta_probs, axis=0)
        pred = (avg_probs >= CONF_THRESHOLD).astype(np.float32)

        tta_labels.append(label.numpy())
        tta_preds.append(pred)

tta_labels = np.array(tta_labels)
tta_preds = np.array(tta_preds)

tta_h_loss = hamming_loss(tta_labels, tta_preds)
tta_subset_acc = (tta_labels == tta_preds).all(axis=1).mean()
_, _, tta_f1_macro, _ = precision_recall_fscore_support(
    tta_labels, tta_preds, average='macro', zero_division=0
)
_, _, tta_f1_weighted, _ = precision_recall_fscore_support(
    tta_labels, tta_preds, average='weighted', zero_division=0
)

print(f"  {'Hamming Loss':>20s}: {tta_h_loss:.4f}  (no TTA: {h_loss:.4f})")
print(f"  {'Subset Accuracy':>20s}: {tta_subset_acc:.4f}  (no TTA: {subset_acc:.4f})")
print(f"  {'Macro F1':>20s}: {tta_f1_macro:.4f}  (no TTA: {f1_macro:.4f})")
print(f"  {'Weighted F1':>20s}: {tta_f1_weighted:.4f}  (no TTA: {f1_weighted:.4f})")

# Save TTA comparison
with open(f"{METRICS_DIR}/tta_comparison.txt", "w") as f:
    f.write("===== TTA vs No-TTA Comparison =====\n\n")
    f.write(f"{'Metric':>20s} {'No TTA':>10s} {'With TTA':>10s} {'Delta':>10s}\n")
    f.write("-" * 55 + "\n")
    for name, no_tta, with_tta in [
        ("Hamming Loss", h_loss, tta_h_loss),
        ("Subset Accuracy", subset_acc, tta_subset_acc),
        ("Macro F1", f1_macro, tta_f1_macro),
        ("Weighted F1", f1_weighted, tta_f1_weighted),
    ]:
        delta = with_tta - no_tta
        direction = "+" if delta > 0 else ""
        f.write(f"{name:>20s} {no_tta:>10.4f} {with_tta:>10.4f} {direction}{delta:>9.4f}\n")


# ================= IMAGE-LEVEL ACCURACY =================
print("\n[IMAGE-LEVEL EVALUATION]")
print("-" * 50)

image_scores = defaultdict(lambda: np.zeros(NUM_CLASSES))
image_gt_sets = defaultdict(set)

with torch.no_grad():
    for imgs, labels, img_ids in eval_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()

        for prob, gt, img_id in zip(probs, labels.numpy(), img_ids):
            image_scores[img_id] = np.maximum(image_scores[img_id], prob)
            for c in np.where(gt > 0.5)[0]:
                image_gt_sets[img_id].add(c)

# Image-level: any predicted defect that is in GT counts as correct
TOP_K = 2
img_correct = 0
img_total = 0

for img_id in image_scores:
    scores = image_scores[img_id]
    gt_classes = image_gt_sets[img_id]

    top_k_preds = set(np.argsort(scores)[-TOP_K:].tolist())
    # Also add any class above threshold
    above_th = set(np.where(scores >= CONF_THRESHOLD)[0].tolist())
    pred_set = top_k_preds | above_th

    if any(p in gt_classes for p in pred_set):
        img_correct += 1
    img_total += 1

image_accuracy = img_correct / max(img_total, 1) * 100
print(f"  Image-level Top-{TOP_K} + threshold defect presence accuracy: {image_accuracy:.2f}%")

with open(f"{METRICS_DIR}/image_level_accuracy.txt", "w") as f:
    f.write(f"Image-level Top-{TOP_K} defect presence accuracy: {image_accuracy:.2f}%\n")
    f.write(f"Total images evaluated: {img_total}\n")
    f.write(f"Correctly identified: {img_correct}\n")


# ================= GRAD-CAM VISUALIZATION =================
print("\n[GRAD-CAM] Generating explainability visualizations")
print("-" * 50)

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    # Target layer: last convolutional block of EfficientNet-B2
    target_layers = [model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    # Generate Grad-CAM for a sample of validation crops
    val_ds = MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH)
    saved_per_class = defaultdict(int)
    MAX_GRADCAM = 3

    for idx in range(len(val_ds)):
        raw_crop, label, img_id = val_ds.samples[idx]
        primary_class = int(label.argmax())
        cls_name = CLASSES[primary_class]

        if saved_per_class[cls_name] >= MAX_GRADCAM:
            continue

        # Prepare normalized image for overlay
        rgb_crop = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb_crop, (IMAGE_SIZE, IMAGE_SIZE))
        rgb_float = rgb_resized.astype(np.float32) / 255.0

        # Prepare tensor input
        input_tensor = eval_tfms(rgb_crop).unsqueeze(0).to(DEVICE)

        # Generate Grad-CAM for the primary (GT) class
        targets = [ClassifierOutputTarget(primary_class)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]

        # Overlay heatmap on original image
        visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

        # Also get predicted classes for annotation
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        pred_classes = [CLASSES[i] for i in range(NUM_CLASSES) if probs[i] >= CONF_THRESHOLD]
        gt_classes = [CLASSES[i] for i in range(NUM_CLASSES) if label[i] > 0.5]

        # Save figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(rgb_resized)
        axes[0].set_title(f"Original\nGT: {', '.join(gt_classes)}", fontsize=10)
        axes[0].axis('off')

        axes[1].imshow(visualization)
        axes[1].set_title(f"Grad-CAM for: {cls_name}", fontsize=10)
        axes[1].axis('off')

        # Confidence bar chart
        axes[2].barh(CLASSES, probs, color=['#e74c3c' if p >= CONF_THRESHOLD else '#bdc3c7' for p in probs])
        axes[2].axvline(x=CONF_THRESHOLD, color='black', linestyle='--', linewidth=1)
        axes[2].set_xlim(0, 1)
        axes[2].set_title(f"Predicted: {', '.join(pred_classes) if pred_classes else 'None'}", fontsize=10)

        plt.tight_layout()
        out_dir = os.path.join(GRADCAM_DIR, cls_name)
        os.makedirs(out_dir, exist_ok=True)
        plt.savefig(os.path.join(out_dir, f"gradcam_{img_id}_{idx}.png"), dpi=100)
        plt.close()

        saved_per_class[cls_name] += 1

        # Check if we have enough for all classes
        if all(saved_per_class[c] >= MAX_GRADCAM for c in CLASSES):
            break

    print(f"  Saved Grad-CAM visualizations to {GRADCAM_DIR}/")

except ImportError:
    print("  [SKIP] pytorch-grad-cam not installed. Install with: pip install grad-cam")
    print("  Grad-CAM visualizations will be skipped.")


# ================= SAMPLE VISUALIZATIONS =================
print("\n[SAMPLE VIS] Saving sample predictions with bounding boxes")
val_vis_ds = MultiLabelYOLODataset("valid", eval_tfms, overlap_iou_th=IOU_OVERLAP_TH)
saved = defaultdict(int)
MAX_SAMPLES_PER_CLASS = 3

model.eval()
with torch.no_grad():
    for idx in range(len(val_vis_ds)):
        raw_crop, gt_label, img_id = val_vis_ds.samples[idx]
        primary_gt = CLASSES[int(gt_label.argmax())]

        if saved[primary_gt] >= MAX_SAMPLES_PER_CLASS:
            continue

        rgb_crop = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2RGB)
        input_tensor = eval_tfms(rgb_crop).unsqueeze(0).to(DEVICE)
        logits = model(input_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
        pred_classes = [CLASSES[i] for i in range(NUM_CLASSES) if probs[i] >= CONF_THRESHOLD]
        gt_classes = [CLASSES[i] for i in range(NUM_CLASSES) if gt_label[i] > 0.5]

        # Draw on original crop
        vis_img = raw_crop.copy()
        h, w = vis_img.shape[:2]
        cv2.putText(vis_img, f"GT: {', '.join(gt_classes)}", (5, 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(vis_img, f"PRED: {', '.join(pred_classes)}", (5, 45),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        out_dir = os.path.join(SAMPLE_DIR, primary_gt)
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, f"sample_{img_id}_{idx}.jpg"), vis_img)
        saved[primary_gt] += 1

        if all(saved[c] >= MAX_SAMPLES_PER_CLASS for c in CLASSES):
            break


# ================= SAVE FULL METRICS SUMMARY =================
summary = {
    'version': VERSION,
    'model': 'EfficientNet-B2',
    'multi_label': True,
    'dataset_size': len(train_ds),
    'eval_size': len(eval_ds),
    'training_phases': {
        'phase1': {'epochs': EPOCHS_PHASE1, 'final_loss': history['phase1_loss'][-1]},
        'phase2': {'epochs': EPOCHS_PHASE2, 'final_loss': history['phase2_loss'][-1]},
        'phase3': {'epochs': EPOCHS_PHASE3, 'final_loss': history['phase3_loss'][-1]},
    },
    'metrics_no_tta': {
        'hamming_loss': float(h_loss),
        'subset_accuracy': float(subset_acc),
        'macro_f1': float(f1_macro),
        'weighted_f1': float(f1_weighted),
    },
    'metrics_with_tta': {
        'hamming_loss': float(tta_h_loss),
        'subset_accuracy': float(tta_subset_acc),
        'macro_f1': float(tta_f1_macro),
        'weighted_f1': float(tta_f1_weighted),
    },
    'image_level_accuracy': float(image_accuracy),
    'config': {
        'focal_gamma': 2.0,
        'label_smoothing': LABEL_SMOOTHING,
        'dropout': 0.4,
        'cutmix_alpha': 1.0,
        'mixup_alpha': 0.2,
        'overlap_iou_threshold': IOU_OVERLAP_TH,
        'conf_threshold': CONF_THRESHOLD,
    }
}

with open(f"{METRICS_DIR}/metrics_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n[SAVED] Full metrics summary: {METRICS_DIR}/metrics_summary.json")

print("\n" + "="*60)
print(f"[DONE] DefectIQ v6 training and evaluation complete!")
print(f"  Model: {SAVE_MODEL}")
print(f"  Metrics: {METRICS_DIR}/")
print(f"  Grad-CAM: {GRADCAM_DIR}/")
print("="*60)
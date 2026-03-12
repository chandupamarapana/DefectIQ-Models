import os
import cv2
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, ConcatDataset
from torchvision import models, transforms
from sklearn.metrics import classification_report
from collections import Counter, defaultdict
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import random

# ================= CONFIG =================
DATASET_ROOT = "datasets/defects"
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS_PHASE1 = 15
EPOCHS_PHASE2 = 20
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAVE_MODEL = "models/defect_classifier_v5/defect_classifier.pt"
METRICS_DIR = "metrics/defect_classifier_v5"
SAMPLE_DIR = f"{METRICS_DIR}/samples"
os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(SAVE_MODEL), exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

CLASSES = [
    "bubbling",
    "delamination",
    "imprint_on_surface",
    "missing_edges",
    "missing_top_face",
    "warping"
]

# ================= TRANSFORMS =================
train_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2,0.2,0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

eval_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ================= DATASET =================
class YOLOContextDataset(Dataset):
    def __init__(self, split, transform, expand_ratio=0.35):
        self.samples = []
        self.transform = transform
        self.expand = expand_ratio

        img_dir = f"{DATASET_ROOT}/{split}/images"
        lbl_dir = f"{DATASET_ROOT}/{split}/labels"

        if not os.path.exists(img_dir):
            return

        for img_name in os.listdir(img_dir):
            img_path = os.path.join(img_dir, img_name)
            lbl_path = os.path.join(lbl_dir, img_name.replace(".jpg", ".txt"))

            if not os.path.exists(lbl_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w, _ = img.shape

            with open(lbl_path) as f:
                for line in f:
                    cls, xc, yc, bw, bh = map(float, line.split())
                    cls = int(cls)

                    bw *= (1 + self.expand)
                    bh *= (1 + self.expand)

                    x1 = int((xc - bw / 2) * w)
                    y1 = int((yc - bh / 2) * h)
                    x2 = int((xc + bw / 2) * w)
                    y2 = int((yc + bh / 2) * h)

                    crop = img[
                        max(0,y1):min(h,y2),
                        max(0,x1):min(w,x2)
                    ]

                    if crop.size == 0:
                        continue

                    self.samples.append((crop, cls, img_name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label, img_id = self.samples[idx]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(img)
        return img, label, img_id

# ================= LOAD DATA =================
train_ds = YOLOContextDataset("train", train_tfms)

train_labels = [lbl for _, lbl, _ in train_ds.samples]
class_counts = np.bincount(train_labels)
class_weights = 1. / class_counts
sample_weights = [class_weights[l] for l in train_labels]

sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
#class imbalance handler
train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    sampler=sampler
)

# ================= MODEL =================
model = models.efficientnet_b2(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

# ================= PHASE 1 =================
for p in model.features.parameters():
    p.requires_grad = False

optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=3e-4)

print("\n[PHASE 1] Training classifier head")
for epoch in range(EPOCHS_PHASE1):
    model.train()
    loss_sum = 0

    for imgs, labels, _ in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS_PHASE1} | Loss: {loss_sum/len(train_loader):.4f}")

# ================= PHASE 2 =================
for p in model.features[-3:].parameters():
    p.requires_grad = True

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

print("\n[PHASE 2] Fine-tuning backbone")
for epoch in range(EPOCHS_PHASE2):
    model.train()
    loss_sum = 0

    for imgs, labels, _ in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS_PHASE2} | Loss: {loss_sum/len(train_loader):.4f}")

# ================= SAVE =================
torch.save(model.state_dict(), SAVE_MODEL)

# ================= EVALUATION =================
eval_ds = ConcatDataset([
    YOLOContextDataset("valid", eval_tfms),
    YOLOContextDataset("test",  eval_tfms)
])

eval_loader = DataLoader(eval_ds, batch_size=16, shuffle=False)

model.eval()

crop_y_true, crop_y_pred = [], []
image_preds = defaultdict(list)
image_gt = defaultdict(list)

with torch.no_grad():
    for imgs, labels, img_ids in eval_loader:
        imgs = imgs.to(DEVICE)
        preds = model(imgs).argmax(1).cpu().numpy()

        for p, gt, img_id in zip(preds, labels.numpy(), img_ids):
            crop_y_pred.append(p)
            crop_y_true.append(gt)
            image_preds[img_id].append(p)
            image_gt[img_id].append(gt)

# ===== Crop-level report =====
crop_report = classification_report(
    crop_y_true,
    crop_y_pred,
    target_names=CLASSES,
    digits=4,
    zero_division=0
)

print("\n[CROP-LEVEL REPORT]\n")
print(crop_report)

with open(f"{METRICS_DIR}/crop_level_metrics.txt", "w") as f:
    f.write(crop_report)

# ================= CONFUSION MATRIX (CROP-LEVEL) =================
cm = confusion_matrix(crop_y_true, crop_y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)
plt.xlabel("Predicted")
plt.ylabel("Ground Truth")
plt.title("Crop-Level Confusion Matrix")

plt.tight_layout()
plt.savefig(f"{METRICS_DIR}/confusion_matrix.png")
plt.close()

# ===== Image-level accuracy =====
from torch.nn.functional import softmax
from collections import defaultdict

# ===== Image-level TOP-1 defect presence accuracy =====
image_scores = defaultdict(lambda: np.zeros(len(CLASSES)))
image_gt = defaultdict(set)

model.eval()

with torch.no_grad():
    for imgs, labels, img_ids in eval_loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        probs = softmax(logits, dim=1).cpu().numpy()

        for prob, gt, img_id in zip(probs, labels.numpy(), img_ids):
            image_scores[img_id] = np.maximum(image_scores[img_id], prob)
            image_gt[img_id].add(gt)

TOP_K = 2  # industrial standard for defect inspection
CONF_TH = 0.35
correct = 0
total = 0

for img_id in image_scores:
    scores = image_scores[img_id]
    gt_classes = image_gt[img_id]

    top_k_preds = np.argsort(scores)[-TOP_K:]

    # If the model is very confident about one class, treat that as presence too
    top1 = int(np.argmax(scores))
    top1_conf = float(scores[top1])

    pred_set = set(top_k_preds.tolist())
    if top1_conf >= CONF_TH:
        pred_set.add(top1)

    if any(p in gt_classes for p in pred_set):
        correct += 1

    total += 1

# ================= VAL SAMPLE VISUALIZATION =================
val_vis_ds = YOLOContextDataset("valid", eval_tfms)
val_vis_loader = DataLoader(val_vis_ds, batch_size=1, shuffle=True)

saved = defaultdict(int)
MAX_SAMPLES_PER_CLASS = 3

model.eval()

with torch.no_grad():
    for crop, gt_label, img_id in val_vis_loader:
        crop = crop.to(DEVICE)
        pred = model(crop).argmax(1).item()

        gt_name = CLASSES[gt_label.item()]
        pred_name = CLASSES[pred]

        if saved[gt_name] >= MAX_SAMPLES_PER_CLASS:
            continue

        # Load full image again for drawing
        img_path = os.path.join(DATASET_ROOT, "valid", "images", img_id[0])
        lbl_path = os.path.join(DATASET_ROOT, "valid", "labels", img_id[0].replace(".jpg", ".txt"))

        img = cv2.imread(img_path)
        if img is None or not os.path.exists(lbl_path):
            continue

        h, w, _ = img.shape

        # Find corresponding GT box
        with open(lbl_path) as f:
            for line in f:
                cls, xc, yc, bw, bh = map(float, line.split())
                if int(cls) != gt_label.item():
                    continue

                x1 = int((xc - bw/2) * w)
                y1 = int((yc - bh/2) * h)
                x2 = int((xc + bw/2) * w)
                y2 = int((yc + bh/2) * h)
                break

        # Draw GT box
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(
            img,
            f"GT: {gt_name}",
            (x1, max(0,y1-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )

        # Draw predicted label
        cv2.putText(
            img,
            f"PRED: {pred_name}",
            (x1, y2+25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,0,255),
            2
        )

        out_dir = os.path.join(SAMPLE_DIR, gt_name)
        os.makedirs(out_dir, exist_ok=True)

        out_path = os.path.join(out_dir, img_id[0])
        cv2.imwrite(out_path, img)

        saved[gt_name] += 1




image_accuracy = correct / total * 100
print(f"\n[IMAGE-LEVEL TOP-{TOP_K} DEFECT PRESENCE ACCURACY]: {image_accuracy:.2f}%")

with open(f"{METRICS_DIR}/image_level_accuracy.txt", "w") as f:
    f.write(f"Image-level Top-{TOP_K} defect presence accuracy: {image_accuracy:.2f}%\n")


print("\n[DONE] V5 training and evaluation complete.")

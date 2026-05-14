import argparse
import os
import warnings
import random
from pathlib import Path
from copy import deepcopy
import yaml

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image
import segmentation_models_pytorch as smp

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
warnings.filterwarnings("ignore", category=UserWarning, message=".*Albumentations.*")

os.environ.setdefault("TMPDIR", "/tmp")
import tempfile

tempfile.tempdir = "/tmp"


# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_GPU = DEVICE.type == "cuda"
print(f"Using device: {DEVICE}")

if USE_GPU:
    torch.backends.cudnn.benchmark = True


# Config
_DEFAULT_CFG = Path(__file__).parent / "configs" / "unet_torch_cv_generalist.yaml"
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--config", type=Path, default=_DEFAULT_CFG)
_args, _ = _parser.parse_known_args()
with open(_args.config) as _f:
    _cfg = yaml.safe_load(_f)
SILVER_CLEAN_PATH = _cfg["silver_clean_path"]
SILVER_MASK_PATH = _cfg["silver_mask_path"]
GOLD_CLEAN_PATH = _cfg["gold_clean_path"]
GOLD_MASK_PATH = _cfg["gold_mask_path"]
MODEL_DIR = _cfg["model_dir"]
VISUALIZATION_DIR = _cfg["visualization_dir"]
BATCH_SIZE = _cfg["batch_size"]
EPOCHS = _cfg["epochs"]
N_FOLDS = _cfg["n_folds"]
GOLD_OVERSAMPLING_FACTOR = _cfg["gold_oversampling_factor"]
LOSS_FN_NAME = _cfg.get("loss_fn", "combined_loss")
LR = _cfg["lr"]
WEIGHT_DECAY = _cfg["weight_decay"]
SCHEDULER_FACTOR = _cfg["scheduler_factor"]
SCHEDULER_PATIENCE = _cfg["scheduler_patience"]
SCHEDULER_MIN_LR = _cfg["scheduler_min_lr"]
EARLY_STOPPING_PATIENCE = _cfg["early_stopping_patience"]
CLASS_WEIGHTS = torch.tensor(_cfg["class_weights"], dtype=torch.float32).to(DEVICE)
GRAD_CLIP = _cfg.get("grad_clip", 0)

IMG_HEIGHT, IMG_WIDTH = 512, 512
NUM_CLASSES = 3
CLASS_NAMES = ["Background", "Cancer", "Other Tissue"]
CLASS_MAPPING = {
    (0, 0, 0): 0,      # Black  - Background
    (245, 66, 66): 1,  # Red    - Cancer
    (66, 135, 245): 2, # Blue   - Other tissue
}

Path(VISUALIZATION_DIR).mkdir(parents=True, exist_ok=True)
Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)


# Cases
ALL_CASES = [
    "4",
    "3",
    "1",
    "5",
    "6",
    "7",
    "13",
    "9",
    "10",
    "11",
    "12",
    "2",
    "8",
    "0965acd1-3795-4a2e-9cf9-f76093e487e4_0",
    "0965acd1-3795-4a2e-9cf9-f76093e487e4_1",
    "0965acd1-3795-4a2e-9cf9-f76093e487e4_2",
    "0965acd1-3795-4a2e-9cf9-f76093e487e4_3",
    "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_0",
    "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_1",
    "1459e718-0e93-4c77-a805-ca39145a5afa_0",
    "1459e718-0e93-4c77-a805-ca39145a5afa_1",
    "27803a76-3bdb-450b-9db6-93f0ab617c36_0",
    "27803a76-3bdb-450b-9db6-93f0ab617c36_1",
    "27803a76-3bdb-450b-9db6-93f0ab617c36_2",
    "27803a76-3bdb-450b-9db6-93f0ab617c36_3",
    "be28ff4a-39d6-4251-8923-8c11f30b419b_0",
    "ce461028-cd14-4a27-88fa-17de478e6f59_0",
    "ce461028-cd14-4a27-88fa-17de478e6f59_1",
    "ce461028-cd14-4a27-88fa-17de478e6f59_8",
    "d20486c4-ae32-4633-ac24-653c2e377ac4_0",
    "d20486c4-ae32-4633-ac24-653c2e377ac4_1",
    "63c5b247-cd35-486a-9c18-a6d188b80378_0",
    "63c5b247-cd35-486a-9c18-a6d188b80378_1",
    "63c5b247-cd35-486a-9c18-a6d188b80378_2",
    "84d6c6b5-068c-4dcd-936b-ac4c4731375b_1",
    "84d6c6b5-068c-4dcd-936b-ac4c4731375b_2",
    "84d6c6b5-068c-4dcd-936b-ac4c4731375b_3",
    "e2b10816-15b2-4379-8069-cf8e7609f5dd_0",
    "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_0",
    "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_1",
    "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_2",
]


# Helpers
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def convert_mask_to_classes(mask_np: np.ndarray) -> np.ndarray:
    """RGB mask -> 2-D class-index array."""
    out = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)
    for color, idx in CLASS_MAPPING.items():
        out[np.all(mask_np == color, axis=-1)] = idx
    return out


def decode_mask_to_colors(mask: np.ndarray) -> np.ndarray:
    """2-D class-index array -> RGB image."""
    inv = {v: k for k, v in CLASS_MAPPING.items()}
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in inv.items():
        out[mask == cls] = color
    return out


# Augmentation
TRAIN_AUG = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=25, p=0.7),
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.GridDistortion(p=0.2),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(
            hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5
        ),
        A.OneOf([A.GaussNoise(p=0.5), A.Blur(blur_limit=3, p=0.5)], p=0.3),
    ]
)


# Dataset
class SegDataset(Dataset):
    def __init__(self, image_paths, mask_paths, augment: bool = False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = np.array(
            Image.open(self.image_paths[idx]).resize(
                (IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR
            )
        ).astype(np.uint8)
        mask = np.array(
            Image.open(self.mask_paths[idx]).resize(
                (IMG_WIDTH, IMG_HEIGHT), Image.NEAREST
            )
        ).astype(np.uint8)

        if mask.ndim == 2:
            mask_cls = mask
        else:
            mask_cls = convert_mask_to_classes(mask)

        if self.augment:
            aug = TRAIN_AUG(image=img, mask=mask_cls)
            img, mask_cls = aug["image"], aug["mask"]

        img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_cls.astype(np.int64))
        return img_tensor, mask_tensor


# Data Loading
def get_pairs_for_cases(clean_root, mask_root, case_list):
    clean_root, mask_root = Path(clean_root), Path(mask_root)
    pairs = []
    for case_id in case_list:
        case_dir = clean_root / case_id
        if not (case_dir.exists() and case_dir.is_dir()):
            continue
        for img_file in sorted(case_dir.glob("*.png")):
            mask_file = mask_root / case_id / f"{img_file.stem}_mask{img_file.suffix}"
            if mask_file.exists():
                pairs.append((str(img_file), str(mask_file)))
    return pairs


def build_pairs_for_cases(case_list):
    """Returns (silver_pairs, gold_pairs) for a given case list."""
    silver = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, case_list)
    gold = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, case_list)
    return silver, gold


def make_train_val_pairs(train_cases, val_cases):
    s_train, g_train = build_pairs_for_cases(train_cases)
    s_val, g_val = build_pairs_for_cases(val_cases)

    os_factor = GOLD_OVERSAMPLING_FACTOR

    g_train_os = g_train * os_factor
    train_pairs = s_train + g_train_os
    val_pairs = s_val + g_val

    random.shuffle(train_pairs)
    random.shuffle(val_pairs)

    return train_pairs, val_pairs, len(g_train), len(g_val), os_factor


# Model
def build_unet():
    backbone = "se_resnet50" if USE_GPU else "mobilenet_v2"
    print(f"Building U-Net with backbone: {backbone}")
    model = smp.Unet(
        encoder_name=backbone,
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,
    )
    return model.to(DEVICE)


# Loss Functions
SMOOTH = 1e-5


def weighted_dice_loss(logits, targets):
    """Weighted per-class Dice loss (targets are class indices)."""
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, NUM_CLASSES).permute(0, 3, 1, 2).float()

    loss = 0.0
    for i in range(NUM_CLASSES):
        p, t = probs[:, i], one_hot[:, i]
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        dice = (2.0 * inter + SMOOTH) / (union + SMOOTH)
        loss += CLASS_WEIGHTS[i] * (1.0 - dice)
    return loss / NUM_CLASSES


def weighted_focal_loss(logits, targets, gamma=2.0):
    """Focal loss with per-class weights (targets are class indices)."""
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()

    w = CLASS_WEIGHTS[targets]
    lp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

    loss = -w * (1.0 - pt) ** gamma * lp
    return loss.mean()


def asymmetric_focal_loss(logits, targets, gamma_pos=2.0, gamma_neg=4.0):
    """Asymmetric focal loss focused on Cancer class (index 1)."""
    probs = F.softmax(logits, dim=1)
    p_c = probs[:, 1]
    t_c = (targets == 1).float()

    p_c = p_c.clamp(1e-7, 1.0 - 1e-7)
    pos_loss = -t_c * (1.0 - p_c).pow(gamma_pos) * p_c.log()
    neg_loss = -(1.0 - t_c) * p_c.pow(gamma_neg) * (1.0 - p_c).log()
    return (pos_loss + neg_loss).mean()


def combined_loss(logits, targets):
    return 0.5 * weighted_focal_loss(logits, targets) + 0.5 * weighted_dice_loss(
        logits, targets
    )


# Active loss
_LOSS_MAP = {
    "asymmetric_focal_loss": asymmetric_focal_loss,
    "combined_loss": combined_loss,
    "weighted_focal_loss": weighted_focal_loss,
    "weighted_dice_loss": weighted_dice_loss,
}
if LOSS_FN_NAME not in _LOSS_MAP:
    raise ValueError(
        f"Unknown loss_fn '{LOSS_FN_NAME}'. Choose from: {list(_LOSS_MAP)}"
    )
LOSS_FN = _LOSS_MAP[LOSS_FN_NAME]


# Metrics
@torch.no_grad()
def compute_metrics(logits, targets):
    """Returns dict of scalar metric values."""
    logits = logits.float()
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, NUM_CLASSES).permute(0, 3, 1, 2).float()

    results = {}
    for cls_idx, cls_name in [(1, "cancer"), (2, "other")]:
        p = probs[:, cls_idx]
        t = one_hot[:, cls_idx]
        inter = (p * t).sum()
        sum_pt = p.sum() + t.sum()
        union = sum_pt - inter
        results[f"f1_{cls_name}"] = ((2.0 * inter + SMOOTH) / (sum_pt + SMOOTH)).item()
        results[f"iou_{cls_name}"] = ((inter + SMOOTH) / (union + SMOOTH)).item()

    fg_probs = probs[:, 1:]
    fg_true = one_hot[:, 1:]
    inter_fg = (fg_probs * fg_true).sum(dim=(0, 2, 3))
    union_fg = fg_probs.sum(dim=(0, 2, 3)) + fg_true.sum(dim=(0, 2, 3)) - inter_fg
    results["f1_mean"] = (
        (
            (2.0 * inter_fg + SMOOTH)
            / (
                inter_fg
                + SMOOTH
                + fg_probs.sum(dim=(0, 2, 3))
                + fg_true.sum(dim=(0, 2, 3))
                + SMOOTH
            )
        )
        .mean()
        .item()
    )
    results["iou_mean"] = ((inter_fg + SMOOTH) / (union_fg + SMOOTH)).mean().item()
    return results


# Training & Validation Loops
def train_one_epoch(model, loader, optimizer, scaler):
    model.train()
    total_loss = 0.0
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        with torch.autocast(
            device_type=DEVICE.type, dtype=torch.float16, enabled=USE_GPU
        ):
            logits = model(imgs)
            loss = LOSS_FN(logits, masks)
        scaler.scale(loss).backward()
        if GRAD_CLIP > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader):
    model.eval()
    total_loss = 0.0
    agg_metrics = {}

    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        with torch.autocast(
            device_type=DEVICE.type, dtype=torch.float16, enabled=USE_GPU
        ):
            logits = model(imgs)
            loss = LOSS_FN(logits, masks)
        total_loss += loss.item()
        for k, v in compute_metrics(logits, masks).items():
            agg_metrics[k] = agg_metrics.get(k, 0.0) + v

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in agg_metrics.items()}


# Visualization
def plot_fold_history(history: dict, fold: int):
    fig, axs = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle(f"Fold {fold} -- Training History", fontsize=18)
    epochs = range(1, len(history["train_loss"]) + 1)

    axs[0, 0].plot(epochs, history["train_loss"], label="Train")
    axs[0, 0].plot(epochs, history["val_loss"], label="Val")
    axs[0, 0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axs[0, 0].legend()
    axs[0, 0].grid(linestyle="--")

    axs[0, 1].plot(epochs, history["val_f1_cancer"], label="Val F1 Cancer")
    axs[0, 1].plot(epochs, history["val_f1_other"], label="Val F1 Other")
    axs[0, 1].set(title="Val F1 by Class", xlabel="Epoch", ylabel="F1", ylim=(0, 1))
    axs[0, 1].legend()
    axs[0, 1].grid(linestyle="--")

    axs[1, 0].plot(epochs, history["val_iou_cancer"], label="Val IoU Cancer")
    axs[1, 0].plot(epochs, history["val_iou_other"], label="Val IoU Other")
    axs[1, 0].set(title="Val IoU by Class", xlabel="Epoch", ylabel="IoU", ylim=(0, 1))
    axs[1, 0].legend()
    axs[1, 0].grid(linestyle="--")

    axs[1, 1].plot(epochs, history["val_f1_cancer"], label="Cancer")
    axs[1, 1].plot(epochs, history["val_iou_cancer"], label="Cancer IoU")
    axs[1, 1].set(title="Cancer F1 vs IoU", xlabel="Epoch", ylim=(0, 1))
    axs[1, 1].legend()
    axs[1, 1].grid(linestyle="--")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = Path(VISUALIZATION_DIR) / f"history_fold_{fold}.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved history plot -> {save_path}")


def visualize_predictions(model, loader, fold: int, num_samples=3):
    model.eval()
    imgs_cpu, true_cpu, pred_cpu = [], [], []

    with torch.no_grad():
        for imgs, masks in loader:
            preds = model(imgs.to(DEVICE)).argmax(dim=1).cpu()
            imgs_cpu.append(imgs)
            true_cpu.append(masks)
            pred_cpu.append(preds)
            if sum(len(x) for x in imgs_cpu) >= num_samples:
                break

    imgs_all = torch.cat(imgs_cpu)[:num_samples].permute(0, 2, 3, 1).numpy()
    true_all = torch.cat(true_cpu)[:num_samples].numpy()
    pred_all = torch.cat(pred_cpu)[:num_samples].numpy()

    fig, axes = plt.subplots(num_samples, 3, figsize=(15, num_samples * 5))
    fig.suptitle(f"Fold {fold} Predictions", fontsize=16)
    for i in range(num_samples):
        axes[i, 0].imshow(imgs_all[i])
        axes[i, 0].set_title("Image")
        axes[i, 0].axis("off")
        axes[i, 1].imshow(decode_mask_to_colors(true_all[i]))
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")
        axes[i, 2].imshow(decode_mask_to_colors(pred_all[i]))
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")
    plt.tight_layout()
    save_path = Path(VISUALIZATION_DIR) / f"predictions_fold_{fold}.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved predictions -> {save_path}")


def plot_confusion_matrix(model, loader, fold: int):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, masks in loader:
            preds = model(imgs.to(DEVICE)).argmax(dim=1).cpu().numpy()
            y_pred.append(preds.flatten())
            y_true.append(masks.numpy().flatten())

    cm = confusion_matrix(
        np.concatenate(y_true), np.concatenate(y_pred), normalize="true"
    )
    fig = plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title(f"Fold {fold} -- Confusion Matrix", fontsize=16)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    save_path = Path(VISUALIZATION_DIR) / f"cm_fold_{fold}.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved confusion matrix -> {save_path}")


def plot_cv_summary(all_fold_metrics: list[dict]):
    """Bar chart of mean +/- std across folds for key metrics."""
    keys = ["f1_cancer", "iou_cancer", "f1_other", "iou_other"]
    means = {k: np.mean([m[k] for m in all_fold_metrics]) for k in keys}
    stds = {k: np.std([m[k] for m in all_fold_metrics]) for k in keys}

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(keys))
    ax.bar(
        x,
        [means[k] for k in keys],
        yerr=[stds[k] for k in keys],
        capsize=6,
        color=["#e74c3c", "#c0392b", "#3498db", "#2980b9"],
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["F1 Cancer", "IoU Cancer", "F1 Other", "IoU Other"])
    ax.set_ylim(0, 1)
    ax.set_title("Cross-Validation Summary (mean +/- std)", fontsize=15)
    ax.grid(axis="y", linestyle="--")
    save_path = Path(VISUALIZATION_DIR) / "cv_summary.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved CV summary -> {save_path}")


# Main
def main():
    set_seed(42)
    print(f"\n{'=' * 55}")
    print(f"  K-Fold Cross-Validation  |  {N_FOLDS} folds  |  {DEVICE}")
    print(f"{'=' * 55}\n")

    cases_arr = np.array(ALL_CASES)

    gold_flags = np.array(
        [1 if Path(GOLD_CLEAN_PATH, c).exists() else 0 for c in ALL_CASES]
    )
    n_gold_cases = int(gold_flags.sum())
    print(f"  Gold-annotated cases: {n_gold_cases}/{len(ALL_CASES)}")

    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    all_fold_best = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(cases_arr, gold_flags), start=1
    ):
        train_cases = cases_arr[train_idx].tolist()
        val_cases = cases_arr[val_idx].tolist()

        print(f"\n{'-' * 50}")
        print(
            f"  FOLD {fold}/{N_FOLDS}  |  train cases: {len(train_cases)}  |  val cases: {len(val_cases)}"
        )
        print(f"{'-' * 50}")

        train_pairs, val_pairs, n_gold_tr, n_gold_val, os_factor = make_train_val_pairs(
            train_cases, val_cases
        )
        print(f"  Pairs -> train: {len(train_pairs)}  |  val: {len(val_pairs)}")
        print(
            f"  Gold patches  -> train: {n_gold_tr} (x{os_factor})  |  val: {n_gold_val}"
        )

        if not train_pairs:
            print("  [SKIP] No training data found for this fold.")
            continue

        if not USE_GPU and len(train_pairs) > 100:
            train_pairs = train_pairs[:100]
            val_pairs = val_pairs[:20]
            print("  CPU subset: train=100, val=20")

        t_imgs, t_msks = zip(*train_pairs)
        v_imgs, v_msks = zip(*val_pairs) if val_pairs else ([], [])

        train_ds = SegDataset(list(t_imgs), list(t_msks), augment=True)
        val_ds = SegDataset(list(v_imgs), list(v_msks), augment=False)

        num_workers = min(os.cpu_count() or 1, 16) if USE_GPU else 0
        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=USE_GPU,
            persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=USE_GPU,
            persistent_workers=(num_workers > 0),
        )

        model = build_unet()
        optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
            min_lr=SCHEDULER_MIN_LR,
        )
        scaler = torch.amp.GradScaler(enabled=USE_GPU)

        best_f1 = -1.0
        patience_cnt = 0
        PATIENCE = EARLY_STOPPING_PATIENCE
        best_weights = None

        history = {
            k: []
            for k in [
                "train_loss",
                "val_loss",
                "val_f1_cancer",
                "val_iou_cancer",
                "val_f1_other",
                "val_iou_other",
            ]
        }

        model_path = Path(MODEL_DIR) / f"best_model_fold_{fold}.pt"

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler)
            val_loss, val_metrics = validate(model, val_loader)
            f1_cancer = val_metrics["f1_cancer"]

            scheduler.step(f1_cancer)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_f1_cancer"].append(f1_cancer)
            history["val_iou_cancer"].append(val_metrics["iou_cancer"])
            history["val_f1_other"].append(val_metrics["f1_other"])
            history["val_iou_other"].append(val_metrics["iou_other"])

            print(
                f"  Epoch {epoch:03d}/{EPOCHS} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"F1_cancer={f1_cancer:.4f} | IoU_cancer={val_metrics['iou_cancer']:.4f}"
            )

            if f1_cancer > best_f1:
                best_f1 = f1_cancer
                best_weights = deepcopy(model.state_dict())
                torch.save(best_weights, model_path)
                patience_cnt = 0
                print(
                    f"    [ok] New best F1(cancer)={best_f1:.4f}  -> saved to {model_path}"
                )
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

        model.load_state_dict(best_weights)
        fold_metrics = {
            "fold": fold,
            "f1_cancer": best_f1,
            "iou_cancer": max(history["val_iou_cancer"]),
            "f1_other": max(history["val_f1_other"]),
            "iou_other": max(history["val_iou_other"]),
        }
        all_fold_best.append(fold_metrics)

        plot_fold_history(history, fold)
        if val_loader.dataset:
            visualize_predictions(model, val_loader, fold)
            plot_confusion_matrix(model, val_loader, fold)

    # Cross-validation summary
    if all_fold_best:
        print(f"\n{'=' * 55}")
        print("  CROSS-VALIDATION RESULTS")
        print(f"{'=' * 55}")
        for r in all_fold_best:
            print(
                f"  Fold {r['fold']}: F1_cancer={r['f1_cancer']:.4f}  "
                f"IoU_cancer={r['iou_cancer']:.4f}  "
                f"F1_other={r['f1_other']:.4f}  "
                f"IoU_other={r['iou_other']:.4f}"
            )

        keys = ["f1_cancer", "iou_cancer", "f1_other", "iou_other"]
        print("\n  Mean +/- Std:")
        for k in keys:
            vals = [r[k] for r in all_fold_best]
            print(f"    {k:15s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

        plot_cv_summary(all_fold_best)


if __name__ == "__main__":
    main()

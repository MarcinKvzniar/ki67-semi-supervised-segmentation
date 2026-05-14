import argparse
import os
import random
import warnings
from pathlib import Path
import yaml

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerConfig, SegformerForSemanticSegmentation

# Device
USE_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_GPU else "cpu")

if USE_GPU:
    print(f"GPU detected: {torch.cuda.get_device_name(0)}")
    print(
        f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    )
else:
    print("No GPU detected - using CPU for training")

# Config
_DEFAULT_CFG = Path(__file__).parent / "configs" / f"{Path(__file__).stem}.yaml"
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
LEARNING_RATE = _cfg["learning_rate"]
WEIGHT_DECAY = _cfg["weight_decay"]
EARLY_STOPPING_PATIENCE = _cfg["early_stopping_patience"]
SCHEDULER_PATIENCE = _cfg["scheduler_patience"]
SCHEDULER_FACTOR = _cfg["scheduler_factor"]
SCHEDULER_MIN_LR = _cfg["scheduler_min_lr"]
CLASS_WEIGHTS = torch.tensor(_cfg["class_weights"], dtype=torch.float32).to(DEVICE)
LOSS_FN_NAME = _cfg.get("loss_fn", "combined_loss")
GRAD_CLIP = _cfg.get("grad_clip", 0)

# Non-tunable constants
IMG_HEIGHT, IMG_WIDTH = 512, 512
NUM_CLASSES = 3
CLASS_NAMES = ["Background", "Cancer", "Other Tissue"]
CLASS_MAPPING = {
    (0, 0, 0): 0,      # Black - Background
    (245, 66, 66): 1,  # Red   - Cancer
    (66, 135, 245): 2, # Blue  - Other tissue
}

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

Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
Path(VISUALIZATION_DIR).mkdir(parents=True, exist_ok=True)


# Data helpers
def convert_mask_to_classes(mask_image):
    mask_array = np.array(mask_image)
    mask_classes = np.zeros((mask_array.shape[0], mask_array.shape[1]), dtype=np.uint8)
    for color, class_index in CLASS_MAPPING.items():
        mask_classes[np.all(mask_array == color, axis=-1)] = class_index
    return mask_classes


def get_pairs_for_cases(clean_root, mask_root, case_list):
    """Return list of (img_path_str, mask_path_str) for the given cases."""
    clean_root = Path(clean_root)
    mask_root = Path(mask_root)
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


def make_train_val_pairs(train_cases, val_cases):
    """Combine silver + gold, oversample gold for training."""
    s_train = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, train_cases)
    g_train = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, train_cases)
    s_val = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, val_cases)
    g_val = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, val_cases)

    g_train_os = g_train * GOLD_OVERSAMPLING_FACTOR
    train_pairs = s_train + g_train_os
    val_pairs = s_val + g_val

    random.shuffle(train_pairs)
    random.shuffle(val_pairs)
    return train_pairs, val_pairs, len(g_train), len(g_val), GOLD_OVERSAMPLING_FACTOR


# Dataset
class AreaDataset(Dataset):
    def __init__(self, image_paths, mask_paths, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        base_transforms = [
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
        if augment:
            self.transform = A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.ShiftScaleRotate(
                        shift_limit=0.0625, scale_limit=0.1, rotate_limit=25, p=0.7
                    ),
                    A.ElasticTransform(alpha=1, sigma=50, p=0.2),
                    A.GridDistortion(p=0.2),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2, contrast_limit=0.2, p=0.5
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=20,
                        sat_shift_limit=30,
                        val_shift_limit=20,
                        p=0.5,
                    ),
                    A.OneOf([A.GaussNoise(p=0.5), A.Blur(blur_limit=3, p=0.5)], p=0.3),
                    *base_transforms,
                ]
            )
        else:
            self.transform = A.Compose(base_transforms)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("RGB")
        image = image.resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR)
        mask = mask.resize((IMG_WIDTH, IMG_HEIGHT), Image.NEAREST)
        image = np.array(image)
        mask = convert_mask_to_classes(mask)
        t = self.transform(image=image, mask=mask)
        return t["image"], t["mask"].long()


# Model
def build_segformer():
    model_name = "nvidia/mit-b3" if USE_GPU else "nvidia/mit-b0"
    print(f"Building SegFormer: {model_name}")
    config = SegformerConfig.from_pretrained(model_name)
    config.num_labels = NUM_CLASSES
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name, config=config, ignore_mismatched_sizes=True
    )
    return model


# Loss
class CombinedLoss(nn.Module):
    def __init__(self, class_weights, gamma=2.0):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma

    def focal_loss(self, inputs, targets):
        ce = nn.functional.cross_entropy(
            inputs, targets, weight=self.class_weights, reduction="none"
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

    def dice_loss(self, inputs, targets):
        smooth = 1e-5
        inputs = torch.softmax(inputs, dim=1)
        tgt_oh = (
            nn.functional.one_hot(targets, num_classes=NUM_CLASSES)
            .permute(0, 3, 1, 2)
            .float()
        )
        loss = 0.0
        for i in range(NUM_CLASSES):
            inter = (inputs[:, i] * tgt_oh[:, i]).sum()
            union = inputs[:, i].sum() + tgt_oh[:, i].sum()
            loss += self.class_weights[i] * (
                1.0 - (2.0 * inter + smooth) / (union + smooth)
            )
        return loss / NUM_CLASSES

    def forward(self, inputs, targets):
        return 0.5 * self.focal_loss(inputs, targets) + 0.5 * self.dice_loss(
            inputs, targets
        )


_base_loss = CombinedLoss(CLASS_WEIGHTS, gamma=2.0)


def weighted_focal_loss(inputs, targets):
    return _base_loss.focal_loss(inputs, targets)


def weighted_dice_loss(inputs, targets):
    return _base_loss.dice_loss(inputs, targets)


def combined_loss(inputs, targets):
    return _base_loss(inputs, targets)


_LOSS_MAP = {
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
def _flat(pred, target):
    return pred.view(-1), target.view(-1)


def calculate_iou(pred, target):
    p, t = _flat(pred, target)
    ious = []
    for cls in range(1, NUM_CLASSES):
        pi, ti = p == cls, t == cls
        inter = (pi & ti).sum().float()
        union = (pi | ti).sum().float()
        ious.append(float("nan") if union == 0 else (inter / union).item())
    return float(np.nanmean(ious))


def calculate_f1(pred, target):
    p, t = _flat(pred, target)
    scores = []
    for cls in range(1, NUM_CLASSES):
        pi, ti = p == cls, t == cls
        inter = (pi & ti).sum().float()
        denom = pi.sum().float() + ti.sum().float()
        scores.append(float("nan") if denom == 0 else (2.0 * inter / denom).item())
    return float(np.nanmean(scores))


def calculate_f1_cancer(pred, target):
    p, t = _flat(pred, target)
    pi, ti = p == 1, t == 1
    inter = (pi & ti).sum().float()
    denom = pi.sum().float() + ti.sum().float()
    return float("nan") if denom == 0 else (2.0 * inter / denom).item()


def calculate_iou_cancer(pred, target):
    p, t = _flat(pred, target)
    pi, ti = p == 1, t == 1
    inter = (pi & ti).sum().float()
    union = (pi | ti).sum().float()
    return float("nan") if union == 0 else (inter / union).item()


# Train / validate one epoch
def _run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    totals = dict(loss=0.0, iou=0.0, f1=0.0, f1_cancer=0.0, iou_cancer=0.0)
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        pbar = tqdm(loader, desc="Train" if train else "Val ")
        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)
            if train:
                optimizer.zero_grad()
            logits = nn.functional.interpolate(
                model(pixel_values=images).logits,
                size=masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            loss = criterion(logits, masks)
            if train:
                loss.backward()
                if GRAD_CLIP > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            with torch.no_grad():
                preds = torch.argmax(logits, dim=1)
                totals["loss"] += loss.item()
                totals["iou"] += calculate_iou(preds, masks)
                totals["f1"] += calculate_f1(preds, masks)
                totals["f1_cancer"] += calculate_f1_cancer(preds, masks)
                totals["iou_cancer"] += calculate_iou_cancer(preds, masks)
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                f1_c=f"{totals['f1_cancer'] / max(pbar.n, 1):.4f}",
            )
    n = len(loader)
    return tuple(
        totals[k] / n for k in ("loss", "iou", "f1", "f1_cancer", "iou_cancer")
    )


def train_epoch(model, loader, criterion, optimizer, device):
    return _run_epoch(model, loader, criterion, optimizer, device, train=True)


def validate_epoch(model, loader, criterion, device):
    return _run_epoch(model, loader, criterion, None, device, train=False)


# Visualizations
def decode_mask_to_colors(mask):
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_index, color in {v: k for k, v in CLASS_MAPPING.items()}.items():
        out[mask == class_index] = color
    return out


def plot_fold_history(history, fold):
    try:
        fig, axs = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f"Fold {fold} -- Training History", fontsize=18)
        e = range(1, len(history["train_loss"]) + 1)

        axs[0, 0].plot(e, history["train_loss"], label="Train")
        axs[0, 0].plot(e, history["val_loss"], label="Val")
        axs[0, 0].set_title("Loss")
        axs[0, 0].legend()
        axs[0, 0].grid(linestyle="--")

        axs[0, 1].plot(e, history["train_f1_cancer"], label="Train")
        axs[0, 1].plot(e, history["val_f1_cancer"], label="Val")
        axs[0, 1].set_title("F1 Cancer")
        axs[0, 1].set_ylim(0, 1)
        axs[0, 1].legend()
        axs[0, 1].grid(linestyle="--")

        axs[1, 0].plot(e, history["train_iou_cancer"], label="Train")
        axs[1, 0].plot(e, history["val_iou_cancer"], label="Val")
        axs[1, 0].set_title("IoU Cancer")
        axs[1, 0].set_ylim(0, 1)
        axs[1, 0].legend()
        axs[1, 0].grid(linestyle="--")

        axs[1, 1].plot(e, history["lr"], color="orange")
        axs[1, 1].set_title("Learning Rate")
        axs[1, 1].set_yscale("log")
        axs[1, 1].grid(linestyle="--")

        plt.tight_layout()
        save_path = Path(VISUALIZATION_DIR) / f"history_fold_{fold}.png"
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Saved history plot -> {save_path}")
    except Exception as e:
        print(f"  Warning: history plot failed: {e}")


def plot_cv_summary(all_fold_best):
    keys = ["f1_cancer", "iou_cancer", "f1_mean", "iou_mean"]
    means = {k: np.mean([m[k] for m in all_fold_best]) for k in keys}
    stds = {k: np.std([m[k] for m in all_fold_best]) for k in keys}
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
    ax.set_xticklabels(["F1 Cancer", "IoU Cancer", "F1 Mean", "IoU Mean"])
    ax.set_ylim(0, 1)
    ax.set_title("Cross-Validation Summary (mean +/- std)", fontsize=15)
    ax.grid(axis="y", linestyle="--")
    save_path = Path(VISUALIZATION_DIR) / "cv_summary.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved CV summary -> {save_path}")


# Main
def main():
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if USE_GPU:
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(SEED)

    print(f"\n{'=' * 55}")
    print("  SegFormer K-Fold Cross-Validation (Tissue Area Seg.)")
    print(f"  {N_FOLDS} folds  |  device={DEVICE}  |  epochs={EPOCHS}")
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
            f"  FOLD {fold}/{N_FOLDS}  |  train: {len(train_cases)} cases  |  val: {len(val_cases)} cases"
        )
        print(f"{'-' * 50}")

        train_pairs, val_pairs, n_gold_tr, n_gold_val, os_factor = make_train_val_pairs(
            train_cases, val_cases
        )
        print(f"  Pairs -> train: {len(train_pairs)}  |  val: {len(val_pairs)}")
        print(f"  Gold  -> train: {n_gold_tr} (x{os_factor})  |  val: {n_gold_val}")

        if not train_pairs:
            print("  [SKIP] No training data found.")
            continue

        if not USE_GPU and len(train_pairs) > 1000:
            train_pairs = train_pairs[:100]
            val_pairs = val_pairs[:20]
            print("  CPU subset: train=100, val=20")

        t_imgs, t_msks = zip(*train_pairs)
        v_imgs, v_msks = zip(*val_pairs) if val_pairs else ([], [])

        num_workers = 2 if USE_GPU else 0
        train_loader = DataLoader(
            AreaDataset(list(t_imgs), list(t_msks), augment=True),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=USE_GPU,
            persistent_workers=(num_workers > 0),
        )
        val_loader = DataLoader(
            AreaDataset(list(v_imgs), list(v_msks), augment=False),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=USE_GPU,
            persistent_workers=(num_workers > 0),
        )

        model = build_segformer().to(DEVICE)
        criterion = LOSS_FN
        optimizer = optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
            min_lr=SCHEDULER_MIN_LR,
        )

        model_name = f"best_model_fold_{fold}.pt"
        model_path = Path(MODEL_DIR) / model_name

        history = {
            k: []
            for k in (
                "train_loss",
                "val_loss",
                "train_iou",
                "val_iou",
                "train_f1",
                "val_f1",
                "train_f1_cancer",
                "val_f1_cancer",
                "train_iou_cancer",
                "val_iou_cancer",
                "lr",
            )
        }

        best_val_f1_cancer = 0.0
        patience_counter = 0
        best_epoch = 1

        print(f"\n  --- Starting fold {fold} training ---")
        for epoch in range(EPOCHS):
            print(f"\n  Epoch {epoch + 1}/{EPOCHS}")

            tr_loss, tr_iou, tr_f1, tr_f1c, tr_iouc = train_epoch(
                model, train_loader, criterion, optimizer, DEVICE
            )
            vl_loss, vl_iou, vl_f1, vl_f1c, vl_iouc = validate_epoch(
                model, val_loader, criterion, DEVICE
            )

            scheduler.step(vl_f1c)
            current_lr = optimizer.param_groups[0]["lr"]

            for key, val in zip(
                history.keys(),
                [
                    tr_loss,
                    vl_loss,
                    tr_iou,
                    vl_iou,
                    tr_f1,
                    vl_f1,
                    tr_f1c,
                    vl_f1c,
                    tr_iouc,
                    vl_iouc,
                    current_lr,
                ],
            ):
                history[key].append(val)

            print(
                f"  Train -- loss:{tr_loss:.4f}  iou:{tr_iou:.4f}  f1:{tr_f1:.4f}  f1_cancer:{tr_f1c:.4f}"
            )
            print(
                f"  Val   -- loss:{vl_loss:.4f}  iou:{vl_iou:.4f}  f1:{vl_f1:.4f}  f1_cancer:{vl_f1c:.4f}"
            )
            print(f"  LR: {current_lr:.2e}")

            if vl_f1c > best_val_f1_cancer:
                best_val_f1_cancer = vl_f1c
                best_epoch = epoch + 1
                patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_f1_cancer": vl_f1c,
                        "val_f1": vl_f1,
                        "val_iou": vl_iou,
                        "val_iou_cancer": vl_iouc,
                        "val_loss": vl_loss,
                    },
                    model_path,
                )
                print(f"  [ok] Saved best model  (F1 Cancer={vl_f1c:.4f})")
            else:
                patience_counter += 1
                remaining = EARLY_STOPPING_PATIENCE - patience_counter
                print(
                    f"  No improvement ({patience_counter}/{EARLY_STOPPING_PATIENCE}), {remaining} left."
                )

            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n  Early stopping after epoch {epoch + 1}.")
                break

        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        fold_metrics = {
            "fold": fold,
            "f1_cancer": float(checkpoint["val_f1_cancer"]),
            "iou_cancer": float(checkpoint["val_iou_cancer"]),
            "f1_mean": float(checkpoint["val_f1"]),
            "iou_mean": float(checkpoint["val_iou"]),
        }
        all_fold_best.append(fold_metrics)
        print(
            f"\n  Fold {fold} best -- F1 Cancer: {fold_metrics['f1_cancer']:.4f}  "
            f"IoU Cancer: {fold_metrics['iou_cancer']:.4f}  (epoch {best_epoch})"
        )

        try:
            plot_fold_history(history, fold)
        except Exception as e:
            print(f"  Warning: history plot failed: {e}")

        del model, optimizer, scheduler, criterion, train_loader, val_loader
        torch.cuda.empty_cache() if USE_GPU else None

    # Cross-validation summary
    if all_fold_best:
        try:
            plot_cv_summary(all_fold_best)
        except Exception as e:
            print(f"  Warning: CV summary plot failed: {e}")

        print(f"\n{'=' * 55}")
        print("  CROSS-VALIDATION COMPLETE")
        print(f"{'=' * 55}")
        for k in ["f1_cancer", "iou_cancer", "f1_mean", "iou_mean"]:
            vals = [r[k] for r in all_fold_best]
            print(f"  {k:<15}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")


if __name__ == "__main__":
    main()

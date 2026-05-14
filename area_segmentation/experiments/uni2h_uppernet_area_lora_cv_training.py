import argparse
import math
import random
import warnings
from copy import deepcopy
from pathlib import Path
import yaml
import albumentations as A
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from albumentations.pytorch import ToTensorV2
from peft import LoraConfig, get_peft_model
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

# Device
USE_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_GPU else "cpu")

if USE_GPU:
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
    )
else:
    print("No GPU - using CPU")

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

# Hyper-parameters
INPUT_SIZE = _cfg["input_size"]
BATCH_SIZE = _cfg["batch_size"]
GRAD_ACCUM_STEPS = _cfg["grad_accum_steps"]
EPOCHS = _cfg["epochs"]
WARMUP_EPOCHS = _cfg["warmup_epochs"]
LR_LORA = _cfg["lr_lora"]
LR_DECODER = _cfg["lr_decoder"]
WEIGHT_DECAY = _cfg["weight_decay"]
GRAD_CLIP = _cfg["grad_clip"]
EARLY_STOPPING_PATIENCE = _cfg["early_stopping_patience"]
N_FOLDS = _cfg["n_folds"]
GOLD_OVERSAMPLING_FACTOR = _cfg["gold_oversampling_factor"]
FEATURE_CHANNELS = _cfg["feature_channels"]
VIT_INTERMEDIATE_LAYERS = _cfg["vit_intermediate_layers"]
LOSS_FN_NAME = _cfg.get("loss_fn", "combined_loss")

# LoRA configuration
LORA_RANK = _cfg["lora_rank"]
LORA_ALPHA = _cfg["lora_alpha"]
LORA_DROPOUT = _cfg["lora_dropout"]
LORA_TARGET_MODULES = _cfg["lora_target_modules"]
CLASS_WEIGHTS = torch.tensor(_cfg["class_weights"], dtype=torch.float32)

# Non-tunable constants
NUM_CLASSES = 3
CLASS_NAMES = ["Background", "Cancer", "Other Tissue"]
CLASS_MAPPING = {
    (0, 0, 0): 0,      # Black  - Background
    (245, 66, 66): 1,  # Red    - Cancer
    (66, 135, 245): 2, # Blue   - Other Tissue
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


# Utility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Data helpers
def convert_mask_to_classes(mask_image) -> np.ndarray:
    arr = np.array(mask_image)
    out = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.uint8)
    for color, cls in CLASS_MAPPING.items():
        out[np.all(arr == color, axis=-1)] = cls
    return out


def get_pairs_for_cases(clean_root, mask_root, case_list):
    pairs = []
    for case_id in case_list:
        case_dir = Path(clean_root) / case_id
        if not (case_dir.exists() and case_dir.is_dir()):
            continue
        for img_file in sorted(case_dir.glob("*.png")):
            mask_file = (
                Path(mask_root) / case_id / f"{img_file.stem}_mask{img_file.suffix}"
            )
            if mask_file.exists():
                pairs.append((str(img_file), str(mask_file)))
    return pairs


def make_train_val_pairs(train_cases, val_cases):
    s_train = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, train_cases)
    g_train = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, train_cases)
    s_val = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, val_cases)
    g_val = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, val_cases)

    train_pairs = s_train + g_train * GOLD_OVERSAMPLING_FACTOR
    val_pairs = s_val + g_val

    random.shuffle(train_pairs)
    random.shuffle(val_pairs)
    return train_pairs, val_pairs, len(g_train), len(g_val), GOLD_OVERSAMPLING_FACTOR


# Dataset
class AreaDataset(Dataset):
    def __init__(self, image_paths, mask_paths, augment: bool = False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        base = [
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
                    *base,
                ]
            )
        else:
            self.transform = A.Compose(base)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("RGB")
        image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        mask = mask.resize((INPUT_SIZE, INPUT_SIZE), Image.NEAREST)
        t = self.transform(image=np.array(image), mask=convert_mask_to_classes(mask))
        return t["image"], t["mask"].long()


# Model
class PyramidPoolingModule(nn.Module):
    """Multi-scale context pooling (PSPNet / UperNet component)."""

    def __init__(self, in_channels: int, out_channels: int, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(ps),
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for ps in pool_sizes
            ]
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                in_channels + len(pool_sizes) * out_channels,
                out_channels,
                1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        outs = [x] + [
            F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False)
            for s in self.stages
        ]
        return self.bottleneck(torch.cat(outs, dim=1))


class UperNetHead(nn.Module):
    """UperNet segmentation head for 4 ViT intermediate feature levels."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        feature_channels: int = 256,
        pool_sizes=(1, 2, 3, 6),
    ):
        super().__init__()
        self.laterals = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, feature_channels, 1, bias=False),
                    nn.BatchNorm2d(feature_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(4)
            ]
        )

        self.ppm = PyramidPoolingModule(feature_channels, feature_channels, pool_sizes)
        self.fpn_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        feature_channels, feature_channels, 3, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(feature_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(3)
            ]
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(4 * feature_channels, feature_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )
        self.classifier = nn.Conv2d(feature_channels, num_classes, 1)

    def forward(self, features, out_size):
        """
        Args:
            features : list of 4 (B, in_channels, H, W) tensors -- shallowest first
            out_size : (H_img, W_img) for final upsampling to original resolution
        """
        laterals = [lat(f) for lat, f in zip(self.laterals, features)]
        laterals[3] = self.ppm(laterals[3])

        for i in range(2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        for i in range(3):
            laterals[i] = self.fpn_convs[i](laterals[i])

        ref_size = laterals[0].shape[-2:]
        fused = torch.cat(
            [
                F.interpolate(
                    laterals[i], size=ref_size, mode="bilinear", align_corners=False
                )
                for i in range(4)
            ],
            dim=1,
        )

        out = self.fuse(fused)
        out = F.interpolate(out, size=out_size, mode="bilinear", align_corners=False)
        return self.classifier(out)


class UNI2hUperNet(nn.Module):
    """UNI2-h (ViT-H/14) encoder with UperNet decoder for dense prediction."""

    def __init__(self, num_classes: int, feature_channels: int = FEATURE_CHANNELS):
        super().__init__()
        timm_kwargs = dict(
            img_size=INPUT_SIZE,
            patch_size=14,
            depth=24,
            num_heads=24,
            init_values=1e-5,
            embed_dim=1536,
            mlp_ratio=2.66667 * 2,
            num_classes=0,
            no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
            reg_tokens=8,
            dynamic_img_size=True,
        )
        self.encoder = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            **timm_kwargs,
        )
        self.decoder = UperNetHead(
            in_channels=1536,
            num_classes=num_classes,
            feature_channels=feature_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_size = x.shape[-2:]
        features = self.encoder.get_intermediate_layers(
            x,
            n=VIT_INTERMEDIATE_LAYERS,
            reshape=True,
        )
        return self.decoder(list(features), out_size)


def build_model() -> nn.Module:
    """Build UNI2-h + UperNet with LoRA applied to the encoder attention layers."""
    model = UNI2hUperNet(num_classes=NUM_CLASSES)

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )
    model.encoder = get_peft_model(model.encoder, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"  LoRA trainable: {trainable / 1e6:.2f}M / {total / 1e6:.0f}M  "
        f"({100.0 * trainable / total:.2f}%)"
    )
    return model.to(DEVICE)


# Loss
class CombinedLoss(nn.Module):
    """Focal + Dice loss with per-class weights (alpha=0.5 each)."""

    def __init__(self, weights: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.weights = weights.to(DEVICE)
        self.gamma = gamma

    def focal_loss(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weights, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

    def dice_loss(self, logits, targets):
        smooth = 1e-5
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, NUM_CLASSES).permute(0, 3, 1, 2).float()
        total = 0.0
        for c in range(NUM_CLASSES):
            inter = (probs[:, c] * one_hot[:, c]).sum()
            union = probs[:, c].sum() + one_hot[:, c].sum()
            total += self.weights[c] * (1.0 - (2.0 * inter + smooth) / (union + smooth))
        return total / NUM_CLASSES

    def forward(self, logits, targets):
        return 0.5 * self.focal_loss(logits, targets) + 0.5 * self.dice_loss(
            logits, targets
        )


_base_loss = CombinedLoss(CLASS_WEIGHTS)


def weighted_focal_loss(logits, targets):
    return _base_loss.focal_loss(logits, targets)


def weighted_dice_loss(logits, targets):
    return _base_loss.dice_loss(logits, targets)


def combined_loss(logits, targets):
    return _base_loss(logits, targets)


_LOSS_MAP = {
    "combined_loss": combined_loss,
    "weighted_focal_loss": weighted_focal_loss,
    "weighted_dice_loss": weighted_dice_loss,
}
if LOSS_FN_NAME not in _LOSS_MAP:
    raise ValueError(
        f"Unknown loss_fn '{LOSS_FN_NAME}'. Choose from: {list(_LOSS_MAP)}"
    )
_criterion = _LOSS_MAP[LOSS_FN_NAME]

# Metrics
_FOREGROUND_NAMES = ["cancer", "other"]


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """Per-class and mean F1 / IoU for foreground classes (background excluded)."""
    p = preds.view(-1).cpu()
    t = targets.view(-1).cpu()
    metrics = {}
    for i, name in enumerate(_FOREGROUND_NAMES, start=1):
        pred_i = p == i
        true_i = t == i
        inter = (pred_i & true_i).sum().float()
        union = (pred_i | true_i).sum().float()
        denom = pred_i.sum().float() + true_i.sum().float()
        metrics[f"f1_{name}"] = (
            (2 * inter / denom).item() if denom > 0 else float("nan")
        )
        metrics[f"iou_{name}"] = (inter / union).item() if union > 0 else float("nan")
    f1s = [metrics[f"f1_{n}"] for n in _FOREGROUND_NAMES]
    ious = [metrics[f"iou_{n}"] for n in _FOREGROUND_NAMES]
    metrics["f1_mean"] = float(np.nanmean(f1s))
    metrics["iou_mean"] = float(np.nanmean(ious))
    return metrics


# LR schedule (cosine with linear warm-up)
def _cosine_lr_lambda(epoch: int) -> float:
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(WARMUP_EPOCHS)
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
    return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))


# Training
def train_one_epoch(model, loader, optimizer, scaler) -> float:
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    n_steps = len(loader)

    for step, (imgs, masks) in enumerate(loader):
        if step == 0:
            print(f"    step 0/{n_steps} -- first batch loaded", flush=True)
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

        with torch.autocast(device_type="cuda", enabled=USE_GPU):
            logits = model(imgs)
            loss = _criterion(logits, masks) / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1) == n_steps:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACCUM_STEPS

        if (step + 1) % 50 == 0 or (step + 1) == n_steps:
            print(
                f"    step {step + 1}/{n_steps}  loss={total_loss / (step + 1):.4f}",
                flush=True,
            )

    return total_loss / n_steps


@torch.no_grad()
def validate(model, loader) -> tuple:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=USE_GPU):
            logits = model(imgs)
            loss = _criterion(logits, masks)
        total_loss += loss.item()
        all_preds.append(logits.argmax(dim=1).cpu())
        all_targets.append(masks.cpu())

    preds = torch.cat(all_preds)
    targets = torch.cat(all_targets)
    return total_loss / len(loader), compute_metrics(preds, targets)


# Visualization
def decode_mask_to_colors(mask: np.ndarray) -> np.ndarray:
    inv = {v: k for k, v in CLASS_MAPPING.items()}
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in inv.items():
        out[mask == cls] = color
    return out


def plot_fold_history(history: dict, fold: int):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history["val_f1_cancer"], label="F1 Cancer")
    axes[1].plot(history["val_f1_other"], label="F1 Other")
    axes[1].plot(history["val_f1_mean"], label="F1 Mean", linewidth=2)
    axes[1].set_title("Validation F1")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(history["val_iou_cancer"], label="IoU Cancer")
    axes[2].plot(history["val_iou_other"], label="IoU Other")
    axes[2].plot(history["val_iou_mean"], label="IoU Mean", linewidth=2)
    axes[2].set_title("Validation IoU")
    axes[2].legend()
    axes[2].grid(True)

    fig.suptitle(f"Fold {fold} - UNI2-h + UperNet + LoRA (Area)", fontsize=14)
    plt.tight_layout()
    plt.savefig(Path(VISUALIZATION_DIR) / f"history_fold_{fold}.png", dpi=100)
    plt.close(fig)
    print(f"  Saved history -> history_fold_{fold}.png")


def visualize_predictions(model, loader, fold: int, num_samples: int = 3):
    model.eval()
    imgs_all, true_all, pred_all = [], [], []
    _mean = np.array([0.485, 0.456, 0.406])
    _std = np.array([0.229, 0.224, 0.225])

    with torch.no_grad():
        for imgs, masks in loader:
            with torch.autocast(device_type="cuda", enabled=USE_GPU):
                preds = model(imgs.to(DEVICE)).argmax(dim=1).cpu().numpy()
            imgs_np = imgs.permute(0, 2, 3, 1).numpy()
            for i in range(len(imgs_np)):
                if len(imgs_all) >= num_samples:
                    break
                imgs_all.append(imgs_np[i])
                true_all.append(masks[i].numpy())
                pred_all.append(preds[i])
            if len(imgs_all) >= num_samples:
                break

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = [axes]
    for i in range(num_samples):
        img_vis = np.clip(imgs_all[i] * _std + _mean, 0, 1)
        axes[i][0].imshow(img_vis)
        axes[i][0].set_title("Image")
        axes[i][0].axis("off")
        axes[i][1].imshow(decode_mask_to_colors(true_all[i]))
        axes[i][1].set_title("GT")
        axes[i][1].axis("off")
        axes[i][2].imshow(decode_mask_to_colors(pred_all[i]))
        axes[i][2].set_title("Pred")
        axes[i][2].axis("off")
    plt.tight_layout()
    plt.savefig(Path(VISUALIZATION_DIR) / f"predictions_fold_{fold}.png", dpi=100)
    plt.close(fig)
    print(f"  Saved predictions -> predictions_fold_{fold}.png")


def plot_confusion_matrix(model, loader, fold: int):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, masks in loader:
            with torch.autocast(device_type="cuda", enabled=USE_GPU):
                preds = model(imgs.to(DEVICE)).argmax(dim=1).cpu().numpy()
            y_pred.append(preds.flatten())
            y_true.append(masks.numpy().flatten())
    cm = confusion_matrix(
        np.concatenate(y_true), np.concatenate(y_pred), normalize="true"
    )
    fig = plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title(f"Fold {fold} - Confusion Matrix")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(Path(VISUALIZATION_DIR) / f"cm_fold_{fold}.png", dpi=100)
    plt.close(fig)
    print(f"  Saved confusion matrix -> cm_fold_{fold}.png")


def plot_cv_summary(all_fold_metrics: list):
    keys = ["f1_cancer", "f1_other", "f1_mean"]
    labels = ["F1 Cancer", "F1 Other", "F1 Mean"]
    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    means = [np.mean([m[k] for m in all_fold_metrics]) for k in keys]
    stds = [np.std([m[k] for m in all_fold_metrics]) for k in keys]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(keys)), means, yerr=stds, capsize=6, color=colors)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--")
    ax.set_title("CV Summary - UNI2-h + UperNet + LoRA Area (mean +/- std)")
    plt.tight_layout()
    plt.savefig(Path(VISUALIZATION_DIR) / "cv_summary.png", dpi=100)
    plt.close(fig)
    print("  Saved CV summary -> cv_summary.png")


# Main
def main():
    set_seed(42)
    eff_batch = BATCH_SIZE * GRAD_ACCUM_STEPS
    print(f"\n{'=' * 62}")
    print(f"  UNI2-h + UperNet + LoRA -- Area Segmentation  {N_FOLDS}-Fold CV")
    print(f"  {DEVICE}  |  input={INPUT_SIZE}  |  effective_batch={eff_batch}")
    print(f"  LoRA rank={LORA_RANK}  alpha={LORA_ALPHA}  targets={LORA_TARGET_MODULES}")
    print(f"{'=' * 62}\n")

    cases_arr = np.array(ALL_CASES)
    gold_flags = np.array(
        [1 if Path(GOLD_CLEAN_PATH, c).exists() else 0 for c in ALL_CASES]
    )
    n_gold = int(gold_flags.sum())
    print(f"  Gold-annotated cases: {n_gold}/{len(ALL_CASES)}")

    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    all_fold_best = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(cases_arr, gold_flags), start=1
    ):
        train_cases = cases_arr[train_idx].tolist()
        val_cases = cases_arr[val_idx].tolist()

        print(f"\n{'-' * 55}")
        print(
            f"  FOLD {fold}/{N_FOLDS}  |  train: {len(train_cases)}  val: {len(val_cases)}"
        )
        print(f"{'-' * 55}")

        train_pairs, val_pairs, n_g_tr, n_g_val, os_factor = make_train_val_pairs(
            train_cases, val_cases
        )
        print(f"  Pairs -> train: {len(train_pairs)}  val: {len(val_pairs)}")
        print(f"  Gold  -> train: {n_g_tr}x{os_factor}  val: {n_g_val}")

        if not train_pairs:
            print("  [SKIP] No training data for this fold.")
            continue

        if not USE_GPU and len(train_pairs) > 50:
            train_pairs = train_pairs[:50]
            val_pairs = val_pairs[:10]
            print("  CPU subset: train=50, val=10")

        t_imgs, t_msks = zip(*train_pairs)
        v_imgs, v_msks = zip(*val_pairs) if val_pairs else ([], [])

        train_ds = AreaDataset(list(t_imgs), list(t_msks), augment=True)
        val_ds = AreaDataset(list(v_imgs), list(v_msks), augment=False)

        num_workers = 2 if USE_GPU else 0
        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=USE_GPU,
            persistent_workers=(num_workers > 0),
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=USE_GPU,
            persistent_workers=(num_workers > 0),
        )

        print("  Loading UNI2-h encoder weights and applying LoRA...")
        model = build_model()
        total_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"  Model ready  (total {total_params:.0f}M params)")

        lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
        decoder_params = list(model.decoder.parameters())
        optimizer = AdamW(
            [
                {"params": lora_params, "lr": LR_LORA},
                {"params": decoder_params, "lr": LR_DECODER},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine_lr_lambda)
        scaler = torch.amp.GradScaler(enabled=USE_GPU)

        best_f1_cancer = -1.0
        best_metrics = {}
        patience_cnt = 0
        best_weights = None
        model_path = Path(MODEL_DIR) / f"best_model_fold_{fold}.pt"

        history = {
            k: []
            for k in [
                "train_loss",
                "val_loss",
                "val_f1_cancer",
                "val_iou_cancer",
                "val_f1_other",
                "val_iou_other",
                "val_f1_mean",
                "val_iou_mean",
            ]
        }

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler)
            val_loss, val_metrics = validate(model, val_loader)
            scheduler.step()

            f1_cancer = val_metrics["f1_cancer"]
            for k, v in [
                ("train_loss", train_loss),
                ("val_loss", val_loss),
                ("val_f1_cancer", val_metrics["f1_cancer"]),
                ("val_iou_cancer", val_metrics["iou_cancer"]),
                ("val_f1_other", val_metrics["f1_other"]),
                ("val_iou_other", val_metrics["iou_other"]),
                ("val_f1_mean", val_metrics["f1_mean"]),
                ("val_iou_mean", val_metrics["iou_mean"]),
            ]:
                history[k].append(v)

            lr_lora = optimizer.param_groups[0]["lr"]
            print(
                f"  Ep {epoch:03d}/{EPOCHS} | "
                f"loss={train_loss:.4f}/{val_loss:.4f} | "
                f"F1(cancer)={f1_cancer:.4f}  F1(mean)={val_metrics['f1_mean']:.4f} | "
                f"lr_lora={lr_lora:.2e}"
            )

            if f1_cancer > best_f1_cancer:
                best_f1_cancer = f1_cancer
                best_metrics = val_metrics.copy()
                best_weights = deepcopy(model.state_dict())
                torch.save(
                    {
                        "model_state_dict": best_weights,
                        "epoch": epoch,
                        "metrics": val_metrics,
                        "lora_config": {
                            "r": LORA_RANK,
                            "lora_alpha": LORA_ALPHA,
                            "target_modules": LORA_TARGET_MODULES,
                            "lora_dropout": LORA_DROPOUT,
                        },
                    },
                    model_path,
                )
                patience_cnt = 0
                print(
                    f"    [ok] New best F1(cancer)={best_f1_cancer:.4f} -> {model_path.name}"
                )
            else:
                patience_cnt += 1
                if patience_cnt >= EARLY_STOPPING_PATIENCE:
                    print(
                        f"  Early stopping at epoch {epoch}  (patience={EARLY_STOPPING_PATIENCE})."
                    )
                    break

        model.load_state_dict(best_weights)
        fold_metrics = {"fold": fold, **best_metrics}
        all_fold_best.append(fold_metrics)
        plot_fold_history(history, fold)

        if len(val_ds) > 0:
            visualize_predictions(
                model, val_loader, fold, num_samples=min(3, len(val_ds))
            )
            plot_confusion_matrix(model, val_loader, fold)

    # Cross-validation summary
    if all_fold_best:
        print(f"\n{'=' * 62}")
        print("  CROSS-VALIDATION RESULTS")
        print(f"{'=' * 62}")
        for r in all_fold_best:
            print(
                f"  Fold {r['fold']}: F1_cancer={r['f1_cancer']:.4f}  "
                f"F1_mean={r['f1_mean']:.4f}  IoU_mean={r['iou_mean']:.4f}"
            )
        print("\n  Mean +/- Std:")
        for k in [
            "f1_cancer",
            "f1_other",
            "f1_mean",
            "iou_cancer",
            "iou_other",
            "iou_mean",
        ]:
            vals = [r[k] for r in all_fold_best]
            print(f"    {k:18s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")
        plot_cv_summary(all_fold_best)


if __name__ == "__main__":
    main()

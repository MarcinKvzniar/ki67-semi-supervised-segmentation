"""Evaluates four model systems under identical conditions and reports every metric"""

from __future__ import annotations

import argparse
import gc
import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("SM_FRAMEWORK", "tf.keras")

# Reproducibility
import random

np.random.seed(42)
random.seed(42)

# Project root
_BASE = Path(os.path.expanduser("~/projects/ki-67"))

# CONFIGURATION

CLEAN_PATH = _BASE / "datasets/dataset_area/final_test_data/clean"
MASK_PATH = _BASE / "datasets/dataset_area/final_test_data/mask"

IMG_HEIGHT, IMG_WIDTH = 512, 512
UNI2H_INPUT_SIZE = 504
NUM_CLASSES = 3
BATCH_SIZE = 2

CLASS_NAMES = ["Background", "Cancer", "Other Tissue"]

CLASS_MAPPING = {
    (0, 0, 0): 0,      # Background
    (245, 66, 66): 1,  # Cancer (primary)
    (255, 0, 0): 1,    # Cancer (variant)
    (66, 135, 245): 2, # Other Tissue (primary)
    (0, 110, 255): 2,  # Other Tissue (variant)
}
PRIMARY_COLORS = {0: (0, 0, 0), 1: (245, 66, 66), 2: (66, 135, 245)}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

TEACHER_PROBS_MAP: dict[int, int] = {0: 0, 5: 0, 2: 1, 1: 2, 3: 2, 4: 2}

# UNI2-h architecture hyper-parameters
VIT_INTERMEDIATE_LAYERS = [5, 11, 17, 23]
FEATURE_CHANNELS = 256

# LoRA config
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["qkv", "proj"]

MODEL_CONFIGS: dict[str, dict] = {
    "uni2h_lora": {
        "label": "UNI2-h + LoRA + UperNet CV v1",
        "backend": "uni2h_lora",
        "model_dir": _BASE
        / "area_segmentation/models/cross-validation/uni2h_uppernet_lora_cv_v1",
        "output_dir": _BASE
        / "area_segmentation/models/cross-validation/uni2h_uppernet_lora_cv_v1/eval_outputs",
    },
    "ensemble": {
        "label": "Cross-framework Ensemble (PyTorch Generalist + TF Specialist)",
        "backend": "ensemble",
        "generalist_dir": _BASE
        / "area_segmentation/models/cross-validation/unet_torch_cv_generalist_v1",
        "specialist_dir": _BASE
        / "area_segmentation/models/cross-validation/unet_tf_cv_specialist_v1",
        "output_dir": _BASE / "area_segmentation/models/final_ensemble_eval",
    },
    "segformer": {
        "label": "SegFormer CV v1 (mit-b3)",
        "backend": "segformer",
        "model_dir": _BASE
        / "area_segmentation/models/cross-validation/segformer_cv_v1",
        "output_dir": _BASE
        / "area_segmentation/models/cross-validation/segformer_cv_v1/eval_outputs",
    },
    "teacher": {
        "label": "Teacher Model (EfficientNet-b0 UNet, single model)",
        "backend": "teacher",
        "model_path": _BASE
        / "area_segmentation/models/teacher_model/teacher_model.pth",
        "output_dir": _BASE / "area_segmentation/models/teacher_model/eval_outputs",
    },
}


# DATA HELPERS
def get_data_paths(clean_dir: Path, mask_dir: Path, max_images=None):
    image_paths, mask_paths = [], []
    for case_dir in sorted(clean_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name
        mask_case = mask_dir / case_id
        if not mask_case.exists():
            continue
        for img_file in sorted(case_dir.glob("*.png")):
            mask_file = mask_case / img_file.name
            if mask_file.exists():
                image_paths.append(img_file)
                mask_paths.append(mask_file)
    if max_images:
        image_paths = image_paths[:max_images]
        mask_paths = mask_paths[:max_images]
    print(f"  Found {len(image_paths)} image-mask pairs.")
    return image_paths, mask_paths


def convert_mask_to_classes(mask_rgb: np.ndarray) -> np.ndarray:
    out = np.zeros((mask_rgb.shape[0], mask_rgb.shape[1]), dtype=np.uint8)
    for color, idx in CLASS_MAPPING.items():
        out[np.all(mask_rgb == color, axis=-1)] = idx
    return out


def decode_mask_to_colors(mask_cls: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask_cls.shape, 3), dtype=np.uint8)
    for cls, color in PRIMARY_COLORS.items():
        out[mask_cls == cls] = color
    return out


def load_image_mask(img_path: Path, mask_path: Path):
    img = np.array(
        Image.open(img_path)
        .convert("RGB")
        .resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR),
        dtype=np.uint8,
    )
    mask = np.array(
        Image.open(mask_path)
        .convert("RGB")
        .resize((IMG_WIDTH, IMG_HEIGHT), Image.NEAREST),
        dtype=np.uint8,
    )
    return img, convert_mask_to_classes(mask)


# METRICS
class ECETracker:
    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.bin_counts = np.zeros(n_bins, dtype=np.int64)
        self.bin_correct = np.zeros(n_bins, dtype=np.float64)
        self.bin_conf = np.zeros(n_bins, dtype=np.float64)

    def update(self, y_true: np.ndarray, y_probs: np.ndarray):
        labels = y_true.flatten().astype(np.int64)
        probs = y_probs.reshape(-1, y_probs.shape[-1]).astype(np.float64)
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        correct = (preds == labels).astype(np.float64)
        bidx = np.clip((confs * self.n_bins).astype(np.int64), 0, self.n_bins - 1)
        np.add.at(self.bin_counts, bidx, 1)
        np.add.at(self.bin_correct, bidx, correct)
        np.add.at(self.bin_conf, bidx, confs)

    def compute(self) -> float:
        total = self.bin_counts.sum()
        if total == 0:
            return 0.0
        ece = 0.0
        for b in range(self.n_bins):
            if self.bin_counts[b] == 0:
                continue
            acc = self.bin_correct[b] / self.bin_counts[b]
            conf = self.bin_conf[b] / self.bin_counts[b]
            ece += abs(acc - conf) * (self.bin_counts[b] / total)
        return float(ece)


def _add_to_confusion(cm: np.ndarray, true_mask: np.ndarray, pred_mask: np.ndarray):
    t = true_mask.ravel().astype(np.int64)
    p = pred_mask.ravel().astype(np.int64)
    idx = t * NUM_CLASSES + p
    counts = np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(
        NUM_CLASSES, NUM_CLASSES
    )
    cm += counts


def metrics_from_cm(cm: np.ndarray) -> dict:
    """Derive accuracy / per-class / weighted metrics from a confusion matrix."""
    total = cm.sum()
    correct = np.diag(cm).sum()
    accuracy = float(correct / total) if total else 0.0

    per_class: list[dict] = []
    weights = np.zeros(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        weights[c] = cm[c, :].sum()
        prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) else 0.0
        per_class.append({"precision": prec, "recall": rec, "f1": f1, "iou": iou})

    weights_norm = weights / weights.sum() if weights.sum() else weights

    def _weighted(key):
        return float(
            sum(weights_norm[c] * per_class[c][key] for c in range(NUM_CLASSES))
        )

    return {
        "accuracy": accuracy,
        "weighted_precision": _weighted("precision"),
        "weighted_recall": _weighted("recall"),
        "weighted_f1": _weighted("f1"),
        "weighted_iou": _weighted("iou"),
        "per_class": per_class,
    }


# UNI2-h + UperNet ARCHITECTURE
def _build_uni2h_uppernet(pretrained_encoder: bool = False):
    """Build UNI2-h + UperNet model."""
    import torch.nn as nn
    import torch.nn.functional as F
    import timm

    class PyramidPoolingModule(nn.Module):
        def __init__(self, in_ch, out_ch, pool_sizes=(1, 2, 3, 6)):
            super().__init__()
            self.stages = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.AdaptiveAvgPool2d(ps),
                        nn.Conv2d(in_ch, out_ch, 1, bias=False),
                        nn.BatchNorm2d(out_ch),
                        nn.ReLU(inplace=True),
                    )
                    for ps in pool_sizes
                ]
            )
            self.bottleneck = nn.Sequential(
                nn.Conv2d(in_ch + len(pool_sizes) * out_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            h, w = x.shape[-2:]
            outs = [x] + [
                F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False)
                for s in self.stages
            ]
            return self.bottleneck(torch.cat(outs, dim=1))

    class UperNetHead(nn.Module):
        def __init__(self, in_ch, num_classes, feat_ch=256, pool_sizes=(1, 2, 3, 6)):
            super().__init__()
            self.laterals = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(in_ch, feat_ch, 1, bias=False),
                        nn.BatchNorm2d(feat_ch),
                        nn.ReLU(inplace=True),
                    )
                    for _ in range(4)
                ]
            )
            self.ppm = PyramidPoolingModule(feat_ch, feat_ch, pool_sizes)
            self.fpn_convs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(feat_ch, feat_ch, 3, padding=1, bias=False),
                        nn.BatchNorm2d(feat_ch),
                        nn.ReLU(inplace=True),
                    )
                    for _ in range(3)
                ]
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(4 * feat_ch, feat_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(feat_ch),
                nn.ReLU(inplace=True),
                nn.Dropout2d(0.1),
            )
            self.classifier = nn.Conv2d(feat_ch, num_classes, 1)

        def forward(self, features, out_size):
            lats = [lat(f) for lat, f in zip(self.laterals, features)]
            lats[3] = self.ppm(lats[3])
            for i in range(2, -1, -1):
                lats[i] = lats[i] + F.interpolate(
                    lats[i + 1],
                    size=lats[i].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            for i in range(3):
                lats[i] = self.fpn_convs[i](lats[i])
            ref = lats[0].shape[-2:]
            fused = torch.cat(
                [
                    F.interpolate(
                        lats[i], size=ref, mode="bilinear", align_corners=False
                    )
                    for i in range(4)
                ],
                dim=1,
            )
            out = self.fuse(fused)
            out = F.interpolate(
                out, size=out_size, mode="bilinear", align_corners=False
            )
            return self.classifier(out)

    class UNI2hUperNet(nn.Module):
        def __init__(self, num_classes, feat_ch=FEATURE_CHANNELS):
            super().__init__()
            timm_kwargs = dict(
                img_size=UNI2H_INPUT_SIZE,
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
                pretrained=pretrained_encoder,
                **timm_kwargs,
            )
            self.decoder = UperNetHead(
                in_ch=1536,
                num_classes=num_classes,
                feat_ch=feat_ch,
            )

        def forward(self, x):
            out_size = x.shape[-2:]
            features = self.encoder.get_intermediate_layers(
                x,
                n=VIT_INTERMEDIATE_LAYERS,
                reshape=True,
            )
            return self.decoder(list(features), out_size)

    return UNI2hUperNet


import torch
import torch.nn.functional as F


# MODEL LOADING
def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_uni2h_lora_folds(model_dir: Path, single_fold=None) -> list:
    """Build UNI2-h + LoRA + UperNet and load one or all fold checkpoints."""
    from peft import LoraConfig, get_peft_model

    device = _get_device()

    ckpts = (
        [model_dir / f"best_model_fold_{single_fold}.pt"]
        if single_fold is not None
        else sorted(model_dir.glob("best_model_fold_*.pt"))
    )
    if not ckpts:
        raise FileNotFoundError(f"No fold checkpoints in {model_dir}")

    UNI2hUperNet = _build_uni2h_uppernet(pretrained_encoder=False)
    lora_cfg = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )

    models = []
    for ckpt in ckpts:
        m = UNI2hUperNet(num_classes=NUM_CLASSES)
        m.encoder = get_peft_model(m.encoder, lora_cfg)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        m.load_state_dict(state)
        m.eval()
        m.to(device)
        models.append(m)
        print(f"  Loaded uni2h_lora  {ckpt.name}")
    return models


def load_torch_unet_folds(
    model_dir: Path, backbone: str = "se_resnet50", single_fold=None
) -> list:
    """Load PyTorch SMP UNet fold checkpoints."""
    import segmentation_models_pytorch as smp

    device = _get_device()

    ckpts = (
        [model_dir / f"best_model_fold_{single_fold}.pt"]
        if single_fold is not None
        else sorted(model_dir.glob("best_model_fold_*.pt"))
    )
    if not ckpts:
        raise FileNotFoundError(f"No fold checkpoints in {model_dir}")

    models = []
    for ckpt in ckpts:
        m = smp.Unet(
            encoder_name=backbone,
            encoder_weights=None,
            in_channels=3,
            classes=NUM_CLASSES,
        )
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        m.load_state_dict(state)
        m.eval()
        m.to(device)
        models.append(m)
        print(f"  Loaded torch_unet  {ckpt.name}")
    return models


def load_tf_unet_folds(model_dir: Path, single_fold=None) -> list:
    """Load TensorFlow/Keras segmentation_models UNet fold checkpoints."""
    os.environ.setdefault("SM_FRAMEWORK", "tf.keras")
    import segmentation_models as sm

    ckpts = (
        [model_dir / f"best_model_fold_{single_fold}.weights.h5"]
        if single_fold is not None
        else sorted(model_dir.glob("best_model_fold_*.weights.h5"))
    )
    if not ckpts:
        raise FileNotFoundError(f"No TF fold checkpoints in {model_dir}")

    models = []
    for ckpt in ckpts:
        m = sm.Unet(
            backbone_name="seresnet50",
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            classes=NUM_CLASSES,
            activation="softmax",
            encoder_weights="imagenet",
        )
        m.load_weights(str(ckpt))
        models.append(m)
        print(f"  Loaded tf_unet     {ckpt.name}")
    return models


def load_segformer_folds(model_dir: Path, single_fold=None) -> list:
    """Load SegFormer (mit-b3) fold checkpoints."""
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    device = _get_device()

    ckpts = (
        [model_dir / f"best_model_fold_{single_fold}.pt"]
        if single_fold is not None
        else sorted(model_dir.glob("best_model_fold_*.pt"))
    )
    if not ckpts:
        raise FileNotFoundError(f"No fold checkpoints in {model_dir}")

    models = []
    for ckpt in ckpts:
        cfg = SegformerConfig.from_pretrained("nvidia/mit-b3")
        cfg.num_labels = NUM_CLASSES
        m = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b3",
            config=cfg,
            ignore_mismatched_sizes=True,
        )
        state = torch.load(ckpt, map_location=device, weights_only=False)
        m.load_state_dict(state["model_state_dict"])
        m.eval()
        m.to(device)
        models.append(m)
        print(f"  Loaded segformer   {ckpt.name}")
    return models


def load_teacher_model(model_path: Path):
    """Load the teacher model (EfficientNet-b0, 6-class UNet)."""
    import segmentation_models_pytorch as smp

    device = _get_device()

    m = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=6,
        activation=None,
    )
    state = torch.load(model_path, map_location=device, weights_only=False)
    m.load_state_dict(state)
    m.eval()
    m.to(device)
    print(f"  Loaded teacher     {model_path.name}")
    return m


# INFERENCE
def _scale_preprocess_torch(imgs_uint8: np.ndarray, device) -> torch.Tensor:
    """(B,H,W,3) uint8 -> (B,3,H,W) float32 scaled to [0,1]."""
    x = torch.from_numpy(imgs_uint8.astype(np.float32) / 255.0)
    return x.permute(0, 3, 1, 2).to(device)


def _imagenet_preprocess_torch(imgs_uint8: np.ndarray, device) -> torch.Tensor:
    """(B,H,W,3) uint8 -> (B,3,H,W) float32 ImageNet-normalised."""
    x = imgs_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().to(device)


def _scale_preprocess_tf(imgs_uint8: np.ndarray) -> np.ndarray:
    """(B,H,W,3) uint8 -> (B,H,W,3) float32 scaled to [0,1]."""
    return imgs_uint8.astype(np.float32) / 255.0


def _predict_torch_unet(models: list, imgs_uint8: np.ndarray, device) -> np.ndarray:
    """PyTorch UNet (se_resnet50), /255 preprocessing -> (B,H,W,C) probs."""
    batch = _scale_preprocess_torch(imgs_uint8, device)
    with torch.no_grad():
        probs_sum = None
        for m in models:
            logits = m(batch)
            probs = torch.softmax(logits, dim=1)
            probs_sum = probs if probs_sum is None else probs_sum + probs
        probs_avg = (probs_sum / len(models)).permute(0, 2, 3, 1).cpu().numpy()
    return probs_avg.astype(np.float32)


def _predict_tf_unet(models: list, imgs_uint8: np.ndarray) -> np.ndarray:
    """TF UNet (seresnet50), /255 preprocessing -> (B,H,W,C) probs."""
    batch_tf = _scale_preprocess_tf(imgs_uint8)
    probs_sum = None
    for m in models:
        p = m.predict(batch_tf, verbose=0)
        probs_sum = p if probs_sum is None else probs_sum + p
    return (probs_sum / len(models)).astype(np.float32)


def _predict_segformer(models: list, imgs_uint8: np.ndarray, device) -> np.ndarray:
    """SegFormer, ImageNet preprocessing; logits upsampled -> (B,H,W,C) probs."""
    batch = _imagenet_preprocess_torch(imgs_uint8, device)
    with torch.no_grad():
        probs_sum = None
        for m in models:
            logits = m(pixel_values=batch).logits
            logits = F.interpolate(
                logits,
                size=(IMG_HEIGHT, IMG_WIDTH),
                mode="bilinear",
                align_corners=False,
            )
            probs = torch.softmax(logits, dim=1)
            probs_sum = probs if probs_sum is None else probs_sum + probs
        probs_avg = (probs_sum / len(models)).permute(0, 2, 3, 1).cpu().numpy()
    return probs_avg.astype(np.float32)


def _predict_uni2h_lora(models: list, imgs_uint8: np.ndarray, device) -> np.ndarray:
    """UNI2-h + LoRA + UperNet."""
    import cv2

    resized = np.stack(
        [
            cv2.resize(
                img,
                (UNI2H_INPUT_SIZE, UNI2H_INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            for img in imgs_uint8
        ]
    )
    batch = _imagenet_preprocess_torch(resized, device)

    with torch.no_grad():
        probs_sum = None
        for m in models:
            logits = m(batch)
            logits = F.interpolate(
                logits,
                size=(IMG_HEIGHT, IMG_WIDTH),
                mode="bilinear",
                align_corners=False,
            )
            probs = torch.softmax(logits, dim=1)
            probs_sum = probs if probs_sum is None else probs_sum + probs
        probs_avg = (probs_sum / len(models)).permute(0, 2, 3, 1).cpu().numpy()
    return probs_avg.astype(np.float32)


def _predict_teacher(model, imgs_uint8: np.ndarray, device) -> np.ndarray:
    """Teacher model (6-class EfficientNet-b0 UNet) -> 3-class probs via aggregation."""
    batch = _imagenet_preprocess_torch(imgs_uint8, device)
    with torch.no_grad():
        logits_6 = model(batch)
        probs_6 = torch.softmax(logits_6, dim=1)
        B, _, H, W = probs_6.shape
        probs_3 = torch.zeros(B, NUM_CLASSES, H, W, device=device, dtype=probs_6.dtype)
        probs_3[:, 0] = probs_6[:, 0] + probs_6[:, 5]
        probs_3[:, 1] = probs_6[:, 2]
        probs_3[:, 2] = probs_6[:, 1] + probs_6[:, 3] + probs_6[:, 4]
        probs_avg = probs_3.permute(0, 2, 3, 1).cpu().numpy()
    return probs_avg.astype(np.float32)


def _predict_ensemble(
    torch_models: list, tf_models: list, imgs_uint8: np.ndarray, device
) -> np.ndarray:
    """Cross-framework hard-overlay ensemble."""
    probs_g = _predict_torch_unet(torch_models, imgs_uint8, device)
    probs_s = _predict_tf_unet(tf_models, imgs_uint8)

    mask_gen = np.argmax(probs_g, axis=-1)
    mask_spec = np.argmax(probs_s, axis=-1)

    final_mask = mask_gen.copy()
    final_probs = probs_g.copy()

    cancer_idx = mask_spec == 1
    final_mask[cancer_idx] = 1
    final_probs[cancer_idx] = probs_s[cancer_idx]

    return final_probs.astype(np.float32)


# PER-FOLD EVALUATION
MAX_VIS_SAMPLES = 10


def evaluate_fold(
    backend: str,
    models,
    image_paths: list,
    mask_paths: list,
    device,
) -> tuple[np.ndarray, ECETracker, list]:
    """Evaluate one fold (or full ensemble) over all test images."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ece = ECETracker()
    samples: list[dict] = []

    paths = list(zip(image_paths, mask_paths))

    for i in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[i : i + BATCH_SIZE]

        imgs_uint8 = np.stack(
            [
                np.array(
                    Image.open(p)
                    .convert("RGB")
                    .resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR),
                    dtype=np.uint8,
                )
                for p, _ in batch_paths
            ]
        )
        masks = np.stack(
            [
                convert_mask_to_classes(
                    np.array(
                        Image.open(mp)
                        .convert("RGB")
                        .resize((IMG_WIDTH, IMG_HEIGHT), Image.NEAREST),
                        dtype=np.uint8,
                    )
                )
                for _, mp in batch_paths
            ]
        )

        if backend == "uni2h_lora":
            probs = _predict_uni2h_lora(models, imgs_uint8, device)
        elif backend == "segformer":
            probs = _predict_segformer(models, imgs_uint8, device)
        elif backend == "torch_unet":
            probs = _predict_torch_unet(models, imgs_uint8, device)
        elif backend == "teacher":
            probs = _predict_teacher(models, imgs_uint8, device)
        elif backend == "ensemble":
            torch_models, tf_models = models
            probs = _predict_ensemble(torch_models, tf_models, imgs_uint8, device)
        else:
            raise ValueError(f"Unknown backend: {backend!r}")

        pred_masks = np.argmax(probs, axis=-1)

        for j in range(len(batch_paths)):
            _add_to_confusion(cm, masks[j], pred_masks[j])
            ece.update(masks[j], probs[j])
            if len(samples) < MAX_VIS_SAMPLES:
                samples.append(
                    {
                        "img": imgs_uint8[j],
                        "true": masks[j],
                        "pred": pred_masks[j],
                    }
                )

        done = min(i + BATCH_SIZE, len(paths))
        if done % 50 == 0 or done == len(paths):
            print(f"    {done}/{len(paths)} images processed...")

    return cm, ece, samples


# FOLD STATISTICS
def compute_fold_statistics(fold_cms: list[np.ndarray], fold_eces: list[float]) -> dict:
    """Compute per-fold metrics and mean +/- std (ddof=1) over folds."""
    fold_metrics = [metrics_from_cm(c) for c in fold_cms]

    scalar_keys = [
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "weighted_iou",
    ]

    def _agg(vals):
        arr = np.array(vals, dtype=np.float64)
        return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else (
            float(arr.mean()),
            0.0,
        )

    agg: dict = {}
    for k in scalar_keys:
        vals = [m[k] for m in fold_metrics]
        mu, sigma = _agg(vals)
        agg[k] = {"mean": mu, "std": sigma, "per_fold": vals}

    ece_mu, ece_sigma = _agg(fold_eces)
    agg["ece"] = {"mean": ece_mu, "std": ece_sigma, "per_fold": fold_eces}

    agg["per_class"] = []
    for c in range(NUM_CLASSES):
        class_agg = {}
        for metric in ("precision", "recall", "f1", "iou"):
            vals = [m["per_class"][c][metric] for m in fold_metrics]
            mu, sigma = _agg(vals)
            class_agg[metric] = {"mean": mu, "std": sigma, "per_fold": vals}
        agg["per_class"].append(class_agg)

    agg["combined_cm"] = sum(fold_cms)
    agg["fold_metrics"] = fold_metrics

    return agg


# OUTPUT HELPERS
def save_report(
    label: str,
    stats: dict,
    output_dir: Path,
    n_images: int,
    n_folds: int,
):
    lines = []
    lines.append(f"{label} Evaluation Report")
    lines.append("-" * 60)
    lines.append(f"Evaluated:       {datetime.now():%Y-%m-%d %H:%M}")
    lines.append(f"Images:          {n_images}")
    lines.append(f"Folds:           {n_folds}")
    lines.append("")

    def _m(key):
        d = stats[key]
        if n_folds == 1:
            return f"{d['mean']:.4f}"
        return f"{d['mean']:.4f} +/- {d['std']:.4f}"

    full_m = metrics_from_cm(stats["combined_cm"])
    lines.append("OVERALL (full combined):")
    lines.append(f"  Accuracy:              {full_m['accuracy']:.4f}")
    lines.append(f"  Weighted Precision:    {full_m['weighted_precision']:.4f}")
    lines.append(f"  Weighted Recall:       {full_m['weighted_recall']:.4f}")
    lines.append(f"  Weighted F1:           {full_m['weighted_f1']:.4f}")
    lines.append(f"  Weighted IoU:          {full_m['weighted_iou']:.4f}")
    lines.append(f"  ECE:                   {stats['ece']['mean']:.4f}")
    lines.append("")

    lines.append("PER-CLASS (full combined):")
    for c, name in enumerate(CLASS_NAMES):
        pc = full_m["per_class"][c]
        lines.append(f"\n  {name}:")
        lines.append(f"    Precision: {pc['precision']:.4f}")
        lines.append(f"    Recall:    {pc['recall']:.4f}")
        lines.append(f"    F1-Score:  {pc['f1']:.4f}")
        lines.append(f"    IoU:       {pc['iou']:.4f}")
    lines.append("")

    if n_folds > 1:
        lines.append(f"\nPER-FOLD STATISTICS ({n_folds} folds, mean +/- std):")
        lines.append("-" * 60)
        lines.append("")
        lines.append("OVERALL (mean +/- std):")
        lines.append(f"  Accuracy:              {_m('accuracy')}")
        lines.append(f"  Weighted Precision:    {_m('weighted_precision')}")
        lines.append(f"  Weighted Recall:       {_m('weighted_recall')}")
        lines.append(f"  Weighted F1:           {_m('weighted_f1')}")
        lines.append(f"  Weighted IoU:          {_m('weighted_iou')}")
        lines.append(f"  ECE:                   {_m('ece')}")
        lines.append("")

        lines.append("PER-CLASS (mean +/- std):")
        for c, name in enumerate(CLASS_NAMES):
            pc = stats["per_class"][c]
            lines.append(f"\n  {name}:")
            for metric in ("precision", "recall", "f1", "iou"):
                mu = pc[metric]["mean"]
                std = pc[metric]["std"]
                if n_folds > 1:
                    lines.append(
                        f"    {metric.capitalize():<10} {mu:.4f} +/- {std:.4f}"
                    )
                else:
                    lines.append(f"    {metric.capitalize():<10} {mu:.4f}")
        lines.append("")

    report_path = output_dir / "evaluation_report.txt"
    report_path.write_text("\n".join(lines))
    print(f"  Report -> {report_path}")
    print("\n".join(lines))


def plot_confusion_matrix(cm: np.ndarray, output_dir: Path):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / row_sums, 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (counts)", "Confusion Matrix (row-normalised)"],
        ["d", ".3f"],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)

    plt.tight_layout()
    out = output_dir / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix -> {out}")


def visualize_samples(samples: list, output_dir: Path, n_rows: int = 5):
    n = min(len(samples), n_rows)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]
    titles = ["Image", "Ground Truth", "Prediction"]
    for row, (ax_row, s) in enumerate(zip(axes, samples[:n])):
        displays = [
            s["img"],
            decode_mask_to_colors(s["true"]),
            decode_mask_to_colors(s["pred"]),
        ]
        for ax, data, title in zip(ax_row, displays, titles):
            ax.imshow(data)
            ax.axis("off")
            if row == 0:
                ax.set_title(title)
    plt.tight_layout()
    out = output_dir / "visualization.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Visualization -> {out}")


def save_metrics_json(stats: dict, output_dir: Path, n_folds: int):
    def _ser(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        return v

    out_dict = {
        "n_folds": n_folds,
        "mean_overall": {
            k: {"mean": stats[k]["mean"], "std": stats[k]["std"]}
            for k in [
                "accuracy",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
                "weighted_iou",
                "ece",
            ]
        },
        "mean_per_class": [
            {
                CLASS_NAMES[c]: {
                    m: {
                        "mean": stats["per_class"][c][m]["mean"],
                        "std": stats["per_class"][c][m]["std"],
                    }
                    for m in ("precision", "recall", "f1", "iou")
                }
            }
            for c in range(NUM_CLASSES)
        ],
        "combined_confusion_matrix": _ser(stats["combined_cm"]),
    }

    import json

    class _NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    path = output_dir / "metrics.json"
    path.write_text(json.dumps(out_dict, indent=2, cls=_NpEncoder))
    print(f"  Metrics JSON -> {path}")


# MAIN RUNNER
def run_model(key: str, cfg: dict, args):
    print(f"\n{'=' * 70}")
    print(f"  EVALUATING: {cfg['label']}")
    print(f"{'=' * 70}")

    device = _get_device()
    backend = cfg["backend"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths, mask_paths = get_data_paths(CLEAN_PATH, MASK_PATH, args.max_images)
    n_images = len(image_paths)

    # Load models
    print(f"\n  Loading models (device={device}, backend={backend})...")

    fold_cms: list[np.ndarray] = []
    fold_eces: list[float] = []
    all_samples: list[dict] = []

    def _free(models) -> None:
        """Move PyTorch models to CPU and release VRAM."""
        ms = models if isinstance(models, (list, tuple)) else [models]
        for m in ms:
            try:
                m.cpu()
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if backend in ("uni2h_lora", "segformer"):
        _load_fn = (
            load_uni2h_lora_folds if backend == "uni2h_lora" else load_segformer_folds
        )
        fold_ids = [args.fold] if args.fold else list(range(1, 6))

        for fi, fold_id in enumerate(fold_ids):
            fold_label = f"fold {args.fold}" if args.fold else f"fold {fold_id}"
            print(f"\n  [{fold_label}] Evaluating {n_images} images...")
            models = _load_fn(Path(cfg["model_dir"]), fold_id)
            cm, ece_tracker, samples = evaluate_fold(
                backend,
                models,
                image_paths,
                mask_paths,
                device,
            )
            fold_cms.append(cm)
            ece_val = ece_tracker.compute()
            fold_eces.append(ece_val)
            _fold_data = {
                **metrics_from_cm(cm),
                "ece": ece_val,
                "confusion_matrix": cm.tolist(),
            }
            (out_dir / f"fold_{fold_id}_metrics.json").write_text(
                json.dumps(_fold_data, indent=2)
            )
            print(
                f"    Fold {fold_id} metrics -> {out_dir / f'fold_{fold_id}_metrics.json'}"
            )
            existing_ids = {id(s) for s in all_samples}
            all_samples.extend(s for s in samples[:2] if id(s) not in existing_ids)
            _free(models)
            del models

    elif backend == "ensemble":
        gen_folds = sorted(Path(cfg["generalist_dir"]).glob("best_model_fold_*.pt"))
        spec_folds = sorted(
            Path(cfg["specialist_dir"]).glob("best_model_fold_*.weights.h5")
        )
        n_pairs = min(len(gen_folds), len(spec_folds))
        pair_indices = [args.fold - 1] if args.fold else list(range(n_pairs))

        for fi, pi in enumerate(pair_indices):
            fold_num = pi + 1
            fold_label = f"fold {args.fold}" if args.fold else f"fold {fold_num}"
            print(f"\n  [{fold_label}] Evaluating {n_images} images...")
            gm = load_torch_unet_folds(
                Path(cfg["generalist_dir"]),
                backbone="se_resnet50",
                single_fold=fold_num,
            )
            sm_models = load_tf_unet_folds(
                Path(cfg["specialist_dir"]),
                single_fold=fold_num,
            )
            models = (gm, sm_models)
            cm, ece_tracker, samples = evaluate_fold(
                backend,
                models,
                image_paths,
                mask_paths,
                device,
            )
            fold_cms.append(cm)
            ece_val = ece_tracker.compute()
            fold_eces.append(ece_val)
            _fold_data = {
                **metrics_from_cm(cm),
                "ece": ece_val,
                "confusion_matrix": cm.tolist(),
            }
            (out_dir / f"fold_{fold_num}_metrics.json").write_text(
                json.dumps(_fold_data, indent=2)
            )
            print(
                f"    Fold {fold_num} metrics -> {out_dir / f'fold_{fold_num}_metrics.json'}"
            )
            existing_ids = {id(s) for s in all_samples}
            all_samples.extend(s for s in samples[:2] if id(s) not in existing_ids)
            _free(gm)
            del gm, sm_models, models

    elif backend == "teacher":
        teacher = load_teacher_model(Path(cfg["model_path"]))
        print(f"\n  [teacher] Evaluating {n_images} images...")
        cm, ece_tracker, samples = evaluate_fold(
            backend,
            teacher,
            image_paths,
            mask_paths,
            device,
        )
        fold_cms.append(cm)
        ece_val = ece_tracker.compute()
        fold_eces.append(ece_val)
        _fold_data = {
            **metrics_from_cm(cm),
            "ece": ece_val,
            "confusion_matrix": cm.tolist(),
        }
        (out_dir / "fold_teacher_metrics.json").write_text(
            json.dumps(_fold_data, indent=2)
        )
        print(f"    Teacher metrics -> {out_dir / 'fold_teacher_metrics.json'}")
        all_samples.extend(samples[:2])
        _free(teacher)
        del teacher

    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    # Aggregate statistics
    stats = compute_fold_statistics(fold_cms, fold_eces)
    n_folds = len(fold_cms)

    # Outputs
    save_report(cfg["label"], stats, out_dir, n_images, n_folds)
    plot_confusion_matrix(stats["combined_cm"], out_dir)
    visualize_samples(all_samples, out_dir)
    save_metrics_json(stats, out_dir, n_folds)


def main():
    parser = argparse.ArgumentParser(
        description="Unified tissue segmentation evaluation script."
    )
    parser.add_argument(
        "--model-type",
        choices=[*MODEL_CONFIGS.keys(), "all"],
        default="all",
        help="Model type to evaluate (default: all).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Evaluate a single fold (1-based). Not applicable to 'teacher'.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit evaluation to this many images (for quick smoke-tests).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override root data directory (must contain clean/ and mask/).",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Override project root (default: ~/projects/ki-67). "
        "All model and data paths are resolved relative to this directory "
        "when --data-root is not set explicitly.",
    )
    args = parser.parse_args()

    global CLEAN_PATH, MASK_PATH
    if args.base_dir is not None:
        base = args.base_dir.resolve()
        CLEAN_PATH = base / Path(CLEAN_PATH).relative_to(_BASE)
        MASK_PATH = base / Path(MASK_PATH).relative_to(_BASE)
        for cfg in MODEL_CONFIGS.values():
            cfg["model_dir"] = base / Path(cfg["model_dir"]).relative_to(_BASE)
            cfg["output_dir"] = base / Path(cfg["output_dir"]).relative_to(_BASE)

    if args.data_root:
        CLEAN_PATH = args.data_root / "clean"
        MASK_PATH = args.data_root / "mask"

    keys = list(MODEL_CONFIGS.keys()) if args.model_type == "all" else [args.model_type]

    for key in keys:
        run_model(key, MODEL_CONFIGS[key], args)


if __name__ == "__main__":
    main()

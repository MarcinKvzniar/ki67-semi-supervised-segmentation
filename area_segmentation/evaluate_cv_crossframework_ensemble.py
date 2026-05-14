"""Cross-framework CV ensemble evaluation (PyTorch generalist + TF specialist)."""

import gc
import json
import os
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

warnings.filterwarnings("ignore")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("SM_FRAMEWORK", "tf.keras")

import tensorflow as tf
import segmentation_models as sm

import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp


# Paths / Config
_BASE = os.path.expanduser("~/projects/ki-67")

CLEAN_PATH = os.path.join(_BASE, "datasets/dataset_area/final_test_data/clean")
MASK_PATH = os.path.join(_BASE, "datasets/dataset_area/final_test_data/mask")

GENERALIST_MODEL_DIR = os.path.join(
    _BASE, "area_segmentation/models/cross-validation/unet_torch_cv_generalist_v1"
)

SPECIALIST_MODEL_DIR = os.path.join(
    _BASE, "area_segmentation/models/cross-validation/unet_tf_cv_specialist_v1"
)

OUTPUT_DIR = Path(SPECIALIST_MODEL_DIR) / "eval_outputs_crossframework"

_SFG_ENV = os.getenv("SINGLE_FOLD_GENERALIST", "").strip()
_SFS_ENV = os.getenv("SINGLE_FOLD_SPECIALIST", "").strip()
SINGLE_FOLD_GENERALIST = int(_SFG_ENV) if _SFG_ENV else None
SINGLE_FOLD_SPECIALIST = int(_SFS_ENV) if _SFS_ENV else None

_MAX_IMAGES_ENV = os.getenv("MAX_IMAGES", "").strip()
MAX_IMAGES = int(_MAX_IMAGES_ENV) if _MAX_IMAGES_ENV else None


# Model / Data constants
IMG_HEIGHT, IMG_WIDTH = 512, 512
NUM_CLASSES = 3

TORCH_BACKBONE = "se_resnet50"

TORCH_PREPROCESS = os.getenv("TORCH_PREPROCESS", "scale").strip().lower()

TF_BACKBONE = "seresnet50"
TF_ENCODER_WEIGHTS = "imagenet"
TF_PREPROCESS = "scale"


CLASS_NAMES = ["Background", "Cancer", "Other Tissue"]

PRIMARY_CLASS_COLORS = {
    0: (0, 0, 0),
    1: (245, 66, 66),
    2: (66, 135, 245),
}

CLASS_MAPPING = {
    (0, 0, 0): 0,
    (245, 66, 66): 1,
    (255, 0, 0): 1,
    (66, 135, 245): 2,
    (0, 110, 255): 2,
}

INVERSE_CLASS_MAPPING = {v: PRIMARY_CLASS_COLORS[v] for v in range(len(CLASS_NAMES))}


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# Runtime / Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_GPU_TORCH = DEVICE.type == "cuda"

try:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
except Exception:
    pass

BATCH_SIZE = 4 if USE_GPU_TORCH else 1

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Helpers
def convert_mask_to_classes(mask_rgb: np.ndarray) -> np.ndarray:
    out = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)
    for color, idx in CLASS_MAPPING.items():
        out[np.all(mask_rgb == color, axis=-1)] = idx
    return out


def decode_mask_to_colors(mask_cls: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask_cls.shape, 3), dtype=np.uint8)
    for cls, color in INVERSE_CLASS_MAPPING.items():
        out[mask_cls == cls] = color
    return out


def get_data_paths(clean_dir: str, mask_dir: str, max_images=None):
    clean_dir = Path(clean_dir)
    mask_dir = Path(mask_dir)

    image_paths, mask_paths = [], []

    for case_dir in sorted(clean_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        mask_case_dir = mask_dir / case_dir.name
        if not mask_case_dir.exists():
            continue
        for img_file in sorted(case_dir.glob("*.png")):
            mask_file = mask_case_dir / img_file.name
            if mask_file.exists():
                image_paths.append(img_file)
                mask_paths.append(mask_file)

    if not image_paths:
        print("No image-mask pairs found")
        return [], []

    if max_images is not None and len(image_paths) > max_images:
        rng = np.random.default_rng(42)
        idxs = rng.choice(len(image_paths), size=max_images, replace=False)
        image_paths = [image_paths[i] for i in idxs]
        mask_paths = [mask_paths[i] for i in idxs]

    print(f"Found {len(image_paths)} image-mask pairs")
    return image_paths, mask_paths


def load_image_and_mask_np(image_path: Path, mask_path: Path):
    img = np.array(
        Image.open(image_path)
        .convert("RGB")
        .resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR),
        dtype=np.uint8,
    )
    mask_rgb = np.array(
        Image.open(mask_path)
        .convert("RGB")
        .resize((IMG_WIDTH, IMG_HEIGHT), Image.NEAREST),
        dtype=np.uint8,
    )
    mask_cls = convert_mask_to_classes(mask_rgb)
    return img, mask_cls


def torch_preprocess(img_uint8: np.ndarray) -> torch.Tensor:
    img = img_uint8.astype(np.float32) / 255.0
    if TORCH_PREPROCESS == "imagenet":
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
    elif TORCH_PREPROCESS == "scale":
        pass
    else:
        raise ValueError(f"Unknown TORCH_PREPROCESS={TORCH_PREPROCESS!r}")
    return torch.from_numpy(img).permute(2, 0, 1).float()


def tf_preprocess(img_uint8: np.ndarray, preprocess_mode: str) -> np.ndarray:
    if preprocess_mode == "sm":
        preprocess_fn = sm.get_preprocessing(TF_BACKBONE)
        return preprocess_fn(img_uint8.astype(np.float32))
    if preprocess_mode == "scale":
        return img_uint8.astype(np.float32) / 255.0
    raise ValueError(f"Unknown TF_PREPROCESS={preprocess_mode!r}")


def ensemble_hard_overlay(probs_generalist: np.ndarray, probs_specialist: np.ndarray):
    """Hard overlay: specialist cancer (class 1) overwrites generalist."""
    mask_gen = np.argmax(probs_generalist, axis=-1)
    mask_spec = np.argmax(probs_specialist, axis=-1)

    final_mask = mask_gen.copy()
    cancer_idx = mask_spec == 1
    final_mask[cancer_idx] = 1

    final_probs = probs_generalist.copy()
    final_probs[cancer_idx] = probs_specialist[cancer_idx]
    return final_mask.astype(np.uint8), final_probs


def _add_to_confusion(cm: np.ndarray, true_mask: np.ndarray, pred_mask: np.ndarray):
    """Fast confusion-matrix accumulation without sklearn."""
    t = true_mask.ravel().astype(np.int64)
    p = pred_mask.ravel().astype(np.int64)
    idx = t * NUM_CLASSES + p
    counts = np.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(
        NUM_CLASSES, NUM_CLASSES
    )
    cm += counts


class ECETracker:
    def __init__(self, n_bins=10):
        self.n_bins = int(n_bins)
        self.bin_counts = np.zeros(self.n_bins, dtype=np.int64)
        self.bin_correct = np.zeros(self.n_bins, dtype=np.float64)
        self.bin_conf_sum = np.zeros(self.n_bins, dtype=np.float64)

    def update_from_probs(self, y_true: np.ndarray, y_probs: np.ndarray):
        labels = y_true.flatten().astype(np.int64)
        probs = y_probs.reshape(-1, y_probs.shape[-1]).astype(np.float64)

        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        correct = (preds == labels).astype(np.float64)

        bin_idx = np.clip((confs * self.n_bins).astype(np.int64), 0, self.n_bins - 1)
        np.add.at(self.bin_counts, bin_idx, 1)
        np.add.at(self.bin_correct, bin_idx, correct)
        np.add.at(self.bin_conf_sum, bin_idx, confs)

    def compute(self) -> float:
        total = self.bin_counts.sum()
        if total == 0:
            return 0.0
        ece = 0.0
        for b in range(self.n_bins):
            if self.bin_counts[b] == 0:
                continue
            acc = self.bin_correct[b] / self.bin_counts[b]
            conf = self.bin_conf_sum[b] / self.bin_counts[b]
            ece += abs(acc - conf) * (self.bin_counts[b] / total)
        return float(ece)


# Model loading
def build_torch_model() -> smp.Unet:
    model = smp.Unet(
        encoder_name=TORCH_BACKBONE,
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    )
    return model.to(DEVICE)


def load_torch_folds(model_dir: str, single_fold=None) -> list:
    model_dir = Path(model_dir)
    if single_fold is not None:
        ckpts = [model_dir / f"best_model_fold_{single_fold}.pt"]
    else:
        ckpts = sorted(model_dir.glob("best_model_fold_*.pt"))

    if not ckpts:
        raise FileNotFoundError(f"No PyTorch fold checkpoints found in {model_dir}")

    models = []
    for ckpt in ckpts:
        m = build_torch_model()
        state = torch.load(ckpt, map_location=DEVICE)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        m.load_state_dict(state)
        m.eval()
        models.append(m)
        print(f"  Loaded torch  {ckpt.name}")
    return models


def build_tf_model():
    return sm.Unet(
        backbone_name=TF_BACKBONE,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        classes=NUM_CLASSES,
        activation="softmax",
        encoder_weights=TF_ENCODER_WEIGHTS,
    )


def load_tf_folds(model_dir: str, single_fold=None) -> list:
    model_dir = Path(model_dir)
    if single_fold is not None:
        ckpts = [model_dir / f"best_model_fold_{single_fold}.weights.h5"]
    else:
        ckpts = sorted(model_dir.glob("best_model_fold_*.weights.h5"))

    if not ckpts:
        raise FileNotFoundError(f"No TF fold checkpoints found in {model_dir}")

    models = []
    for ckpt in ckpts:
        m = build_tf_model()
        m.load_weights(str(ckpt))
        models.append(m)
        print(f"  Loaded tf     {ckpt.name}")
    return models


# Inference
def predict_generalist_probs(models: list, batch_torch: torch.Tensor) -> np.ndarray:
    """Return (B,H,W,C) probs as float32."""
    with torch.no_grad():
        probs_sum = torch.zeros(
            batch_torch.shape[0],
            NUM_CLASSES,
            IMG_HEIGHT,
            IMG_WIDTH,
            device=batch_torch.device,
            dtype=torch.float32,
        )
        for m in models:
            probs_sum += F.softmax(m(batch_torch), dim=1)
        probs_avg = probs_sum / float(len(models))
        probs_avg = probs_avg.permute(0, 2, 3, 1).contiguous()
        return probs_avg.cpu().numpy().astype(np.float32)


def predict_specialist_probs(models: list, batch_tf: np.ndarray) -> np.ndarray:
    """Return (B,H,W,C) probs as float32."""
    batch_tf_t = tf.convert_to_tensor(batch_tf, dtype=tf.float32)
    avg = np.zeros(
        (batch_tf.shape[0], IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES), dtype=np.float64
    )
    for m in models:
        y = m(batch_tf_t, training=False)
        if isinstance(y, tf.Tensor):
            y = y.numpy()
        avg += y
    avg /= float(len(models))
    return avg.astype(np.float32)


def run_evaluation(
    generalist_models: list,
    specialist_models: list,
    image_paths: list,
    mask_paths: list,
):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ece = ECETracker(n_bins=10)

    rng = np.random.default_rng(42)
    sample_indices = set(
        rng.choice(
            len(image_paths), size=min(5, len(image_paths)), replace=False
        ).tolist()
    )
    samples = []

    n_total = len(image_paths)
    report_step = max(1, n_total // 10)

    for start in range(0, n_total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n_total)

        batch_imgs_uint8 = []
        batch_true = []
        batch_torch = []
        batch_tf = []

        for i in range(start, end):
            img_u8, mask_cls = load_image_and_mask_np(image_paths[i], mask_paths[i])
            batch_imgs_uint8.append(img_u8)
            batch_true.append(mask_cls)
            batch_torch.append(torch_preprocess(img_u8))
            batch_tf.append(tf_preprocess(img_u8, TF_PREPROCESS))

        batch_torch_t = torch.stack(batch_torch, dim=0).to(DEVICE)
        batch_tf_np = np.stack(batch_tf, axis=0).astype(np.float32)

        probs_g = predict_generalist_probs(generalist_models, batch_torch_t)
        probs_s = predict_specialist_probs(specialist_models, batch_tf_np)

        for bi in range(end - start):
            true_mask = batch_true[bi]
            mask_final, probs_final = ensemble_hard_overlay(probs_g[bi], probs_s[bi])

            _add_to_confusion(cm, true_mask, mask_final)
            ece.update_from_probs(true_mask, probs_final)

            idx_global = start + bi
            if idx_global in sample_indices:
                samples.append(
                    {
                        "img": (batch_imgs_uint8[bi].astype(np.float32) / 255.0),
                        "true": true_mask,
                        "pred": mask_final,
                    }
                )

        done = end
        if done % report_step < BATCH_SIZE or done == n_total:
            print(f"  {done}/{n_total} images processed")

        gc.collect()

    return cm, ece.compute(), samples


def compute_fold_statistics(
    generalist_models: list,
    specialist_models: list,
    image_paths: list,
    mask_paths: list,
) -> tuple:
    """Evaluate each fold pair individually, return (overall_stats, per_class_stats, n_folds)."""
    n_folds = min(len(generalist_models), len(specialist_models))
    if n_folds < 2:
        print("  Skipping per-fold std (fewer than 2 fold pairs).")
        return None, None, 0

    print(f"\nComputing per-fold metrics ({n_folds} fold pairs) ")
    fold_overall = []
    fold_per_class_lists = {cls: [] for cls in CLASS_NAMES}
    fold_ece = []

    for i in range(n_folds):
        print(f"  Fold {i + 1}/{n_folds} ")
        cm_i, ece_i, _ = run_evaluation(
            [generalist_models[i]], [specialist_models[i]], image_paths, mask_paths
        )
        overall_i, per_class_i = metrics_from_cm(cm_i)
        fold_overall.append(overall_i)
        fold_ece.append(ece_i)
        for cls in CLASS_NAMES:
            fold_per_class_lists[cls].append(per_class_i[cls])
        gc.collect()

    overall_stats = {}
    for key in fold_overall[0]:
        vals = [o[key] for o in fold_overall]
        overall_stats[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    overall_stats["ece"] = {
        "mean": float(np.mean(fold_ece)),
        "std": float(np.std(fold_ece)),
    }

    per_class_stats = {}
    for cls in CLASS_NAMES:
        per_class_stats[cls] = {}
        for metric in ("precision", "recall", "f1_score", "iou"):
            vals = [f[metric] for f in fold_per_class_lists[cls]]
            per_class_stats[cls][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
            }

    return overall_stats, per_class_stats, n_folds


# Metrics / Reporting
def metrics_from_cm(cm: np.ndarray):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1).astype(float)
    total = cm.sum().astype(float)

    precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    f1 = np.where(
        precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0
    )
    iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)

    weights = np.where(total > 0, support / total, 0.0)

    per_class = {
        CLASS_NAMES[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "iou": float(iou[i]),
            "support": int(support[i]),
        }
        for i in range(NUM_CLASSES)
    }

    overall = {
        "accuracy": float(tp.sum() / total) if total > 0 else 0.0,
        "precision_weighted": float((precision * weights).sum()) if total > 0 else 0.0,
        "recall_weighted": float((recall * weights).sum()) if total > 0 else 0.0,
        "f1_weighted": float((f1 * weights).sum()) if total > 0 else 0.0,
        "iou_weighted": float((iou * weights).sum()) if total > 0 else 0.0,
    }

    return overall, per_class


def save_report(
    cm: np.ndarray,
    ece: float,
    overall: dict,
    per_class: dict,
    fold_overall_stats: dict = None,
    fold_per_class_stats: dict = None,
    n_folds: int = 0,
):
    report_path = OUTPUT_DIR / "report_hard_overlay_full.txt"
    with open(report_path, "w") as f:
        f.write("Cross-framework CV Ensemble Evaluation Report\n")
        f.write("-" * 60 + "\n")
        f.write(f"Generalist (torch) dir:  {GENERALIST_MODEL_DIR}\n")
        f.write(f"Specialist (tf) dir:     {SPECIALIST_MODEL_DIR}\n")
        f.write(
            f"Torch folds:             {('single ' + str(SINGLE_FOLD_GENERALIST)) if SINGLE_FOLD_GENERALIST else 'all'}\n"
        )
        f.write(
            f"TF folds:                {('single ' + str(SINGLE_FOLD_SPECIALIST)) if SINGLE_FOLD_SPECIALIST else 'all'}\n"
        )
        f.write(f"TF preprocess:           {TF_PREPROCESS}\n")
        f.write(f"Torch preprocess:        {TORCH_PREPROCESS}\n")
        f.write(f"Device (torch):          {DEVICE}\n")
        f.write("\nOVERALL (full ensemble):\n")
        f.write(f"  Accuracy:              {overall['accuracy']:.4f}\n")
        f.write(f"  Weighted Precision:    {overall['precision_weighted']:.4f}\n")
        f.write(f"  Weighted Recall:       {overall['recall_weighted']:.4f}\n")
        f.write(f"  Weighted F1:           {overall['f1_weighted']:.4f}\n")
        f.write(f"  Weighted IoU:          {overall['iou_weighted']:.4f}\n")
        f.write(f"  ECE:                   {ece:.4f}\n")
        f.write("\nPER-CLASS (full ensemble):\n")
        for cls in CLASS_NAMES:
            s = per_class[cls]
            f.write(f"\n  {cls}:\n")
            f.write(f"    Precision: {s['precision']:.4f}\n")
            f.write(f"    Recall:    {s['recall']:.4f}\n")
            f.write(f"    F1-Score:  {s['f1_score']:.4f}\n")
            f.write(f"    IoU:       {s['iou']:.4f}\n")

        if fold_overall_stats is not None and n_folds >= 2:

            def _ms(d):
                return f"{d['mean']:.4f} +/- {d['std']:.4f}"

            f.write(f"\n\nPER-FOLD STATISTICS ({n_folds} fold pairs, mean +/- std):\n")
            f.write("-" * 60 + "\n")
            f.write("\nOVERALL (mean +/- std):\n")
            f.write(f"  Accuracy:              {_ms(fold_overall_stats['accuracy'])}\n")
            f.write(
                f"  Weighted Precision:    {_ms(fold_overall_stats['precision_weighted'])}\n"
            )
            f.write(
                f"  Weighted Recall:       {_ms(fold_overall_stats['recall_weighted'])}\n"
            )
            f.write(
                f"  Weighted F1:           {_ms(fold_overall_stats['f1_weighted'])}\n"
            )
            f.write(
                f"  Weighted IoU:          {_ms(fold_overall_stats['iou_weighted'])}\n"
            )
            f.write(f"  ECE:                   {_ms(fold_overall_stats['ece'])}\n")
            f.write("\nPER-CLASS (mean +/- std):\n")
            for cls in CLASS_NAMES:
                s = fold_per_class_stats[cls]
                f.write(f"\n  {cls}:\n")
                f.write(f"    Precision: {_ms(s['precision'])}\n")
                f.write(f"    Recall:    {_ms(s['recall'])}\n")
                f.write(f"    F1-Score:  {_ms(s['f1_score'])}\n")
                f.write(f"    IoU:       {_ms(s['iou'])}\n")

    print(f"Report saved: {report_path}")


def plot_confusion_matrix(cm: np.ndarray):
    cm = cm.astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cmn = cm / cm.sum(axis=1, keepdims=True)
        cmn = np.nan_to_num(cmn)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, data, fmt, title in [
        (axes[0], cm, "d", "Confusion Matrix (Raw Counts)"),
        (axes[1], cmn, ".2%", "Confusion Matrix (Normalized)"),
    ]:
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
    out = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def visualize_samples(samples: list):
    if not samples:
        return

    fig, axes = plt.subplots(len(samples), 3, figsize=(15, 5 * len(samples)))
    if len(samples) == 1:
        axes = np.array([axes])

    for i, s in enumerate(samples):
        axes[i, 0].imshow(s["img"])
        axes[i, 0].set_title("Original")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(decode_mask_to_colors(s["true"]))
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(decode_mask_to_colors(s["pred"]))
        axes[i, 2].set_title("Hard Overlay")
        axes[i, 2].axis("off")

    plt.tight_layout()
    out = OUTPUT_DIR / "ensemble_visualization.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def save_metrics_json(
    cm: np.ndarray,
    ece: float,
    overall: dict,
    per_class: dict,
    fold_overall_stats: dict = None,
    fold_per_class_stats: dict = None,
    n_folds: int = 0,
):
    total_pixels = int(cm.sum())
    class_distribution = {
        CLASS_NAMES[i]: {
            "pixel_count": int(cm[i].sum()),
            "percentage": float(cm[i].sum() / total_pixels * 100.0)
            if total_pixels
            else 0.0,
        }
        for i in range(NUM_CLASSES)
    }

    payload = {
        "overall_metrics": {
            **overall,
            "ece": float(ece),
        },
        "per_class_metrics": per_class,
        "class_distribution": class_distribution,
        "total_pixels": total_pixels,
        "device_torch": str(DEVICE),
        "generalist_dir": str(GENERALIST_MODEL_DIR),
        "specialist_dir": str(SPECIALIST_MODEL_DIR),
        "tf_preprocess": TF_PREPROCESS,
        "torch_preprocess": TORCH_PREPROCESS,
    }

    if fold_overall_stats is not None and n_folds >= 2:
        payload["fold_statistics"] = {
            "n_folds": n_folds,
            "overall": fold_overall_stats,
            "per_class": fold_per_class_stats,
        }

    out = OUTPUT_DIR / "metrics.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"Metrics saved: {out}")


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    torch.manual_seed(42)

    print("=" * 80)
    print("Cross-framework CV ensemble evaluation")
    print("=" * 80)
    print(f"Torch device: {DEVICE}")
    print(f"Output dir:   {OUTPUT_DIR}")

    image_paths, mask_paths = get_data_paths(
        CLEAN_PATH, MASK_PATH, max_images=MAX_IMAGES
    )
    if not image_paths:
        return

    print("\nLoading fold ensembles...")
    generalist_models = load_torch_folds(
        GENERALIST_MODEL_DIR, single_fold=SINGLE_FOLD_GENERALIST
    )
    specialist_models = load_tf_folds(
        SPECIALIST_MODEL_DIR, single_fold=SINGLE_FOLD_SPECIALIST
    )

    print("\nRunning inference...")
    cm, ece, samples = run_evaluation(
        generalist_models, specialist_models, image_paths, mask_paths
    )

    overall, per_class = metrics_from_cm(cm)

    fold_overall_stats, fold_per_class_stats, n_folds = compute_fold_statistics(
        generalist_models, specialist_models, image_paths, mask_paths
    )

    save_metrics_json(
        cm, ece, overall, per_class, fold_overall_stats, fold_per_class_stats, n_folds
    )
    save_report(
        cm, ece, overall, per_class, fold_overall_stats, fold_per_class_stats, n_folds
    )
    plot_confusion_matrix(cm)
    visualize_samples(samples)

    del generalist_models, specialist_models
    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    main()

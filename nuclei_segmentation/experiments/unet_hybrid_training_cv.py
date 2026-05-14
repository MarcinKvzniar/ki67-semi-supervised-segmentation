import argparse
import os
import warnings
from pathlib import Path
import random
import yaml

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=".*Protobuf gencode version.*"
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*A new version of Albumentations is available.*",
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # 0=all, 1=info, 2=warnings, 3=errors only
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["SM_FRAMEWORK"] = "tf.keras"

import segmentation_models as sm
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.utils import to_categorical
from PIL import Image

gpus = tf.config.experimental.list_physical_devices("GPU")

USE_GPU = False

if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU detected: Enabled memory growth for {len(gpus)} GPU(s)")
        USE_GPU = True
    except RuntimeError as e:
        print(f"Error configuring GPU: {e}")
        print("Falling back to CPU")
else:
    print("No GPU detected - using CPU for training")

    try:
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(4)
        print("CPU resources configured for training")
    except Exception:
        print("Using default CPU configuration")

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
LR = _cfg["lr"]
WEIGHT_DECAY = _cfg["weight_decay"]
SCHEDULER_FACTOR = _cfg["scheduler_factor"]
SCHEDULER_PATIENCE = _cfg["scheduler_patience"]
SCHEDULER_MIN_LR = _cfg["scheduler_min_lr"]
EARLY_STOPPING_PATIENCE = _cfg["early_stopping_patience"]
GRAD_CLIP = _cfg.get("grad_clip", 1.0)
LOSS_FN_NAME = _cfg.get("loss_fn", "combined_loss")
CLASS_WEIGHTS = tf.constant(_cfg["class_weights"], dtype=tf.float32)

IMG_HEIGHT, IMG_WIDTH = 512, 512
NUM_CLASSES = 4
CLASS_NAMES = ["Background", "Negative", "Positive", "Boundaries"]
CLASS_MAPPING = {
    (255, 255, 255): 0,  # White - Background
    (112, 112, 225): 1,  # Blue - Negative
    (250, 62, 62): 2,    # Red - Positive
    (0, 0, 0): 3,        # Black - Boundary
}

Path(VISUALIZATION_DIR).mkdir(parents=True, exist_ok=True)
Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)


# Cases
ALL_CASES = [
    "1",
    "3",
    "4",
    "5",
    "6",
    "7",
    "9",
    "10",
    "11",
    "12",
    "13",
    "2",
    "8",
    "19095743-3c9c-4d2f-bb95-a09ccdbba298",
    "49209911-b4da-49b0-95f7-e87d6584c021",
    "963a1b43-d11d-47cf-b354-4ce44ffc1b4a",
    "b3cdae4a-ed6a-40e0-ae4c-2ccce04db861",
    "217361d9-3380-4172-be35-b590b5c5871f",
    "5bc3e12f-adcf-448e-b5a6-deefcf265013",
    "adad0d5f-5554-4edb-8887-c5fff93bce9e",
    "ce1b9041-284c-410a-8690-96c99512435d",
    "2f37bc1b-7fe8-4f80-a7b1-ee2d8668e3f2",
    "5f1931cd-ba90-43cc-9035-17990871ab81",
    "aef6ca29-a218-4459-9d82-5d9bec074928",
    "e5e70662-62f6-48e6-a37b-7a8907410243",
]


# Helper Functions
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def convert_mask_to_classes(mask_np: np.ndarray) -> np.ndarray:
    """RGB or RGBA mask -> 2-D class-index array."""
    if mask_np.ndim == 2:
        return mask_np.astype(np.uint8)

    if mask_np.ndim != 3:
        raise ValueError(f"Unsupported mask shape: {mask_np.shape}")

    if mask_np.shape[-1] == 4:
        mask_np = mask_np[..., :3]
    elif mask_np.shape[-1] == 1:
        return mask_np[..., 0].astype(np.uint8)
    elif mask_np.shape[-1] != 3:
        raise ValueError(f"Unsupported mask channel count: {mask_np.shape[-1]}")

    out = np.zeros(mask_np.shape[:2], dtype=np.uint8)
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
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(
            hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5
        ),
    ]
)


# Data Loading
def get_pairs_for_cases(clean_root, mask_root, case_list):
    """Get image-mask pairs for specific cases."""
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
    """Combine silver and gold data, apply oversampling to gold."""
    s_train, g_train = build_pairs_for_cases(train_cases)
    s_val, g_val = build_pairs_for_cases(val_cases)

    if g_train:
        g_train_os = g_train * GOLD_OVERSAMPLING_FACTOR
    else:
        g_train_os = []

    train_pairs = s_train + g_train_os
    val_pairs = s_val + g_val

    random.shuffle(train_pairs)
    random.shuffle(val_pairs)

    return train_pairs, val_pairs, len(g_train), len(g_val), GOLD_OVERSAMPLING_FACTOR


# Data Generator
class DataGenerator(tf.keras.utils.Sequence):
    """Generates batches of images and masks for training/validation."""

    def __init__(
        self, image_paths, mask_paths, batch_size, augment=False, shuffle=False
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indices = np.arange(len(self.image_paths))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        start_idx = index * self.batch_size
        end_idx = (index + 1) * self.batch_size

        batch_indices = self.indices[start_idx:end_idx]
        batch_img_paths = [self.image_paths[i] for i in batch_indices]
        batch_mask_paths = [self.mask_paths[i] for i in batch_indices]

        batch_images, batch_masks = [], []

        for img_path, mask_path in zip(batch_img_paths, batch_mask_paths):
            try:
                img = np.array(
                    Image.open(img_path)
                    .convert("RGB")
                    .resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR)
                ).astype(np.uint8)
                mask_rgb = np.array(
                    Image.open(mask_path)
                    .convert("RGB")
                    .resize((IMG_WIDTH, IMG_HEIGHT), Image.NEAREST)
                ).astype(np.uint8)

                mask_cls = convert_mask_to_classes(mask_rgb)

                if self.augment:
                    aug = TRAIN_AUG(image=img, mask=mask_cls)
                    img, mask_cls = aug["image"], aug["mask"]

                img = img.astype(np.float32) / 255.0
                batch_images.append(img)
                batch_masks.append(mask_cls)
            except Exception as e:
                print(f"Error loading {img_path} or {mask_path}: {e}")
                continue

        masks_one_hot = to_categorical(
            np.array(batch_masks, dtype=np.uint8), num_classes=NUM_CLASSES
        )

        return tf.cast(np.array(batch_images, dtype=np.float32), tf.float32), tf.cast(
            masks_one_hot, tf.float32
        )

    def on_epoch_end(self):
        """Reshuffle data after each epoch if shuffle is enabled."""
        if self.shuffle:
            np.random.shuffle(self.indices)


# Model, Loss, and Metrics Definition
def build_unet(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), num_classes=NUM_CLASSES):
    """Builds a U-Net model with appropriate backbone based on available hardware."""
    backbone = "seresnet50" if USE_GPU else "mobilenetv2"

    print(f"Building U-Net model with {backbone} backbone")

    model = sm.Unet(
        backbone_name=backbone,
        input_shape=input_shape,
        classes=num_classes,
        activation="softmax",
        encoder_weights="imagenet",
    )

    return model


def decode_mask_to_colors_for_viz(mask):
    """Helper function to convert class indices back to RGB colors."""
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    inverse_class_mapping = {v: k for k, v in CLASS_MAPPING.items()}
    for class_index, color in inverse_class_mapping.items():
        color_mask[mask == class_index] = color
    return color_mask


def weighted_dice_loss(y_true, y_pred, smooth=1e-5):
    """Weighted Dice Loss function."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    loss = 0.0
    for i in range(NUM_CLASSES):
        y_true_i = y_true[..., i]
        y_pred_i = y_pred[..., i]

        intersection = K.sum(y_true_i * y_pred_i)
        union = K.sum(y_true_i) + K.sum(y_pred_i)

        dice = (2.0 * intersection + smooth) / (union + smooth)
        loss += CLASS_WEIGHTS[i] * (1.0 - dice)

    return loss / NUM_CLASSES


def weighted_focal_loss(y_true, y_pred, gamma=2.0):
    """Focal loss with class weights to address class imbalance."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    weights = tf.expand_dims(tf.expand_dims(CLASS_WEIGHTS, 0), 0)

    y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
    cross_entropy = -y_true * K.log(y_pred)

    loss = weights * K.pow(1.0 - y_pred, gamma) * cross_entropy

    return K.mean(K.sum(loss, axis=-1))


def combined_loss(y_true, y_pred):
    """Combines Weighted Dice Loss and Weighted Focal Loss."""
    return 0.5 * weighted_focal_loss(y_true, y_pred) + 0.5 * weighted_dice_loss(
        y_true, y_pred
    )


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


def f1_score_negative(y_true, y_pred, smooth=1e-5):
    """F1-Score for Negative class."""
    y_true = tf.cast(y_true[..., 1], tf.float32)
    y_pred = tf.cast(y_pred[..., 1], tf.float32)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred)
    return (2.0 * intersection + smooth) / (union + smooth)


def f1_score_positive(y_true, y_pred, smooth=1e-5):
    """F1-Score for Positive class."""
    y_true = tf.cast(y_true[..., 2], tf.float32)
    y_pred = tf.cast(y_pred[..., 2], tf.float32)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred)
    return (2.0 * intersection + smooth) / (union + smooth)


def f1_score_boundaries(y_true, y_pred, smooth=1e-5):
    """F1-Score for Boundaries class."""
    y_true = tf.cast(y_true[..., 3], tf.float32)
    y_pred = tf.cast(y_pred[..., 3], tf.float32)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred)
    return (2.0 * intersection + smooth) / (union + smooth)


def iou_score_negative(y_true, y_pred, smooth=1e-5):
    """IoU for Negative class."""
    y_true = tf.cast(y_true[..., 1], tf.float32)
    y_pred = tf.cast(y_pred[..., 1], tf.float32)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def iou_score_positive(y_true, y_pred, smooth=1e-5):
    """IoU for Positive class."""
    y_true = tf.cast(y_true[..., 2], tf.float32)
    y_pred = tf.cast(y_pred[..., 2], tf.float32)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


def iou_score_boundaries(y_true, y_pred, smooth=1e-5):
    """IoU for Boundaries class."""
    y_true = tf.cast(y_true[..., 3], tf.float32)
    y_pred = tf.cast(y_pred[..., 3], tf.float32)
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)


metrics = [
    f1_score_negative,
    f1_score_positive,
    f1_score_boundaries,
    iou_score_negative,
    iou_score_positive,
    iou_score_boundaries,
]


# Visualization Functions
def plot_fold_history(history, fold):
    """Plots training and validation metrics over epochs."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f"Fold {fold} -- Training History", fontsize=18)
    epochs = range(1, len(history.history["loss"]) + 1)

    axes[0, 0].plot(epochs, history.history["loss"], label="Training Loss")
    axes[0, 0].plot(epochs, history.history["val_loss"], label="Validation Loss")
    axes[0, 0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(epochs, history.history["f1_score_negative"], label="F1 Negative")
    axes[0, 1].plot(epochs, history.history["f1_score_positive"], label="F1 Positive")
    axes[0, 1].plot(
        epochs, history.history["f1_score_boundaries"], label="F1 Boundaries"
    )
    axes[0, 1].set(title="Val F1 by Class", xlabel="Epoch", ylabel="F1", ylim=(0, 1))
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(epochs, history.history["iou_score_negative"], label="IoU Negative")
    axes[1, 0].plot(epochs, history.history["iou_score_positive"], label="IoU Positive")
    axes[1, 0].plot(
        epochs, history.history["iou_score_boundaries"], label="IoU Boundaries"
    )
    axes[1, 0].set(title="Val IoU by Class", xlabel="Epoch", ylabel="IoU", ylim=(0, 1))
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].axis("off")

    plt.tight_layout()
    save_path = Path(VISUALIZATION_DIR) / f"history_fold_{fold}.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved history plot -> {save_path}")


def visualize_predictions(model, generator, fold, num_samples=3):
    """Visualizes Original | Ground Truth | Predicted Mask."""
    if len(generator) == 0:
        print("Warning: Generator is empty, cannot visualize predictions")
        return

    images, true_masks = generator[0]
    actual_samples = min(len(images), num_samples)

    if actual_samples == 0:
        print("Warning: No samples available for visualization")
        return

    images = images[:actual_samples]
    true_masks = true_masks[:actual_samples]

    print(f"Predicting on {actual_samples} validation images...")
    predictions = model.predict(images, verbose=0)
    predicted_masks = np.argmax(predictions, axis=-1)
    true_masks_indices = np.argmax(true_masks, axis=-1)

    fig = plt.figure(figsize=(15, actual_samples * 5))
    fig.suptitle(f"Fold {fold} Predictions", fontsize=16)
    for i in range(actual_samples):
        plt.subplot(actual_samples, 3, i * 3 + 1)
        plt.imshow(images[i])
        plt.title("Original Image")
        plt.axis("off")

        plt.subplot(actual_samples, 3, i * 3 + 2)
        plt.imshow(decode_mask_to_colors(true_masks_indices[i]))
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(actual_samples, 3, i * 3 + 3)
        plt.imshow(decode_mask_to_colors(predicted_masks[i]))
        plt.title("Predicted Mask")
        plt.axis("off")

    plt.tight_layout()

    save_path = Path(VISUALIZATION_DIR) / f"predictions_fold_{fold}.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved predictions -> {save_path}")


def plot_confusion_matrix(model, generator, fold):
    """Calculates and plots the normalized pixel-wise confusion matrix."""
    if len(generator) == 0:
        print("Warning: Generator is empty. Cannot plot confusion matrix.")
        return

    print("Calculating confusion matrix...")
    y_true, y_pred = [], []

    try:
        for i in range(len(generator)):
            images, masks = generator[i]
            predictions = model.predict(images, verbose=0)

            y_true.extend(np.argmax(masks, axis=-1).flatten())
            y_pred.extend(np.argmax(predictions, axis=-1).flatten())

        cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
        cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm_normalized, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)

        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            title="Normalized Confusion Matrix",
            ylabel="True label",
            xlabel="Predicted label",
        )

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{cm_normalized[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if cm_normalized[i, j] > 0.5 else "black",
                )

        fig.tight_layout()
        save_path = Path(VISUALIZATION_DIR) / f"cm_fold_{fold}.png"
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Saved confusion matrix -> {save_path}")
    except Exception as e:
        print(f"Error calculating confusion matrix: {e}")


def plot_cv_summary(all_fold_metrics: list):
    """Bar chart of mean +/- std across folds for key metrics."""
    keys = ["f1_negative", "f1_positive", "f1_boundaries", "f1_mean"]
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
    ax.set_xticklabels(["F1 Negative", "F1 Positive", "F1 Boundaries", "F1 Mean"])
    ax.set_ylim(0, 1)
    ax.set_title("Cross-Validation Summary (mean +/- std)", fontsize=15)
    ax.grid(axis="y", linestyle="--")
    save_path = Path(VISUALIZATION_DIR) / "cv_summary.png"
    plt.savefig(save_path)
    plt.close(fig)
    print(f"Saved CV summary -> {save_path}")


# Main Training Logic
def main():
    """Main function to execute K-Fold cross-validation training."""

    set_seed(42)
    print(f"\n{'=' * 55}")
    print("  K-Fold Cross-Validation (Nuclei Segmentation Hybrid)")
    print(f"  {N_FOLDS} folds  |  {'GPU' if USE_GPU else 'CPU'}")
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

        train_generator = DataGenerator(
            list(t_imgs), list(t_msks), BATCH_SIZE, augment=True, shuffle=True
        )
        val_generator = DataGenerator(
            list(v_imgs), list(v_msks), BATCH_SIZE, augment=False, shuffle=False
        )

        Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)

        model = build_unet()

        model_path = Path(MODEL_DIR) / f"best_model_fold_{fold}.h5"

        model.compile(
            optimizer=AdamW(
                learning_rate=LR, weight_decay=WEIGHT_DECAY, clipnorm=GRAD_CLIP
            ),
            loss=LOSS_FN,
            metrics=metrics,
        )

        callbacks = [
            ModelCheckpoint(
                filepath=str(model_path),
                save_best_only=True,
                monitor="val_f1_score_positive",
                mode="max",
                verbose=1,
                save_weights_only=False,
            ),
            ReduceLROnPlateau(
                monitor="val_f1_score_positive",
                mode="max",
                factor=SCHEDULER_FACTOR,
                patience=SCHEDULER_PATIENCE,
                min_lr=SCHEDULER_MIN_LR,
                verbose=1,
            ),
            EarlyStopping(
                monitor="val_f1_score_positive",
                mode="max",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1,
        )

        print(f"\n--- Fold {fold} Training Complete ---")

        model = keras.models.load_model(
            str(model_path),
            custom_objects={
                "combined_loss": combined_loss,
                "f1_score_negative": f1_score_negative,
                "f1_score_positive": f1_score_positive,
                "f1_score_boundaries": f1_score_boundaries,
                "iou_score_negative": iou_score_negative,
                "iou_score_positive": iou_score_positive,
                "iou_score_boundaries": iou_score_boundaries,
            },
        )

        print("\n--- Evaluation on Validation Set ---")
        val_results = model.evaluate(val_generator, verbose=0)
        print(f"Validation Loss: {val_results[0]:.4f}")

        best_epoch = int(np.argmax(history.history["val_f1_score_positive"]))

        fold_metrics = {
            "fold": fold,
            "best_epoch": best_epoch + 1,
            "f1_negative": float(history.history["val_f1_score_negative"][best_epoch]),
            "f1_positive": float(history.history["val_f1_score_positive"][best_epoch]),
            "f1_boundaries": float(
                history.history["val_f1_score_boundaries"][best_epoch]
            ),
            "f1_mean": (
                float(history.history["val_f1_score_negative"][best_epoch])
                + float(history.history["val_f1_score_positive"][best_epoch])
                + float(history.history["val_f1_score_boundaries"][best_epoch])
            )
            / 3,
            "iou_negative": float(
                history.history["val_iou_score_negative"][best_epoch]
            ),
            "iou_positive": float(
                history.history["val_iou_score_positive"][best_epoch]
            ),
            "iou_boundaries": float(
                history.history["val_iou_score_boundaries"][best_epoch]
            ),
            "iou_mean": (
                float(history.history["val_iou_score_negative"][best_epoch])
                + float(history.history["val_iou_score_positive"][best_epoch])
                + float(history.history["val_iou_score_boundaries"][best_epoch])
            )
            / 3,
        }
        all_fold_best.append(fold_metrics)

        print("\n--- Generating Visualizations ---")
        try:
            plot_fold_history(history, fold)
        except Exception as e:
            print(f"Error plotting history: {e}")

        try:
            visualize_predictions(
                model, val_generator, fold, num_samples=min(3, len(val_generator))
            )
        except Exception as e:
            print(f"Error visualizing predictions: {e}")

        try:
            plot_confusion_matrix(model, val_generator, fold)
        except Exception as e:
            print(f"Error generating confusion matrix: {e}")

    # Cross-validation summary
    if all_fold_best:
        print(f"\n{'=' * 55}")
        print("  CROSS-VALIDATION RESULTS")
        print(f"{'=' * 55}")
        for r in all_fold_best:
            print(
                f"  Fold {r['fold']}: F1_mean={r['f1_mean']:.4f}  IoU_mean={r['iou_mean']:.4f}"
            )

        keys = [
            "f1_negative",
            "f1_positive",
            "f1_boundaries",
            "f1_mean",
            "iou_negative",
            "iou_positive",
            "iou_boundaries",
            "iou_mean",
        ]
        print("\n  Mean +/- Std:")
        for k in keys:
            vals = [r[k] for r in all_fold_best]
            print(f"    {k:18s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

        plot_cv_summary(all_fold_best)


if __name__ == "__main__":
    main()

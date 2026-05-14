import argparse
import os
import warnings
from pathlib import Path
import random
import yaml

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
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

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["SM_FRAMEWORK"] = "tf.keras"

import segmentation_models as sm
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.utils import to_categorical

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
_DEFAULT_CFG = Path(__file__).parent / "configs" / "unet_tf_cv_specialist.yaml"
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
LOSS_FN_NAME = _cfg.get("loss_fn", "asymmetric_focal_loss")
CLASS_WEIGHTS = tf.constant(_cfg["class_weights"], dtype=tf.float32)
LR = _cfg["lr"]
WEIGHT_DECAY = _cfg["weight_decay"]
SCHEDULER_FACTOR = _cfg["scheduler_factor"]
SCHEDULER_PATIENCE = _cfg["scheduler_patience"]
SCHEDULER_MIN_LR = _cfg["scheduler_min_lr"]
EARLY_STOPPING_PATIENCE = _cfg["early_stopping_patience"]
GRAD_CLIP = _cfg.get("grad_clip", 0)

IMG_HEIGHT, IMG_WIDTH = 512, 512
NUM_CLASSES = 3
CLASS_NAMES = ["Background", "Cancer", "Other Tissue"]
CLASS_MAPPING = {
    (0, 0, 0): 0,      # Black  - Background
    (245, 66, 66): 1,  # Red    - Cancer
    (66, 135, 245): 2, # Blue   - Other tissue
}

Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
Path(VISUALIZATION_DIR).mkdir(parents=True, exist_ok=True)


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


# Helper Functions
def convert_mask_to_classes(mask_image):
    mask_classes = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)
    for color, class_index in CLASS_MAPPING.items():
        match = np.all(mask_image == color, axis=-1)
        mask_classes[match] = class_index
    return mask_classes


def augment_images(image, mask):
    augmenter = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.0625, scale_limit=0.1, rotate_limit=25, p=0.7
            ),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
            A.GridDistortion(p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5
            ),
            A.OneOf(
                [
                    A.GaussNoise(p=0.5),
                    A.Blur(blur_limit=3, p=0.5),
                ],
                p=0.3,
            ),
        ]
    )
    augmented = augmenter(image=image, mask=mask)
    return augmented["image"].astype(np.float32) / 255.0, augmented["mask"]


def decode_mask_to_colors(mask):
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    inverse_class_mapping = {v: k for k, v in CLASS_MAPPING.items()}
    for class_index, color in inverse_class_mapping.items():
        color_mask[mask == class_index] = color
    return color_mask


# Data Generator
class DataGenerator(tf.keras.utils.Sequence):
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
        batch_msk_paths = [self.mask_paths[i] for i in batch_indices]

        batch_images, batch_masks = [], []

        for img_path, mask_path in zip(batch_img_paths, batch_msk_paths):
            img = (
                img_to_array(load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH)))
                / 255.0
            )
            mask = img_to_array(
                load_img(mask_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
            )
            mask = convert_mask_to_classes(mask)

            if self.augment:
                img, mask = augment_images((img * 255).astype(np.uint8), mask)

            batch_images.append(img)
            batch_masks.append(mask)

        masks_one_hot = to_categorical(
            np.array(batch_masks, dtype=np.uint8), num_classes=NUM_CLASSES
        )
        return (
            tf.cast(np.array(batch_images, dtype=np.float32), tf.float32),
            tf.cast(masks_one_hot, tf.float32),
        )

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# Data Loading
def get_pairs_for_cases(clean_root, mask_root, case_list):
    """Return list of (img_path, mask_path) str tuples for a given case list."""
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
    """Build training and validation image/mask lists combining silver + gold data."""
    s_train = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, train_cases)
    g_train = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, train_cases)
    s_val = get_pairs_for_cases(SILVER_CLEAN_PATH, SILVER_MASK_PATH, val_cases)
    g_val = get_pairs_for_cases(GOLD_CLEAN_PATH, GOLD_MASK_PATH, val_cases)

    os_factor = GOLD_OVERSAMPLING_FACTOR
    g_train_os = g_train * os_factor
    train_pairs = s_train + g_train_os
    val_pairs = s_val + g_val

    random.shuffle(train_pairs)
    random.shuffle(val_pairs)
    return train_pairs, val_pairs, len(g_train), len(g_val), os_factor


# Model
def build_unet():
    backbone = "seresnet50" if USE_GPU else "mobilenetv2"
    print(f"Building U-Net model with {backbone} backbone")
    model = sm.Unet(
        backbone_name=backbone,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        classes=NUM_CLASSES,
        activation="softmax",
        encoder_weights="imagenet",
    )
    return model


# Loss and Metrics
def iou_score(y_true, y_pred, smooth=1e-5):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_fg = y_true[..., 1:]
    y_pred_fg = y_pred[..., 1:]
    intersection = K.sum(y_true_fg * y_pred_fg, axis=(0, 1, 2))
    union = (
        K.sum(y_true_fg, axis=(0, 1, 2))
        + K.sum(y_pred_fg, axis=(0, 1, 2))
        - intersection
    )
    return K.mean((intersection + smooth) / (union + smooth))


def f1_score(y_true, y_pred, smooth=1e-5):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_fg = y_true[..., 1:]
    y_pred_fg = y_pred[..., 1:]
    intersection = K.sum(y_true_fg * y_pred_fg, axis=(0, 1, 2))
    union = K.sum(y_true_fg, axis=(0, 1, 2)) + K.sum(y_pred_fg, axis=(0, 1, 2))
    return K.mean((2.0 * intersection + smooth) / (union + smooth))


def weighted_dice_loss(y_true, y_pred, smooth=1e-5):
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
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    weights = tf.expand_dims(tf.expand_dims(CLASS_WEIGHTS, 0), 0)
    y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
    cross_entropy = -y_true * K.log(y_pred)
    loss = weights * K.pow(1.0 - y_pred, gamma) * cross_entropy
    return K.mean(K.sum(loss, axis=-1))


def asymmetric_focal_loss(y_true, y_pred, gamma_pos=2.0, gamma_neg=4.0):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_c = y_true[..., 1]
    y_pred_c = y_pred[..., 1]
    y_pred_c = K.clip(y_pred_c, K.epsilon(), 1.0 - K.epsilon())
    pos_loss = -y_true_c * K.pow(1.0 - y_pred_c, gamma_pos) * K.log(y_pred_c)
    neg_loss = -(1.0 - y_true_c) * K.pow(y_pred_c, gamma_neg) * K.log(1.0 - y_pred_c)
    return K.mean(pos_loss + neg_loss)


def combined_loss(y_true, y_pred):
    return 0.5 * weighted_focal_loss(y_true, y_pred) + 0.5 * weighted_dice_loss(
        y_true, y_pred
    )


def f1_score_cancer(y_true, y_pred, smooth=1e-5):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_c = y_true[..., 1]
    y_pred_c = y_pred[..., 1]
    intersection = K.sum(y_true_c * y_pred_c)
    union = K.sum(y_true_c) + K.sum(y_pred_c)
    return (2.0 * intersection + smooth) / (union + smooth)


def f1_score_other(y_true, y_pred, smooth=1e-5):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_o = y_true[..., 2]
    y_pred_o = y_pred[..., 2]
    intersection = K.sum(y_true_o * y_pred_o)
    union = K.sum(y_true_o) + K.sum(y_pred_o)
    return (2.0 * intersection + smooth) / (union + smooth)


def iou_score_cancer(y_true, y_pred, smooth=1e-5):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_c = y_true[..., 1]
    y_pred_c = y_pred[..., 1]
    intersection = K.sum(y_true_c * y_pred_c)
    union = K.sum(y_true_c) + K.sum(y_pred_c) - intersection
    return (intersection + smooth) / (union + smooth)


def iou_score_other(y_true, y_pred, smooth=1e-5):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_c = y_true[..., 2]
    y_pred_c = y_pred[..., 2]
    intersection = K.sum(y_true_c * y_pred_c)
    union = K.sum(y_true_c) + K.sum(y_pred_c) - intersection
    return (intersection + smooth) / (union + smooth)


METRICS = [
    f1_score_cancer,
    f1_score_other,
    iou_score_cancer,
    iou_score_other,
    f1_score,
    iou_score,
]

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


# Visualization
def plot_fold_history(history, fold: int):
    try:
        fig, axs = plt.subplots(2, 2, figsize=(20, 14))
        fig.suptitle(f"Fold {fold} -- Training History", fontsize=20)

        axs[0, 0].plot(history.history["loss"], label="Train Loss")
        axs[0, 0].plot(history.history["val_loss"], label="Val Loss")
        axs[0, 0].set_title("Loss")
        axs[0, 0].legend()
        axs[0, 0].grid(linestyle="--")

        axs[0, 1].plot(history.history["f1_score_cancer"], label="Train F1 Cancer")
        axs[0, 1].plot(history.history["val_f1_score_cancer"], label="Val F1 Cancer")
        axs[0, 1].set_title("F1 Cancer")
        axs[0, 1].set_ylim(0, 1)
        axs[0, 1].legend()
        axs[0, 1].grid(linestyle="--")

        axs[1, 0].plot(history.history["iou_score_cancer"], label="Train IoU Cancer")
        axs[1, 0].plot(history.history["val_iou_score_cancer"], label="Val IoU Cancer")
        axs[1, 0].set_title("IoU Cancer")
        axs[1, 0].set_ylim(0, 1)
        axs[1, 0].legend()
        axs[1, 0].grid(linestyle="--")

        axs[1, 1].plot(history.history["val_f1_score_cancer"], label="Val F1 Cancer")
        axs[1, 1].plot(history.history["val_f1_score_other"], label="Val F1 Other")
        axs[1, 1].set_title("Val F1: Cancer vs Other")
        axs[1, 1].set_ylim(0, 1)
        axs[1, 1].legend()
        axs[1, 1].grid(linestyle="--")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        save_path = Path(VISUALIZATION_DIR) / f"history_fold_{fold}.png"
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Saved history plot -> {save_path}")
    except Exception as e:
        print(f"Error plotting fold history: {e}")


def plot_cv_summary(all_fold_best: list):
    keys = ["f1_cancer", "iou_cancer", "f1_other", "iou_other"]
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
    SEED = 42
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)

    print(f"\n{'=' * 55}")
    print(f"  K-Fold Cross-Validation  |  {N_FOLDS} folds  |  TF/Keras")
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
        print(
            f"  Gold patches  -> train: {n_gold_tr} (x{os_factor})  |  val: {n_gold_val}"
        )

        if not train_pairs:
            print("  [SKIP] No training data found.")
            continue

        if not USE_GPU and len(train_pairs) > 1000:
            train_pairs = train_pairs[:100]
            val_pairs = val_pairs[:20]
            print("  CPU subset: train=100, val=20")

        t_imgs, t_msks = zip(*train_pairs)
        v_imgs, v_msks = zip(*val_pairs) if val_pairs else ([], [])

        train_gen = DataGenerator(
            list(t_imgs), list(t_msks), BATCH_SIZE, augment=True, shuffle=True
        )
        val_gen = DataGenerator(
            list(v_imgs), list(v_msks), BATCH_SIZE, augment=False, shuffle=False
        )

        tf.keras.backend.clear_session()
        model = build_unet()

        model.compile(
            optimizer=AdamW(
                learning_rate=LR,
                weight_decay=WEIGHT_DECAY,
                clipnorm=GRAD_CLIP if GRAD_CLIP > 0 else None,
            ),
            loss=LOSS_FN,
            metrics=METRICS,
        )

        model_name = f"best_model_fold_{fold}.weights.h5"
        model_path = str(Path(MODEL_DIR) / model_name)

        callbacks = [
            ModelCheckpoint(
                filepath=model_path,
                save_best_only=True,
                monitor="val_f1_score_cancer",
                mode="max",
                verbose=1,
                save_weights_only=True,
            ),
            ReduceLROnPlateau(
                monitor="val_f1_score_cancer",
                mode="max",
                factor=SCHEDULER_FACTOR,
                patience=SCHEDULER_PATIENCE,
                min_lr=SCHEDULER_MIN_LR,
                verbose=1,
            ),
            EarlyStopping(
                monitor="val_f1_score_cancer",
                mode="max",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
        ]

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1,
        )

        val_f1_cancer_hist = history.history["val_f1_score_cancer"]
        best_epoch = int(np.argmax(val_f1_cancer_hist)) + 1

        fold_metrics = {
            "fold": fold,
            "f1_cancer": float(history.history["val_f1_score_cancer"][best_epoch - 1]),
            "iou_cancer": float(
                history.history["val_iou_score_cancer"][best_epoch - 1]
            ),
            "f1_other": float(history.history["val_f1_score_other"][best_epoch - 1]),
            "iou_other": float(history.history["val_iou_score_other"][best_epoch - 1]),
        }
        all_fold_best.append(fold_metrics)

        print(
            f"\n  Best epoch: {best_epoch}  |  "
            f"F1 Cancer: {fold_metrics['f1_cancer']:.4f}  |  "
            f"F1 Other: {fold_metrics['f1_other']:.4f}"
        )

        try:
            plot_fold_history(history, fold)
        except Exception as e:
            print(f"  Warning: visualisation error: {e}")

    # Cross-validation summary
    if all_fold_best:
        plot_cv_summary(all_fold_best)

        print(f"\n{'=' * 55}")
        print("  CROSS-VALIDATION COMPLETE")
        print(f"{'=' * 55}")
        keys = ["f1_cancer", "iou_cancer", "f1_other", "iou_other"]
        for k in keys:
            vals = [r[k] for r in all_fold_best]
            print(f"  {k:<15}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")


if __name__ == "__main__":
    main()

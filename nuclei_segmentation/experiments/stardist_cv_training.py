import argparse
import gc
import random
from pathlib import Path

import numpy as np
from csbdeep.utils import normalize
from skimage.io import imread as sk_imread
from skimage.measure import label
from sklearn.model_selection import StratifiedKFold
from stardist import fill_label_holes
from stardist.models import Config2D, StarDist2D

DUMMY_RUN = False
DUMMY_MAX_IMGS = 10

# Config
import yaml as _yaml

_DEFAULT_CFG = Path(__file__).parent / "configs" / f"{Path(__file__).stem}.yaml"
_parser_cfg = argparse.ArgumentParser(add_help=False)
_parser_cfg.add_argument("--config", type=Path, default=_DEFAULT_CFG)
_args_cfg, _ = _parser_cfg.parse_known_args()
with open(_args_cfg.config) as _f:
    _cfg = _yaml.safe_load(_f)
SILVER_CLEAN_PATH = _cfg["silver_clean_path"]
SILVER_MASK_PATH = _cfg["silver_mask_path"]
GOLD_CLEAN_PATH = _cfg["gold_clean_path"]
GOLD_MASK_PATH = _cfg["gold_mask_path"]
MODEL_DIR = _cfg["model_dir"]
N_FOLDS = _cfg["n_folds"]
N_RAYS = _cfg["n_rays"]
TRAIN_PATCH_SIZE = tuple(_cfg["train_patch_size"])
TRAIN_BATCH_SIZE = _cfg["train_batch_size"]
STEPS_PER_EPOCH_CAP = _cfg["steps_per_epoch_cap"]
EPOCHS = 2 if DUMMY_RUN else _cfg["epochs"]
GOLD_OVERSAMPLING_FACTOR = _cfg["gold_oversampling_factor"]
MAX_THRESH_IMAGES = _cfg["max_thresh_images"]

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

# Mask colour constants
_COLOR_POS = (250, 62, 62)  # Red  -> positive (class 2)
_COLOR_NEG = (112, 112, 225)  # Blue -> negative (class 1)


# Data helpers
def _get_pairs(clean_root: Path, mask_root: Path, case_list: list) -> list:
    """Return sorted list of (img_path, mask_path) for the given cases."""
    pairs = []
    for case_id in case_list:
        case_dir = clean_root / case_id
        if not case_dir.is_dir():
            continue
        for img_file in sorted(case_dir.glob("*.png")):
            mask_file = mask_root / case_id / f"{img_file.stem}_mask{img_file.suffix}"
            if mask_file.exists():
                pairs.append((img_file, mask_file))
    return pairs


def _process_pair(img_path: Path, mask_path: Path):
    """Read one (image, mask) pair and return (img_norm, instance_mask, class_dict).

    Returns None when the mask contains no foreground cells.
    """
    img = sk_imread(str(img_path))
    mask_rgb = sk_imread(str(mask_path))

    if mask_rgb.ndim == 3 and mask_rgb.shape[-1] == 4:
        mask_rgb = mask_rgb[..., :3]

    is_positive = np.all(mask_rgb == list(_COLOR_POS), axis=-1)
    is_negative = np.all(mask_rgb == list(_COLOR_NEG), axis=-1)
    foreground = is_positive | is_negative

    if not foreground.any():
        return None

    img_norm = normalize(img, 1, 99.8, axis=(0, 1)).astype(np.float32)
    instance_mask = label(foreground)
    instance_mask = fill_label_holes(instance_mask).astype(np.uint16)
    n_instances = int(instance_mask.max())
    if n_instances == 0:
        return None

    classes_arr = np.ones(n_instances + 1, dtype=int)
    pos_ids = np.unique(instance_mask[is_positive])
    pos_ids = pos_ids[pos_ids > 0]
    classes_arr[pos_ids] = 2
    c_dict = {i: int(classes_arr[i]) for i in range(1, n_instances + 1)}

    return img_norm, instance_mask, c_dict


def _load_pairs(pairs: list, max_images=None) -> tuple:
    """Load and pre-process a list of (img_path, mask_path) pairs."""
    X, Y, C = [], [], []
    for img_path, mask_path in pairs:
        if max_images is not None and len(X) >= max_images:
            break
        result = _process_pair(img_path, mask_path)
        if result is not None:
            X.append(result[0])
            Y.append(result[1])
            C.append(result[2])
    return X, Y, C


def build_fold_data(train_cases: list, val_cases: list) -> tuple:
    """Return (X_trn, Y_trn, C_trn, X_val, Y_val, C_val, stats)."""
    silver_trn = _get_pairs(
        Path(SILVER_CLEAN_PATH), Path(SILVER_MASK_PATH), train_cases
    )
    gold_trn = _get_pairs(Path(GOLD_CLEAN_PATH), Path(GOLD_MASK_PATH), train_cases)
    silver_val = _get_pairs(Path(SILVER_CLEAN_PATH), Path(SILVER_MASK_PATH), val_cases)
    gold_val = _get_pairs(Path(GOLD_CLEAN_PATH), Path(GOLD_MASK_PATH), val_cases)

    gold_trn_os = gold_trn * GOLD_OVERSAMPLING_FACTOR
    all_trn_pairs = silver_trn + gold_trn_os
    all_val_pairs = silver_val + gold_val

    random.shuffle(all_trn_pairs)
    random.shuffle(all_val_pairs)

    max_trn = DUMMY_MAX_IMGS if DUMMY_RUN else None
    max_val = DUMMY_MAX_IMGS if DUMMY_RUN else None

    print(
        f"  Loading train pairs  (silver: {len(silver_trn)},  gold raw: {len(gold_trn)}, "
        f"gold x{GOLD_OVERSAMPLING_FACTOR}: {len(gold_trn_os)},  total: {len(all_trn_pairs)})..."
    )
    X_trn, Y_trn, C_trn = _load_pairs(all_trn_pairs, max_images=max_trn)
    print(
        f"  Loading val pairs    (silver: {len(silver_val)},  gold: {len(gold_val)})..."
    )
    X_val, Y_val, C_val = _load_pairs(all_val_pairs, max_images=max_val)

    stats = {
        "n_train": len(X_trn),
        "n_val": len(X_val),
        "n_gold_train_raw": len(gold_trn),
        "n_gold_train_os": len(gold_trn_os),
        "n_gold_val": len(gold_val),
    }
    return X_trn, Y_trn, C_trn, X_val, Y_val, C_val, stats


# Main
def parse_args():
    parser = argparse.ArgumentParser(
        description="StarDist K-Fold CV training for Ki-67"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CFG,
        help=f"Path to YAML config file (default: {_DEFAULT_CFG}).",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Train only this fold (1-indexed). If omitted, trains all folds sequentially.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip a fold if its model directory already contains weights_best.h5.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=TRAIN_BATCH_SIZE,
        help=f"Training batch size (default: {TRAIN_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Number of training epochs per fold (default: {EPOCHS}).",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Quick smoke-test run (2 epochs, 10 images, 2 steps/epoch).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    dummy_run = args.dummy
    batch_size = args.batch_size
    epochs = 2 if dummy_run else args.epochs
    only_fold = args.fold
    skip_existing = args.skip_existing

    if only_fold is not None and not (1 <= only_fold <= N_FOLDS):
        raise ValueError(f"--fold must be between 1 and {N_FOLDS}, got {only_fold}")

    random.seed(42)
    np.random.seed(42)

    print(f"\n{'=' * 55}")
    print("  StarDist K-Fold Cross-Validation (Ki-67 Nuclei)")
    if only_fold:
        print(f"  Training fold {only_fold} only")
    else:
        print(f"  Training all {N_FOLDS} folds sequentially")
    print(f"  epochs={epochs}  batch_size={batch_size}  n_rays={N_RAYS}")
    print(f"{'=' * 55}\n")

    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)

    cases_arr = np.array(ALL_CASES)

    gold_flags = np.array(
        [1 if Path(GOLD_CLEAN_PATH, c).is_dir() else 0 for c in ALL_CASES]
    )
    n_gold_cases = int(gold_flags.sum())
    print(f"  Gold-annotated cases: {n_gold_cases}/{len(ALL_CASES)}")

    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    all_fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(cases_arr, gold_flags), start=1
    ):
        if only_fold is not None and fold != only_fold:
            continue

        train_cases = cases_arr[train_idx].tolist()
        val_cases = cases_arr[val_idx].tolist()

        model_name = f"stardist_ki67_fold_{fold}"
        model_dir = Path(MODEL_DIR) / model_name

        if skip_existing and (model_dir / "weights_best.h5").exists():
            print(
                f"\n  Fold {fold}: weights_best.h5 found, skipping (--skip_existing)."
            )
            continue

        print(f"\n{'-' * 50}")
        print(
            f"  FOLD {fold}/{N_FOLDS}  |  train cases: {len(train_cases)}  |  val cases: {len(val_cases)}"
        )
        print(f"{'-' * 50}")

        X_trn, Y_trn, C_trn, X_val, Y_val, C_val, stats = build_fold_data(
            train_cases, val_cases
        )
        print(f"  Loaded -> train: {stats['n_train']}  |  val: {stats['n_val']}")

        if not X_trn:
            print(f"  WARNING: No training data for fold {fold}, skipping.")
            continue

        steps_per_epoch = (
            2
            if dummy_run
            else min(len(X_trn) // max(batch_size, 1), STEPS_PER_EPOCH_CAP)
        )
        steps_per_epoch = max(steps_per_epoch, 1)

        conf = Config2D(
            n_rays=N_RAYS,
            axes="YXC",
            n_channel_in=3,
            n_classes=2,
            train_patch_size=TRAIN_PATCH_SIZE,
            train_batch_size=batch_size,
            train_steps_per_epoch=steps_per_epoch,
        )

        model = StarDist2D(conf, name=model_name, basedir=MODEL_DIR)
        print(
            f"  Model: {model_name}  |  batch_size: {batch_size}  |  steps/epoch: {steps_per_epoch}"
        )

        history = model.train(
            X_trn,
            Y_trn,
            classes=C_trn,
            validation_data=(X_val, Y_val, C_val),
            augmenter=None,
            epochs=epochs,
        )

        hist_dict = history.history if hasattr(history, "history") else {}
        min_val_loss = (
            float(np.min(hist_dict["val_loss"]))
            if "val_loss" in hist_dict
            else float("nan")
        )
        print(f"  Min val_loss: {min_val_loss:.6f}")

        # Optimize detection thresholds on the validation set
        prob_thresh = 0.5  # StarDist default
        nms_thresh = 0.4   # StarDist default
        if X_val and not dummy_run:
            try:
                print("  Optimizing thresholds...")
                if len(X_val) > MAX_THRESH_IMAGES:
                    idx = random.sample(range(len(X_val)), MAX_THRESH_IMAGES)
                    X_thresh = [X_val[i] for i in idx]
                    Y_thresh = [Y_val[i] for i in idx]
                    print(
                        f"  Subsampled to {MAX_THRESH_IMAGES}/{len(X_val)} images for threshold optimisation"
                    )
                else:
                    X_thresh, Y_thresh = X_val, Y_val
                model.optimize_thresholds(X_thresh, Y_thresh)
                prob_thresh = float(model.thresholds.prob)
                nms_thresh = float(model.thresholds.nms)
                print(f"  Thresholds -> prob={prob_thresh:.4f}  nms={nms_thresh:.4f}")
            except Exception as e:
                print(f"  WARNING: Threshold optimisation failed: {e}")
        else:
            print("  Skipping threshold optimisation (dummy run or empty val set).")

        all_fold_results.append(
            {
                "fold": fold,
                "min_val_loss": min_val_loss,
                "prob_thresh": prob_thresh,
                "nms_thresh": nms_thresh,
            }
        )

        del X_trn, Y_trn, C_trn, X_val, Y_val, C_val, model, history
        gc.collect()

    # Cross-validation summary
    if all_fold_results:
        print(f"\n{'=' * 55}")
        print("  CROSS-VALIDATION SUMMARY")
        print(f"{'=' * 55}")
        for r in all_fold_results:
            print(
                f"  Fold {r['fold']}: val_loss={r['min_val_loss']:.6f}  "
                f"prob={r['prob_thresh']:.4f}  nms={r['nms_thresh']:.4f}"
            )

        val_losses = [r["min_val_loss"] for r in all_fold_results]
        print(
            f"\n  Mean val_loss: {np.mean(val_losses):.6f} +/- {np.std(val_losses):.6f}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()

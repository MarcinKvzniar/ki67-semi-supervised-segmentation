"""Post-hoc threshold optimisation for StarDist CV fold models."""

import gc
import os
import argparse
import random
from pathlib import Path
import yaml as _yaml

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["SM_FRAMEWORK"] = "tf.keras"

from sklearn.model_selection import StratifiedKFold
from csbdeep.utils import normalize
from skimage.io import imread as sk_imread
from skimage.measure import label
from stardist import fill_label_holes
from stardist.models import StarDist2D

# Config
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
GOLD_OVERSAMPLING_FACTOR = _cfg["gold_oversampling_factor"]
MAX_THRESH_IMAGES = _cfg["max_thresh_images"]

_COLOR_POS = (250, 62, 62)
_COLOR_NEG = (112, 112, 225)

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


def _get_pairs(clean_root, mask_root, case_list):
    pairs = []
    for case_id in case_list:
        c_dir = Path(clean_root) / case_id
        m_dir = Path(mask_root) / case_id
        if not c_dir.is_dir():
            continue

        mask_lookup = {}
        if m_dir.is_dir():
            for mp in m_dir.glob("*.png"):
                key = mp.stem.replace("_mask", "") + ".png"
                mask_lookup[key] = mp
        for img_path in sorted(c_dir.glob("*.png")):
            mask_path = mask_lookup.get(img_path.name)
            if mask_path is not None:
                pairs.append((img_path, mask_path))
    return pairs


def _process_pair(img_path, mask_path):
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
    inst_mask = fill_label_holes(label(foreground)).astype(np.uint16)
    n_inst = int(inst_mask.max())
    if n_inst == 0:
        return None

    classes_arr = np.ones(n_inst + 1, dtype=int)
    pos_ids = np.unique(inst_mask[is_positive])
    classes_arr[pos_ids[pos_ids > 0]] = 2
    c_dict = {i: int(classes_arr[i]) for i in range(1, n_inst + 1)}
    return img_norm, inst_mask, c_dict


def load_val_data(val_cases):
    silver_val = _get_pairs(SILVER_CLEAN_PATH, SILVER_MASK_PATH, val_cases)
    gold_val = _get_pairs(GOLD_CLEAN_PATH, GOLD_MASK_PATH, val_cases)
    all_pairs = silver_val + gold_val

    if len(all_pairs) > MAX_THRESH_IMAGES:
        random.shuffle(silver_val)
        n_silver_budget = max(0, MAX_THRESH_IMAGES - len(gold_val))
        all_pairs = silver_val[:n_silver_budget] + gold_val
        print(
            f"  Subsampling to {len(all_pairs)} pairs "
            f"(silver: {len(all_pairs) - len(gold_val)}, gold: {len(gold_val)}) "
            f"out of {len(silver_val) + len(gold_val)} total"
        )

    X_val, Y_val = [], []
    for img_path, mask_path in all_pairs:
        result = _process_pair(img_path, mask_path)
        if result is not None:
            img_norm, inst_mask, _ = result
            X_val.append(img_norm)
            Y_val.append(inst_mask)

    print(f"  Validation set: {len(X_val)} images loaded")
    return X_val, Y_val


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--fold", type=int, default=None, help="Optimise only this fold (1-5)"
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-optimise even if thresholds.json already exists",
    )
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(42)
    np.random.seed(42)

    cases_arr = np.array(ALL_CASES)
    gold_flags = np.array(
        [1 if Path(GOLD_CLEAN_PATH, c).is_dir() else 0 for c in ALL_CASES]
    )

    kf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(cases_arr, gold_flags), start=1
    ):
        if args.fold is not None and fold != args.fold:
            continue

        model_name = f"stardist_ki67_fold_{fold}"
        thresh_file = Path(MODEL_DIR) / model_name / "thresholds.json"

        if thresh_file.exists() and not args.overwrite:
            print(
                f"\nFold {fold}: thresholds.json already exists, skipping. "
                f"Use --overwrite to force."
            )
            continue

        val_cases = cases_arr[val_idx].tolist()
        print(f"\n{'=' * 55}")
        print(f"  Fold {fold}/{N_FOLDS}  -- optimising thresholds")
        print(f"  Val cases: {val_cases}")

        print("  Loading validation data...")
        X_val, Y_val = load_val_data(val_cases)
        if not X_val:
            print("  WARNING: no validation images loaded, skipping fold.")
            continue

        print(f"  Loading model {model_name}...")
        model = StarDist2D(None, name=model_name, basedir=MODEL_DIR)
        print(
            f"  Thresholds before optimisation: prob={model.thresholds.prob:.4f}  "
            f"nms={model.thresholds.nms:.4f}"
        )

        try:
            model.optimize_thresholds(X_val, Y_val)
            print(
                f"  Thresholds after  optimisation: prob={model.thresholds.prob:.4f}  "
                f"nms={model.thresholds.nms:.4f}"
            )
            print(f"  Saved -> {thresh_file}")
        except Exception as e:
            print(f"  ERROR during optimize_thresholds: {e}")
            import traceback

            traceback.print_exc()

        del X_val, Y_val, model
        gc.collect()

    print("\nDone.")


if __name__ == "__main__":
    main()

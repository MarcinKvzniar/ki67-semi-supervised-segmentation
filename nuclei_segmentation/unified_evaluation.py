"""Evaluates all nuclei models under identical conditions and reports every metric."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as scipy_label
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("SM_FRAMEWORK", "tf.keras")

# Reproducibility
np.random.seed(42)
random.seed(42)

# Project root
_BASE = Path(os.path.expanduser("~/projects/ki-67"))

# CONFIGURATION
DATA_ROOT = _BASE / "datasets/dataset_nuclei/test_data_with_tissue"

MODEL_CONFIGS: dict[str, dict] = {
    "unet_tf": {
        "label": "TF UNet CV v2",
        "model_dir": _BASE
        / "nuclei_segmentation/models/cross-validation/unet_tf_cv_v2",
        "ckpt_glob": "best_model_fold_*.h5",
        "backend": "tf",
    },
    "uni2h_lora": {
        "label": "UNI2-h + UperNet + LoRA CV v1",
        "model_dir": _BASE
        / "nuclei_segmentation/models/cross-validation/uni2h_uppernet_lora_cv_v1",
        "ckpt_glob": "best_model_fold_*.pt",
        "backend": "uni2h_lora",
    },
    "stardist": {
        "label": "StarDist CV",
        "model_dir": _BASE / "nuclei_segmentation/models/stardist/stardist_cv",
        "ckpt_glob": "stardist_ki67_fold_*",
        "backend": "stardist",
    },
}

IMG_HEIGHT = IMG_WIDTH = 512
NUM_CLASSES = 4  # Background / Negative / Positive / Boundaries

# UNI2-h specific
UNI2H_INPUT_SIZE = 504
UNI2H_FEATURE_CHANNELS = 256
UNI2H_VIT_LAYERS = [5, 11, 17, 23]
UNI2H_IMAGENET_MEAN = [0.485, 0.456, 0.406]
UNI2H_IMAGENET_STD = [0.229, 0.224, 0.225]
UNI2H_LORA_RANK = 16
UNI2H_LORA_ALPHA = 32
UNI2H_LORA_DROPOUT = 0.1
UNI2H_LORA_TARGET = ["qkv", "proj"]

# Post-processing
MIN_OBJECT_SIZE = 50

STARDIST_PROB_THRESH: float | None = None

# ECE pixel budget
ECE_MAX_PIXELS = 100_000
ECE_SAMPLE_PER_PATCH = 10_000

MAX_PATCHES = None  # None = all patches

CLASS_NAMES = ["Background", "Negative", "Positive", "Boundaries"]
INVERSE_CLASS_MAPPING = {
    0: (255, 255, 255),
    1: (112, 112, 225),
    2: (250, 62, 62),
    3: (0, 0, 0),
}
KEYPOINT_TO_CLASS = {"negative": 1, "positive": 2}
JSON_CATEGORY_ID_TO_NAME = {0: "negative", 1: "positive"}
_FORMAT_A_CAT_ID_TO_NAME = {0: "positive", 1: "negative"}


# DATA LOADING
def load_slide_data(data_root: Path, max_patches: int | None = None) -> list[dict]:
    """Load patch data from test_data_with_tissue using the top-level annotations.json."""
    ann_file = data_root / "annotations.json"
    if not ann_file.exists():
        raise FileNotFoundError(f"annotations.json not found at {ann_file}")

    data = json.loads(ann_file.read_text())

    img_key_to_img: dict = {}
    for img in data["images"]:
        img_key_to_img[(img["slide_id"], img["id"])] = img

    anns_by_key: dict = defaultdict(list)
    for ann in data["annotations"]:
        label = None
        local_x = local_y = None

        kp = ann.get("keypoint")
        if isinstance(kp, dict) and "x" in kp and "y" in kp:
            label = _FORMAT_A_CAT_ID_TO_NAME.get(ann.get("category_id"))
            local_x = float(kp["x"])
            local_y = float(kp["y"])
        else:
            kps_list = ann.get("keypoints")
            if isinstance(kps_list, list) and len(kps_list) >= 2:
                label = JSON_CATEGORY_ID_TO_NAME.get(ann.get("category_id"))
                local_x = float(kps_list[0])
                local_y = float(kps_list[1])

        if label not in KEYPOINT_TO_CLASS or local_x is None:
            continue

        anns_by_key[(ann["slide_id"], ann["image_id"])].append(
            {
                "label": label,
                "local_x": local_x,
                "local_y": local_y,
            }
        )

    all_data: list[dict] = []
    missing_files = 0

    for key, keypoints in anns_by_key.items():
        if not keypoints:
            continue
        img_meta = img_key_to_img.get(key)
        if img_meta is None:
            continue

        patch_path = data_root / img_meta["file_name"]
        patch_name = patch_path.name
        mask_name = "mask_" + patch_name.replace(".jpg", ".png")
        mask_path = patch_path.parent / mask_name

        if not patch_path.exists() or not mask_path.exists():
            missing_files += 1
            continue

        slide_dir = data_root / img_meta["slide_id"]
        all_data.append(
            {
                "slide_dir": slide_dir,
                "patch_path": patch_path,
                "mask_path": mask_path,
                "patch_info": {"filename": patch_path.name, "keypoints": keypoints},
            }
        )

    print(
        f"Found {len(all_data)} valid patches "
        f"({missing_files} skipped -- image/mask file missing)."
    )
    if max_patches is not None and len(all_data) > max_patches:
        print(f"Sampling {max_patches} patches...")
        all_data = random.sample(all_data, max_patches)
    return all_data


# COMMON METRICS HELPERS
def decode_mask_to_colors(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in INVERSE_CLASS_MAPPING.items():
        out[mask == cls_id] = color
    return out


def find_connected_components(mask: np.ndarray, class_id: int) -> list[dict]:
    binary = (mask == class_id).astype(np.uint8)
    labeled, n = scipy_label(binary)
    comps = []
    for i in range(1, n + 1):
        comp_mask = labeled == i
        comps.append({"mask": comp_mask, "area": int(comp_mask.sum())})
    return comps


def check_component_has_keypoint(
    comp: dict, keypoints: list[dict], expected_label: str, proximity: int = 3
) -> bool:
    m = comp["mask"]
    for kp in keypoints:
        if kp["label"] != expected_label:
            continue
        xi, yi = int(round(kp["local_x"])), int(round(kp["local_y"]))
        if not (0 <= yi < m.shape[0] and 0 <= xi < m.shape[1]):
            continue
        if m[yi, xi]:
            return True
        y0 = max(0, yi - proximity)
        y1 = min(m.shape[0], yi + proximity + 1)
        x0 = max(0, xi - proximity)
        x1 = min(m.shape[1], xi + proximity + 1)
        if np.any(m[y0:y1, x0:x1]):
            return True
    return False


def evaluate_patch_coverage(
    keypoints: list[dict],
    pred_mask: np.ndarray,
    excluded_keypoints: list[dict] | None = None,
) -> dict:
    results: dict = {
        "keypoint_metrics": defaultdict(
            lambda: {"correct": 0, "incorrect": 0, "background": 0}
        ),
        "mask_metrics": defaultdict(
            lambda: {"with_keypoint": 0, "without_keypoint": 0, "total_area": 0}
        ),
        "total_keypoints": defaultdict(int),
        "excluded_keypoints": defaultdict(int),
        "confusion": defaultdict(int),
    }
    if excluded_keypoints:
        for kp in excluded_keypoints:
            results["excluded_keypoints"][kp["label"]] += 1

    for kp in keypoints:
        label = kp["label"]
        expected_id = KEYPOINT_TO_CLASS[label]
        xi, yi = int(round(kp["local_x"])), int(round(kp["local_y"]))
        results["total_keypoints"][label] += 1

        if not (0 <= yi < pred_mask.shape[0] and 0 <= xi < pred_mask.shape[1]):
            results["keypoint_metrics"][label]["background"] += 1
            continue

        predicted = int(pred_mask[yi, xi])
        if predicted == 0:
            results["keypoint_metrics"][label]["background"] += 1
        elif predicted == expected_id:
            results["keypoint_metrics"][label]["correct"] += 1
        else:
            results["keypoint_metrics"][label]["incorrect"] += 1
            if label == "negative" and predicted == 2:
                results["confusion"]["negative_as_positive"] += 1
            elif label == "positive" and predicted == 1:
                results["confusion"]["positive_as_negative"] += 1

    for class_name, class_id in [("negative", 1), ("positive", 2)]:
        for comp in find_connected_components(pred_mask, class_id):
            if check_component_has_keypoint(comp, keypoints, class_name):
                results["mask_metrics"][class_name]["with_keypoint"] += 1
            else:
                results["mask_metrics"][class_name]["without_keypoint"] += 1
            results["mask_metrics"][class_name]["total_area"] += comp["area"]

    return results


def evaluate_patch_ki67(keypoints: list[dict], pred_mask: np.ndarray) -> dict:
    gt_pos = sum(1 for k in keypoints if k["label"] == "positive")
    gt_neg = sum(1 for k in keypoints if k["label"] == "negative")
    gt_total = gt_pos + gt_neg
    gt_index = (gt_pos / gt_total) if gt_total > 0 else 0.0

    blobs_neg = find_connected_components(pred_mask, 1)
    blobs_pos = find_connected_components(pred_mask, 2)
    pred_pos = len(blobs_pos)
    pred_neg = len(blobs_neg)
    pred_total = pred_pos + pred_neg
    pred_index = (pred_pos / pred_total) if pred_total > 0 else 0.0

    return {
        "gt_pos": gt_pos,
        "gt_neg": gt_neg,
        "gt_total": gt_total,
        "gt_index": gt_index,
        "pred_pos": pred_pos,
        "pred_neg": pred_neg,
        "pred_total": pred_total,
        "pred_index": pred_index,
        "ki67_abs_error": abs(gt_index - pred_index),
    }


def aggregate_results(all_results: list[dict]) -> dict:
    agg: dict = {
        "keypoint_coverage": defaultdict(
            lambda: {"correct": 0, "incorrect": 0, "background": 0, "total": 0}
        ),
        "mask_validity": defaultdict(
            lambda: {
                "with_keypoint": 0,
                "without_keypoint": 0,
                "total": 0,
                "total_area": 0,
            }
        ),
        "excluded_keypoints": defaultdict(int),
        "confusion": defaultdict(int),
        "total_patches": len(all_results),
    }
    for r in all_results:
        for label, m in r["keypoint_metrics"].items():
            agg["keypoint_coverage"][label]["correct"] += m["correct"]
            agg["keypoint_coverage"][label]["incorrect"] += m["incorrect"]
            agg["keypoint_coverage"][label]["background"] += m["background"]
            agg["keypoint_coverage"][label]["total"] += r["total_keypoints"][label]
        for cls, m in r["mask_metrics"].items():
            agg["mask_validity"][cls]["with_keypoint"] += m["with_keypoint"]
            agg["mask_validity"][cls]["without_keypoint"] += m["without_keypoint"]
            agg["mask_validity"][cls]["total"] += (
                m["with_keypoint"] + m["without_keypoint"]
            )
            agg["mask_validity"][cls]["total_area"] += m["total_area"]
        for k, v in r["confusion"].items():
            agg["confusion"][k] += v
        for label, cnt in r["excluded_keypoints"].items():
            agg["excluded_keypoints"][label] += cnt
    return agg


def calculate_metrics(agg: dict) -> dict:
    metrics: dict = {"keypoint_coverage": {}, "mask_validity": {}, "overall": {}}
    total_correct = total_incorrect = total_background = total_keypoints = 0

    for label in ["negative", "positive"]:
        kp = agg["keypoint_coverage"][label]
        total = kp["total"]
        cov = kp["correct"] / total if total > 0 else 0.0
        bg = kp["background"] / total if total > 0 else 0.0
        inc = kp["incorrect"] / total if total > 0 else 0.0
        metrics["keypoint_coverage"][label] = {
            "total_keypoints": int(total),
            "correctly_covered": int(kp["correct"]),
            "coverage_rate": float(cov),
            "predicted_as_background": int(kp["background"]),
            "background_rate": float(bg),
            "incorrectly_covered": int(kp["incorrect"]),
            "incorrect_rate": float(inc),
        }
        total_correct += kp["correct"]
        total_incorrect += kp["incorrect"]
        total_background += kp["background"]
        total_keypoints += total

    if total_keypoints > 0:
        metrics["overall"]["keypoint_coverage_rate"] = float(
            total_correct / total_keypoints
        )
        metrics["overall"]["keypoint_background_rate"] = float(
            total_background / total_keypoints
        )
        metrics["overall"]["keypoint_incorrect_rate"] = float(
            total_incorrect / total_keypoints
        )

    total_excluded = int(sum(agg["excluded_keypoints"].values()))
    metrics["overall"]["excluded_keypoints"] = dict(agg["excluded_keypoints"])
    metrics["overall"]["total_evaluated_keypoints"] = int(total_keypoints)
    metrics["overall"]["total_original_keypoints"] = int(
        total_keypoints + total_excluded
    )
    if total_keypoints + total_excluded > 0:
        metrics["overall"]["cancer_region_keypoint_rate"] = float(
            total_keypoints / (total_keypoints + total_excluded)
        )

    for cls_name in ["negative", "positive"]:
        mm = agg["mask_validity"][cls_name]
        total = mm["total"]
        metrics["mask_validity"][cls_name] = {
            "total_masks": int(total),
            "masks_with_keypoint": int(mm["with_keypoint"]),
            "masks_without_keypoint": int(mm["without_keypoint"]),
            "validity_rate": float(mm["with_keypoint"] / total if total > 0 else 0.0),
            "false_positive_rate": float(
                mm["without_keypoint"] / total if total > 0 else 0.0
            ),
            "total_area": int(mm["total_area"]),
        }
    metrics["confusion"] = dict(agg["confusion"])
    return metrics


def calculate_ki67_metrics(ki67_results: list[dict]) -> dict:
    errors = [r["ki67_abs_error"] for r in ki67_results]
    m: dict = {"mae": float(np.mean(errors)) if errors else 0.0}
    total_gt_pos = sum(r["gt_pos"] for r in ki67_results)
    total_gt_all = sum(r["gt_total"] for r in ki67_results)
    total_pd_pos = sum(r["pred_pos"] for r in ki67_results)
    total_pd_all = sum(r["pred_total"] for r in ki67_results)
    m["global_gt"] = float(total_gt_pos / total_gt_all) if total_gt_all else 0.0
    m["global_pred"] = float(total_pd_pos / total_pd_all) if total_pd_all else 0.0
    m["global_error"] = float(abs(m["global_gt"] - m["global_pred"]))
    return m


def calculate_correlation_metrics(ki67_results: list[dict]) -> dict:
    """Compute Pearson r (+ R^2 and p-value) and ICC(2,1) for Ki-67 index,
    positive-cell count, and negative-cell count across all patches in a fold.
    """
    gt_indices = [r["gt_index"] for r in ki67_results]
    pred_indices = [r["pred_index"] for r in ki67_results]
    gt_pos = [r["gt_pos"] for r in ki67_results]
    pred_pos = [r["pred_pos"] for r in ki67_results]
    gt_neg = [r["gt_neg"] for r in ki67_results]
    pred_neg = [r["pred_neg"] for r in ki67_results]

    def safe_pearson(a: list, b: list) -> tuple[float, float, float]:
        """Returns (r, r^2, p-value)."""
        if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
            return float("nan"), float("nan"), float("nan")
        r, pval = pearsonr(a, b)
        return float(r), float(r**2), float(pval)

    r_idx, r2_idx, p_idx = safe_pearson(gt_indices, pred_indices)
    r_pos, r2_pos, p_pos = safe_pearson(gt_pos, pred_pos)
    r_neg, r2_neg, p_neg = safe_pearson(gt_neg, pred_neg)

    icc_idx = compute_icc21(gt_indices, pred_indices)
    icc_pos = compute_icc21(gt_pos, pred_pos)
    icc_neg = compute_icc21(gt_neg, pred_neg)

    return {
        # Pearson r / R^2 / p-value
        "ki67_index_pearson": r_idx,
        "ki67_index_r2": r2_idx,
        "ki67_index_pval": p_idx,
        "positive_count_pearson": r_pos,
        "positive_count_r2": r2_pos,
        "positive_count_pval": p_pos,
        "negative_count_pearson": r_neg,
        "negative_count_r2": r2_neg,
        "negative_count_pval": p_neg,
        # ICC(2,1) -- absolute agreement
        "ki67_index_icc": icc_idx["icc"],
        "ki67_index_icc_ci_low": icc_idx["ci95_low"],
        "ki67_index_icc_ci_high": icc_idx["ci95_high"],
        "ki67_index_icc_pval": icc_idx["pval"],
        "positive_count_icc": icc_pos["icc"],
        "positive_count_icc_ci_low": icc_pos["ci95_low"],
        "positive_count_icc_ci_high": icc_pos["ci95_high"],
        "positive_count_icc_pval": icc_pos["pval"],
        "negative_count_icc": icc_neg["icc"],
        "negative_count_icc_ci_low": icc_neg["ci95_low"],
        "negative_count_icc_ci_high": icc_neg["ci95_high"],
        "negative_count_icc_pval": icc_neg["pval"],
    }


def _extract_fold_scalars(fold_result: dict) -> dict:
    """Flatten a single fold's metric dicts into a flat {name: float} dict."""
    m = fold_result["metrics"]
    k = fold_result["ki67_metrics"]
    c = fold_result["correlation"]
    ov = m["overall"]
    return {
        "ece": fold_result["ece"],
        "ki67_mae": k["mae"],
        "ki67_global_gt": k["global_gt"],
        "ki67_global_pred": k["global_pred"],
        "ki67_global_error": k["global_error"],
        "coverage_overall": ov.get("keypoint_coverage_rate", 0.0),
        "background_overall": ov.get("keypoint_background_rate", 0.0),
        "incorrect_overall": ov.get("keypoint_incorrect_rate", 0.0),
        "coverage_positive": m["keypoint_coverage"]["positive"]["coverage_rate"],
        "coverage_negative": m["keypoint_coverage"]["negative"]["coverage_rate"],
        "validity_positive": m["mask_validity"]["positive"]["validity_rate"],
        "validity_negative": m["mask_validity"]["negative"]["validity_rate"],
        "fp_rate_positive": m["mask_validity"]["positive"]["false_positive_rate"],
        "fp_rate_negative": m["mask_validity"]["negative"]["false_positive_rate"],
        # Pearson r / R^2 / p-value
        "pearson_ki67": c["ki67_index_pearson"],
        "pearson_ki67_r2": c["ki67_index_r2"],
        "pearson_ki67_pval": c["ki67_index_pval"],
        "pearson_pos": c["positive_count_pearson"],
        "pearson_pos_r2": c["positive_count_r2"],
        "pearson_pos_pval": c["positive_count_pval"],
        "pearson_neg": c["negative_count_pearson"],
        "pearson_neg_r2": c["negative_count_r2"],
        "pearson_neg_pval": c["negative_count_pval"],
        # ICC(2,1)
        "icc_ki67": c["ki67_index_icc"],
        "icc_pos": c["positive_count_icc"],
        "icc_neg": c["negative_count_icc"],
    }


def aggregate_fold_metrics(fold_results: list[dict]) -> dict:
    """Compute mean +/- std (ddof=1) across folds for every scalar metric."""
    all_scalars = [_extract_fold_scalars(r) for r in fold_results]
    keys = list(all_scalars[0].keys())
    agg: dict = {}
    for key in keys:
        vals = [s[key] for s in all_scalars]
        finite = [v for v in vals if not math.isnan(v)]
        agg[key] = {
            "mean": float(np.mean(finite)) if finite else float("nan"),
            "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
            "per_fold": [float(v) for v in vals],
        }
    return agg


def compute_icc21(gt: list, pred: list) -> dict:
    """ICC(2,1) -- two-way mixed effects, absolute agreement, single measures."""
    from scipy.stats import f as f_dist

    n = len(gt)
    if n < 3:
        return {
            "icc": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "pval": float("nan"),
        }

    k = 2
    data = np.column_stack(
        [np.array(gt, dtype=np.float64), np.array(pred, dtype=np.float64)]
    )

    grand_mean = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)

    ss_total = float(np.sum((data - grand_mean) ** 2))
    ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
    ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
    ss_error = ss_total - ss_rows - ss_cols

    df_rows = n - 1
    df_cols = k - 1
    df_error = df_rows * df_cols

    ms_rows = ss_rows / df_rows
    ms_cols = ss_cols / df_cols
    ms_error = ss_error / df_error if df_error > 0 else 1e-12

    denom = ms_rows + (k - 1) * ms_error + (k / n) * (ms_cols - ms_error)
    icc = float((ms_rows - ms_error) / denom) if abs(denom) > 1e-12 else float("nan")

    f_obs = ms_rows / ms_error if ms_error > 1e-12 else float("inf")
    f_crit = f_dist.ppf(0.975, df_rows, df_error)
    f_low = f_obs / f_crit
    f_high = f_obs * f_crit
    c_ratio = (k / n) * (ms_cols / ms_error - 1) if ms_error > 1e-12 else 0.0
    ci_low = float((f_low - 1) / (f_low + k - 1 + c_ratio))
    ci_high = float((f_high - 1) / (f_high + k - 1 + c_ratio))

    pval = float(1.0 - f_dist.cdf(f_obs, df_rows, df_error))

    return {
        "icc": float(np.clip(icc, -1.0, 1.0)),
        "ci95_low": float(np.clip(ci_low, -1.0, 1.0)),
        "ci95_high": float(np.clip(ci_high, -1.0, 1.0)),
        "pval": pval,
    }


def compute_ece(
    y_true: np.ndarray, y_pred: np.ndarray, y_conf: np.ndarray, n_bins: int = 10
) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (y_conf > lo) & (y_conf <= hi)
        prop = float(np.mean(in_bin))
        if prop > 0:
            acc = float(np.mean(y_true[in_bin] == y_pred[in_bin]))
            conf = float(np.mean(y_conf[in_bin]))
            ece += abs(conf - acc) * prop
    return float(ece)


def remove_boundaries_from_nuclei(mask: np.ndarray) -> tuple[np.ndarray, int]:
    out = mask.copy()
    cnt = int(np.sum(out == 3))
    out[out == 3] = 0
    return out, cnt


def remove_small_objects(
    mask: np.ndarray, min_size: int = 50
) -> tuple[np.ndarray, dict]:
    out = mask.copy()
    removed: dict = {}
    for cls_id in [1, 2]:
        cls_name = CLASS_NAMES[cls_id]
        labeled, n_before = scipy_label((out == cls_id).astype(np.uint8))
        if n_before == 0:
            removed[cls_name] = 0
            continue

        sizes = np.bincount(labeled.ravel())[1:]
        small_ids = np.where(sizes < min_size)[0] + 1
        if len(small_ids):
            out[np.isin(labeled, small_ids)] = 0
        removed[cls_name] = int(len(small_ids))
    return out, removed


def apply_post_processing(
    mask: np.ndarray, min_size: int = MIN_OBJECT_SIZE
) -> tuple[np.ndarray, dict]:
    no_bounds, boundary_count = remove_boundaries_from_nuclei(mask)
    processed, removed = remove_small_objects(no_bounds, min_size=min_size)
    return processed, {
        "boundaries_removed": boundary_count,
        "small_objects_removed": removed,
    }


# GT CANCER MASK LOADING
def load_gt_cancer_mask(mask_path: Path) -> np.ndarray:
    """Load GT cancer mask PNG and return a binary cancer-region map."""
    from PIL import Image as _PIL

    arr = np.array(_PIL.open(str(mask_path)))
    if arr.ndim == 3:
        R, G = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16)
    else:
        binary = (arr > 0).astype(np.uint8)
        if binary.shape != (IMG_HEIGHT, IMG_WIDTH):
            binary = np.array(
                _PIL.fromarray(binary).resize((IMG_WIDTH, IMG_HEIGHT), _PIL.NEAREST)
            )
        return binary

    binary = ((R > 200) & ((G < 100) | (G > 200))).astype(np.uint8)
    if binary.shape != (IMG_HEIGHT, IMG_WIDTH):
        binary = np.array(
            _PIL.fromarray(binary).resize((IMG_WIDTH, IMG_HEIGHT), _PIL.NEAREST)
        )
    return binary


def filter_keypoints_by_cancer_mask(
    keypoints: list[dict], cancer_mask: np.ndarray
) -> tuple[list[dict], list[dict]]:
    ok, ex = [], []
    for kp in keypoints:
        xi, yi = int(round(kp["local_x"])), int(round(kp["local_y"]))
        if (
            0 <= yi < cancer_mask.shape[0]
            and 0 <= xi < cancer_mask.shape[1]
            and cancer_mask[yi, xi]
        ):
            ok.append(kp)
        else:
            ex.append(kp)
    return ok, ex


# FOLD DISCOVERY
def discover_fold_ids(model_dir: Path, backend: str) -> list[int]:
    """Return sorted list of fold IDs found in model_dir for the given backend."""
    if backend == "tf":
        files = sorted(model_dir.glob("best_model_fold_*.h5"))
        return [int(f.stem.rsplit("_", 1)[-1]) for f in files]
    elif backend == "uni2h_lora":
        files = sorted(model_dir.glob("best_model_fold_*.pt"))
        return [int(f.stem.rsplit("_", 1)[-1]) for f in files]
    elif backend == "stardist":
        dirs = sorted(d for d in model_dir.glob("stardist_ki67_fold_*") if d.is_dir())
        return [int(d.name.rsplit("_", 1)[-1]) for d in dirs]
    return []


# BACKEND -- TF/Keras UNet
def load_tf_models(model_dir: Path, single_fold: int | None) -> list:
    import segmentation_models as sm
    from tensorflow import keras

    if not hasattr(keras.utils, "generic_utils"):
        keras.utils.generic_utils = keras.utils

    if single_fold is not None:
        files = [model_dir / f"best_model_fold_{single_fold}.h5"]
    else:
        files = sorted(model_dir.glob("best_model_fold_*.h5"))
    if not files:
        raise FileNotFoundError(f"No .h5 fold checkpoints in {model_dir}")

    print(f"\nLoading TF UNet ensemble from {model_dir}")
    models = []
    for wf in files:
        m = sm.Unet(
            backbone_name="seresnet50",
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
            classes=NUM_CLASSES,
            activation="softmax",
            encoder_weights=None,
        )
        m.load_weights(str(wf))
        models.append(m)
        print(f"  Loaded  {wf.name}")
    return models


def predict_tf(models: list, cancer_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (pred_mask HxW uint8, confidence HxW float32)."""
    x = np.expand_dims(cancer_image.astype(np.float32), 0)
    probs = None
    for m in models:
        p = m.predict(x, verbose=0)[0]
        probs = p if probs is None else probs + p
    probs /= len(models)
    pred_mask = np.argmax(probs, axis=-1).astype(np.uint8)
    confidence = np.max(probs, axis=-1).astype(np.float32)
    return pred_mask, confidence


# BACKEND -- UNI2-h + UperNet + LoRA (PyTorch)
def _build_uni2h_lora_model() -> "torch.nn.Module":
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    class PyramidPoolingModule(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, pool_sizes=(1, 2, 3, 6)):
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
                F.interpolate(s(x), (h, w), mode="bilinear", align_corners=False)
                for s in self.stages
            ]
            return self.bottleneck(torch.cat(outs, dim=1))

    class UperNetHead(nn.Module):
        def __init__(
            self, in_ch: int, num_classes: int, feat_ch: int = UNI2H_FEATURE_CHANNELS
        ):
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
            self.ppm = PyramidPoolingModule(feat_ch, feat_ch)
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
                    lats[i].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            for i in range(3):
                lats[i] = self.fpn_convs[i](lats[i])
            ref = lats[0].shape[-2:]
            fused = torch.cat(
                [
                    F.interpolate(lats[i], ref, mode="bilinear", align_corners=False)
                    for i in range(4)
                ],
                dim=1,
            )
            out = self.fuse(fused)
            out = F.interpolate(out, out_size, mode="bilinear", align_corners=False)
            return self.classifier(out)

    class UNI2hUperNet(nn.Module):
        def __init__(self):
            super().__init__()
            kwargs = dict(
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
                act_layer=nn.SiLU,
                reg_tokens=8,
                dynamic_img_size=True,
            )
            self.encoder = timm.create_model(
                "hf-hub:MahmoodLab/UNI2-h", pretrained=False, **kwargs
            )
            self.decoder = UperNetHead(in_ch=1536, num_classes=NUM_CLASSES)

        def forward(self, x):
            out_size = x.shape[-2:]
            features = self.encoder.get_intermediate_layers(
                x, n=UNI2H_VIT_LAYERS, reshape=True
            )
            return self.decoder(list(features), out_size)

    model = UNI2hUperNet()
    lora_cfg = LoraConfig(
        r=UNI2H_LORA_RANK,
        lora_alpha=UNI2H_LORA_ALPHA,
        target_modules=UNI2H_LORA_TARGET,
        lora_dropout=UNI2H_LORA_DROPOUT,
        bias="none",
    )
    model.encoder = get_peft_model(model.encoder, lora_cfg)
    return model


def load_uni2h_lora_models(
    model_dir: Path, single_fold: int | None, device: "torch.device"
) -> list:
    import torch

    if single_fold is not None:
        files = [model_dir / f"best_model_fold_{single_fold}.pt"]
    else:
        files = sorted(model_dir.glob("best_model_fold_*.pt"))
    if not files:
        raise FileNotFoundError(f"No .pt fold checkpoints in {model_dir}")

    print(f"\nLoading UNI2-h + LoRA ensemble from {model_dir}")
    models = []
    for ckpt in files:
        m = _build_uni2h_lora_model()
        state = torch.load(ckpt, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        m.load_state_dict(state)
        m.eval()
        m.to(device)
        models.append(m)
        print(f"  Loaded  {ckpt.name}")
    return models


def predict_uni2h_lora(
    models: list, cancer_image: np.ndarray, device: "torch.device"
) -> tuple[np.ndarray, np.ndarray]:
    """Resize to UNI2H_INPUT_SIZE, predict, resize prediction back to IMG_HEIGHTxIMG_WIDTH."""
    import torch
    import torch.nn.functional as F
    from PIL import Image

    img_pil = Image.fromarray(
        (cancer_image * 255).clip(0, 255).astype(np.uint8)
    ).resize((UNI2H_INPUT_SIZE, UNI2H_INPUT_SIZE), Image.BILINEAR)
    img_arr = np.array(img_pil, dtype=np.float32) / 255.0
    mean = np.array(UNI2H_IMAGENET_MEAN, dtype=np.float32)
    std = np.array(UNI2H_IMAGENET_STD, dtype=np.float32)
    img_arr = (img_arr - mean) / std
    inp = torch.from_numpy(img_arr).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        logits_sum = torch.zeros(
            1, NUM_CLASSES, UNI2H_INPUT_SIZE, UNI2H_INPUT_SIZE, device=device
        )
        for m in models:
            logits_sum += m(inp)
        logits_avg = logits_sum / len(models)
        probs_t = F.softmax(logits_avg, dim=1)  # (1, C, H, W)
        probs_up = F.interpolate(
            probs_t, (IMG_HEIGHT, IMG_WIDTH), mode="bilinear", align_corners=False
        )

    probs_np = probs_up.squeeze(0).cpu().numpy()  # (C, H, W)
    pred_mask = np.argmax(probs_np, axis=0).astype(np.uint8)
    confidence = np.max(probs_np, axis=0).astype(np.float32)
    return pred_mask, confidence


# BACKEND -- StarDist
def load_stardist_models(model_dir: Path, single_fold: int | None) -> list:
    from csbdeep.utils import normalize as csbdeep_normalize
    from stardist.models import StarDist2D

    if single_fold is not None:
        fold_dirs = [model_dir / f"stardist_ki67_fold_{single_fold}"]
    else:
        fold_dirs = sorted(model_dir.glob("stardist_ki67_fold_*"))
    if not fold_dirs:
        raise FileNotFoundError(f"No StarDist fold dirs in {model_dir}")

    print(f"\nLoading StarDist ensemble from {model_dir}")
    models = []
    for fd in fold_dirs:
        m = StarDist2D(None, name=fd.name, basedir=str(model_dir))
        models.append(m)
        print(f"  Loaded  {fd.name}")
    return models


def _stardist_majority_vote(stacked: np.ndarray, min_votes: int = 2) -> np.ndarray:
    """Pixel-level ensemble: a pixel is foreground if >= min_votes folds agree."""
    occupied = (stacked > 0).sum(axis=0) >= min_votes
    votes_neg = (stacked == 1).sum(axis=0)
    votes_pos = (stacked == 2).sum(axis=0)
    result = np.zeros(stacked.shape[1:], dtype=np.uint8)
    result[occupied] = np.where(votes_pos[occupied] >= votes_neg[occupied], 2, 1)
    return result


def predict_stardist(
    models: list, img_raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from csbdeep.utils import normalize as csbdeep_normalize

    img_norm = csbdeep_normalize(img_raw, 1, 99.8, axis=(0, 1))

    fold_masks: list[np.ndarray] = []
    fold_confs: list[np.ndarray] = []

    for m in models:
        kwargs = (
            {}
            if STARDIST_PROB_THRESH is None
            else {"prob_thresh": STARDIST_PROB_THRESH}
        )
        instances, details = m.predict_instances(img_norm, **kwargs)
        n_inst = len(details["class_id"])
        class_lut = np.zeros(n_inst + 1, dtype=np.uint8)
        class_lut[1:] = details["class_id"]
        prob_lut = np.zeros(n_inst + 1, dtype=np.float32)
        prob_lut[1:] = details["prob"]
        fold_masks.append(class_lut[instances])
        fold_confs.append(prob_lut[instances])

    if len(fold_masks) == 1:
        pred_mask = fold_masks[0]
        confidence = fold_confs[0]
    else:
        pred_mask = _stardist_majority_vote(np.stack(fold_masks, axis=0))
        confidence = np.mean(np.stack(fold_confs, axis=0), axis=0).astype(np.float32)

    return pred_mask, confidence


# UNIFIED EVALUATION LOOP
def run_evaluation(
    backend: str,
    models: list,
    data_list: list[dict],
    device: "torch.device | None" = None,
) -> tuple[list, list, list, tuple]:
    from PIL import Image

    print(f"\nRunning evaluation ({len(models)} model(s), backend={backend})")

    all_coverage: list[dict] = []
    ki67_results: list[dict] = []
    samples: list[dict] = []
    ece_true: list[float] = []
    ece_pred: list[float] = []
    ece_conf: list[float] = []

    for i, data in enumerate(data_list):
        img_pil = (
            Image.open(str(data["patch_path"]))
            .convert("RGB")
            .resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR)
        )
        img_raw = np.array(img_pil, dtype=np.float32)  # HxWx3, [0, 255]
        img_norm = img_raw / 255.0

        cancer_mask = load_gt_cancer_mask(data["mask_path"])

        filtered_kps, excluded_kps = filter_keypoints_by_cancer_mask(
            data["patch_info"]["keypoints"], cancer_mask
        )

        if backend == "tf":
            pred_mask, confidence = predict_tf(models, img_norm)

        elif backend == "uni2h_lora":
            pred_mask, confidence = predict_uni2h_lora(models, img_norm, device)

        elif backend == "stardist":
            pred_mask, confidence = predict_stardist(models, img_raw)

        else:
            raise ValueError(f"Unknown backend: {backend}")

        pred_mask[cancer_mask == 0] = 0
        confidence[cancer_mask == 0] = 0.0

        pred_processed, pp_stats = apply_post_processing(pred_mask)

        cov = evaluate_patch_coverage(filtered_kps, pred_processed, excluded_kps)
        cov["patch_info"] = data["patch_info"]
        cov["post_processing"] = pp_stats
        all_coverage.append(cov)

        ki67 = evaluate_patch_ki67(filtered_kps, pred_processed)
        ki67["filename"] = data["patch_info"]["filename"]
        ki67_results.append(ki67)

        if len(ece_true) < ECE_MAX_PIXELS:
            gt_mask = np.zeros_like(pred_processed)
            for kp in filtered_kps:
                xi, yi = int(round(kp["local_x"])), int(round(kp["local_y"]))
                if 0 <= yi < gt_mask.shape[0] and 0 <= xi < gt_mask.shape[1]:
                    gt_mask[yi, xi] = KEYPOINT_TO_CLASS.get(kp["label"], 0)
            budget = min(
                ECE_SAMPLE_PER_PATCH, gt_mask.size, ECE_MAX_PIXELS - len(ece_true)
            )
            if budget > 0:
                idx = np.random.choice(gt_mask.size, size=budget, replace=False)
                ece_true.extend(gt_mask.flatten()[idx].tolist())
                ece_pred.extend(pred_processed.flatten()[idx].tolist())
                ece_conf.extend(confidence.flatten()[idx].tolist())

        entry = {
            "image": img_raw.astype(np.uint8),
            "cancer_mask": cancer_mask,
            "pred_mask": pred_processed,
            "keypoints": filtered_kps,
            "ki67": ki67,
        }
        if len(samples) < 5:
            samples.append(entry)
        elif random.random() < 0.1:
            samples[random.randint(0, len(samples) - 1)] = entry

        if (i + 1) % 10 == 0 or (i + 1) == len(data_list):
            print(f"  Processed {i + 1}/{len(data_list)}...")

    ece_tup = (np.array(ece_true), np.array(ece_pred), np.array(ece_conf))
    print(f"\nCollected {len(ece_true):,} pixels for ECE")
    return all_coverage, ki67_results, samples, ece_tup


# VISUALISATION
def visualize_3_panel(samples: list[dict], output_dir: Path) -> None:
    n = len(samples)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(18, 6 * n))
    if n == 1:
        axes = [axes]
    for i, s in enumerate(samples):
        img, c_mask, p_mask, kps, ki67 = (
            s["image"],
            s["cancer_mask"],
            s["pred_mask"],
            s["keypoints"],
            s["ki67"],
        )
        # Panel 1: image + cancer region overlay
        overlay = np.zeros_like(img)
        overlay[c_mask == 1] = [255, 255, 0]
        panel1 = img.copy()
        panel1[c_mask == 1] = cv2.addWeighted(
            img[c_mask == 1], 0.7, overlay[c_mask == 1], 0.3, 0
        )
        axes[i][0].imshow(panel1)
        axes[i][0].axis("off")
        axes[i][0].set_title("Input + Cancer Region", fontweight="bold")
        # Panel 2: GT keypoints
        axes[i][1].imshow(img)
        for kp in kps:
            c = "red" if kp["label"] == "positive" else "blue"
            axes[i][1].plot(
                kp["local_x"], kp["local_y"], "o", color=c, markersize=6, mec="white"
            )
        axes[i][1].axis("off")
        axes[i][1].set_title(
            f"GT Keypoints  Ki-67 GT={ki67['gt_index']:.2%}", fontweight="bold"
        )
        # Panel 3: prediction overlay
        pred_rgb = decode_mask_to_colors(p_mask)
        panel3 = cv2.addWeighted(img, 0.6, pred_rgb, 0.4, 0)
        axes[i][2].imshow(panel3)
        for kp in kps:
            c = "white" if kp["label"] == "positive" else "cyan"
            axes[i][2].plot(kp["local_x"], kp["local_y"], "x", color=c, markersize=5)
        axes[i][2].axis("off")
        axes[i][2].set_title(
            f"Prediction  Pred={ki67['pred_index']:.2%}  Err={ki67['ki67_abs_error']:.3f}",
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(output_dir / "visualization_3_panel.png", dpi=150)
    plt.close()
    print("Visualisation saved.")


# REPORT
def generate_report(
    label: str,
    backend: str,
    model_dir: Path,
    output_dir: Path,
    mean_std: dict,
    fold_results: list[dict],
    num_patches: int,
    n_folds: int,
) -> None:
    def _fmt(key: str, pct: bool = False, decimals: int = 4) -> str:
        e = mean_std[key]
        if pct:
            return f"{e['mean'] * 100:.2f}% +/- {e['std'] * 100:.2f}%"
        return f"{e['mean']:.{decimals}f} +/- {e['std']:.{decimals}f}"

    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, "w") as f:
        f.write("NUCLEI SEGMENTATION UNIFIED EVALUATION REPORT\n")
        f.write("==============================================\n")
        f.write(f"Model:              {label}\n")
        f.write(f"Backend:            {backend}\n")
        f.write(f"Model dir:          {model_dir}\n")
        f.write(f"Folds evaluated:    {n_folds}\n")
        f.write("Reporting:          mean +/- std (ddof=1) across folds\n")
        f.write("Cancer Region:      GT masks from test_data_with_tissue\n")
        f.write(f"Total Patches:      {num_patches}\n")
        f.write(
            f"Post-Processing:    boundary removal + small-object removal (min_size={MIN_OBJECT_SIZE})\n"
        )
        f.write(f"Generated:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        f.write(f"  ECE (Calibration): {_fmt('ece')}\n")

        f.write("\n--- 1. KI-67 INDEX ACCURACY ---\n")
        f.write(f"  Mean Absolute Error (Patch-level): {_fmt('ki67_mae')}\n")
        f.write(f"  Global GT Ki-67 Index:             {_fmt('ki67_global_gt')}\n")
        f.write(f"  Global Pred Ki-67 Index:           {_fmt('ki67_global_pred')}\n")
        f.write(f"  Global Error:                      {_fmt('ki67_global_error')}\n")

        f.write("\n--- 2. KEYPOINT COVERAGE & VALIDITY ---\n")
        f.write("  OVERALL COVERAGE (Keypoint-wise):\n")
        f.write(
            f"    Keypoint Coverage Rate (Correctly predicted): {_fmt('coverage_overall', pct=True)}\n"
        )
        f.write(
            f"    Predicted as Background:                      {_fmt('background_overall', pct=True)}\n"
        )
        for cls in ["positive", "negative"]:
            f.write(f"  {cls.upper()}:\n")
            f.write(
                f"    Coverage Rate:              {_fmt(f'coverage_{cls}', pct=True)}\n"
            )
            f.write(
                f"    Mask Validity Rate (w/ KP): {_fmt(f'validity_{cls}', pct=True)}\n"
            )
            f.write(
                f"    False Positive Rate (w/o):  {_fmt(f'fp_rate_{cls}', pct=True)}\n"
            )

        f.write("\n--- 3. CORRELATION & AGREEMENT ---\n")
        f.write(
            "  ICC(2,1) -- Two-way mixed, absolute agreement (Shrout & Fleiss 1979):\n"
        )
        f.write(f"  Ki-67 Index ICC:              {_fmt('icc_ki67')}\n")
        f.write(f"  Positive-Count ICC:           {_fmt('icc_pos')}\n")
        f.write(f"  Negative-Count ICC:           {_fmt('icc_neg')}\n")
        f.write("  Pearson r (reference):\n")
        e = mean_std["pearson_ki67"]
        e2 = mean_std["pearson_ki67_r2"]
        ep = mean_std["pearson_ki67_pval"]
        f.write(
            f"  Ki-67 Index  r={e['mean']:.4f}+/-{e['std']:.4f}  R^2={e2['mean']:.4f}+/-{e2['std']:.4f}  p={ep['mean']:.2e}\n"
        )
        e = mean_std["pearson_pos"]
        e2 = mean_std["pearson_pos_r2"]
        ep = mean_std["pearson_pos_pval"]
        f.write(
            f"  Positive     r={e['mean']:.4f}+/-{e['std']:.4f}  R^2={e2['mean']:.4f}+/-{e2['std']:.4f}  p={ep['mean']:.2e}\n"
        )
        e = mean_std["pearson_neg"]
        e2 = mean_std["pearson_neg_r2"]
        ep = mean_std["pearson_neg_pval"]
        f.write(
            f"  Negative     r={e['mean']:.4f}+/-{e['std']:.4f}  R^2={e2['mean']:.4f}+/-{e2['std']:.4f}  p={ep['mean']:.2e}\n"
        )

        f.write("\n--- PER-FOLD DETAIL ---\n")
        f.write(
            f"  {'Fold':<6} {'MAE':>8} {'Cov%':>8} {'ECE':>8} {'ICC(2,1)':>10} {'[95% CI]':>18} {'Pearson r':>10}\n"
        )
        f.write(f"  {'-' * 72}\n")
        for i, fr in enumerate(fold_results):
            mae = mean_std["ki67_mae"]["per_fold"][i]
            cov = mean_std["coverage_overall"]["per_fold"][i]
            ece_f = mean_std["ece"]["per_fold"][i]
            icc_v = mean_std["icc_ki67"]["per_fold"][i]
            ci_lo = fr["correlation"]["ki67_index_icc_ci_low"]
            ci_hi = fr["correlation"]["ki67_index_icc_ci_high"]
            r_v = mean_std["pearson_ki67"]["per_fold"][i]
            f.write(
                f"  {i + 1:<6} {mae:>8.4f} {cov * 100:>8.2f} {ece_f:>8.4f} "
                f"{icc_v:>10.4f} [{ci_lo:.4f}, {ci_hi:.4f}] {r_v:>10.4f}\n"
            )

    print(f"\nReport saved -> {report_path}")


def print_summary(label: str, mean_std: dict) -> None:
    n_folds = len(mean_std["ki67_mae"]["per_fold"])

    def _fmt(key: str, pct: bool = False) -> str:
        e = mean_std[key]
        if pct:
            return f"{e['mean'] * 100:.2f}% +/- {e['std'] * 100:.2f}%"
        return f"{e['mean']:.4f} +/- {e['std']:.4f}"

    bar = "=" * 65
    print(f"\n{bar}")
    print(f"  RESULTS: {label}")
    print(f"  (mean +/- std across {n_folds} fold(s))")
    print(bar)
    print(f"  ECE (Calibration):                {_fmt('ece')}")
    print("\n  --- 1. KI-67 INDEX ACCURACY ---")
    print(f"  MAE (Patch-level):                {_fmt('ki67_mae')}")
    print(f"  Global GT Ki-67 Index:            {_fmt('ki67_global_gt')}")
    print(f"  Global Pred Ki-67 Index:          {_fmt('ki67_global_pred')}")
    print(f"  Global Error:                     {_fmt('ki67_global_error')}")
    print("\n  --- 2. KEYPOINT COVERAGE & VALIDITY ---")
    print("  OVERALL COVERAGE (Keypoint-wise):")
    print(f"    Coverage Rate (Correct):        {_fmt('coverage_overall', pct=True)}")
    print(f"    Predicted as Background:        {_fmt('background_overall', pct=True)}")
    print("  POSITIVE:")
    print(f"    Coverage Rate:                  {_fmt('coverage_positive', pct=True)}")
    print(f"    Mask Validity Rate (w/ KP):     {_fmt('validity_positive', pct=True)}")
    print(f"    False Positive Rate (w/o KP):   {_fmt('fp_rate_positive', pct=True)}")
    print("  NEGATIVE:")
    print(f"    Coverage Rate:                  {_fmt('coverage_negative', pct=True)}")
    print(f"    Mask Validity Rate (w/ KP):     {_fmt('validity_negative', pct=True)}")
    print(f"    False Positive Rate (w/o KP):   {_fmt('fp_rate_negative', pct=True)}")
    print("\n  --- 3. CORRELATION & AGREEMENT ---")
    print("  ICC(2,1) -- absolute agreement:")
    print(f"    Ki-67 Index ICC:                {_fmt('icc_ki67')}")
    print(f"    Positive-Count ICC:             {_fmt('icc_pos')}")
    print(f"    Negative-Count ICC:             {_fmt('icc_neg')}")
    print("  Pearson r (reference):")
    e = mean_std["pearson_ki67"]
    e2 = mean_std["pearson_ki67_r2"]
    ep = mean_std["pearson_ki67_pval"]
    print(
        f"    Ki-67 Index  r={e['mean']:.4f}+/-{e['std']:.4f}  R^2={e2['mean']:.4f}  p={ep['mean']:.2e}"
    )
    e = mean_std["pearson_pos"]
    e2 = mean_std["pearson_pos_r2"]
    ep = mean_std["pearson_pos_pval"]
    print(
        f"    Positive     r={e['mean']:.4f}+/-{e['std']:.4f}  R^2={e2['mean']:.4f}  p={ep['mean']:.2e}"
    )
    e = mean_std["pearson_neg"]
    e2 = mean_std["pearson_neg_r2"]
    ep = mean_std["pearson_neg_pval"]
    print(
        f"    Negative     r={e['mean']:.4f}+/-{e['std']:.4f}  R^2={e2['mean']:.4f}  p={ep['mean']:.2e}"
    )
    print(bar)


# PER-MODEL RUNNER
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _free_torch_models(models, device) -> None:
    """Move PyTorch models to CPU and release GPU memory."""
    import gc

    if isinstance(models, list):
        for m in models:
            try:
                m.cpu()
            except Exception:
                pass
    gc.collect()
    if device is not None and getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.empty_cache()


def run_model(
    model_key: str,
    data_list: list[dict],
    single_fold: int | None,
    cfg: dict,
    output_dir: Path | None = None,
) -> None:
    label = cfg["label"]
    model_dir = cfg["model_dir"]
    backend = cfg["backend"]
    if output_dir is None:
        output_dir = _BASE / "nuclei_segmentation/models/final-eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  EVALUATING: {label}")
    print(f"{'=' * 70}")

    device = None
    if backend == "uni2h_lora":
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PyTorch device: {device}")

    if single_fold is not None:
        fold_ids = [single_fold]
    else:
        fold_ids = discover_fold_ids(model_dir, backend)
    if not fold_ids:
        raise FileNotFoundError(f"No fold checkpoints found in {model_dir}")
    print(f"Folds to evaluate: {fold_ids}")

    fold_results: list[dict] = []
    all_samples: list[dict] = []

    for fold_id in fold_ids:
        print(f"\n--- Fold {fold_id} / {fold_ids[-1]} ---")

        if backend == "tf":
            models = load_tf_models(model_dir, fold_id)
        elif backend == "uni2h_lora":
            models = load_uni2h_lora_models(model_dir, fold_id, device)
        elif backend == "stardist":
            models = load_stardist_models(model_dir, fold_id)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        all_coverage, ki67_results, samples, ece_data = run_evaluation(
            backend, models, data_list, device=device
        )

        _free_torch_models(models, device)
        del models

        existing_ids = {id(s) for s in all_samples}
        all_samples.extend(s for s in samples[:2] if id(s) not in existing_ids)

        agg = aggregate_results(all_coverage)
        metrics = calculate_metrics(agg)
        ki67_metrics = calculate_ki67_metrics(ki67_results)
        correlation = calculate_correlation_metrics(ki67_results)

        ece_true, ece_pred, ece_conf = ece_data
        ece_value = (
            compute_ece(ece_true, ece_pred, ece_conf) if len(ece_true) > 0 else 0.0
        )

        fold_result = {
            "fold": fold_id,
            "metrics": metrics,
            "ki67_metrics": ki67_metrics,
            "correlation": correlation,
            "ece": ece_value,
        }
        fold_results.append(fold_result)
        print(
            f"  Fold {fold_id}: MAE={ki67_metrics['mae']:.4f}  "
            f"Cov={metrics['overall'].get('keypoint_coverage_rate', 0):.2%}  "
            f"ECE={ece_value:.4f}  "
            f"ICC={correlation['ki67_index_icc']:.4f}  "
            f"r={correlation['ki67_index_pearson']:.4f}"
        )

        fold_dump = output_dir / f"{model_key}_fold_{fold_id}_metrics.json"
        with open(fold_dump, "w") as _f:
            json.dump(fold_result, _f, indent=2, cls=NumpyEncoder)
        print(f"  Fold {fold_id} metrics saved -> {fold_dump}")

    mean_std = aggregate_fold_metrics(fold_results)

    visualize_3_panel(all_samples, output_dir)

    generate_report(
        label,
        backend,
        model_dir,
        output_dir,
        mean_std,
        fold_results,
        len(data_list),
        len(fold_ids),
    )

    print_summary(label, mean_std)

    full_output = {
        "model": label,
        "backend": backend,
        "model_dir": str(model_dir),
        "n_folds": len(fold_ids),
        "fold_results": fold_results,
        "mean_std": mean_std,
    }
    with open(output_dir / "full_metrics_dump.json", "w") as f:
        json.dump(full_output, f, indent=4, cls=NumpyEncoder)
    print(f"JSON dump saved -> {output_dir / 'full_metrics_dump.json'}")


# MAIN
def main():
    global DATA_ROOT

    parser = argparse.ArgumentParser(
        description="Unified nuclei segmentation evaluation"
    )
    parser.add_argument(
        "--model-type",
        choices=["unet_tf", "uni2h_lora", "stardist", "all"],
        default="all",
        help="Which model(s) to evaluate",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Override model directory for the selected model type",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Evaluate a single fold (1-5); default: full ensemble",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help=f"Patch data root (default: {DATA_ROOT})",
    )
    parser.add_argument(
        "--max-patches",
        type=int,
        default=None,
        help="Cap number of patches for a quick test",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Override project root (default: ~/projects/ki-67). "
        "All model and data paths are resolved relative to this directory "
        "when --model-dir / --data-root are not set explicitly.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for evaluation outputs "
        "(default: <base-dir>/nuclei_segmentation/models/final-eval)",
    )
    args = parser.parse_args()

    if args.base_dir is not None:
        base = args.base_dir.resolve()
        for cfg in MODEL_CONFIGS.values():
            cfg["model_dir"] = base / Path(cfg["model_dir"]).relative_to(_BASE)
        DATA_ROOT = base / Path(DATA_ROOT).relative_to(_BASE)
        if args.data_root == Path(DATA_ROOT):
            args.data_root = DATA_ROOT

    if args.output_dir is None:
        root = args.base_dir.resolve() if args.base_dir else _BASE
        args.output_dir = root / "nuclei_segmentation/models/final-eval"

    print("\n" + "=" * 70)
    print("  UNIFIED NUCLEI SEGMENTATION EVALUATION")
    print("=" * 70)

    data_list = load_slide_data(args.data_root, max_patches=args.max_patches)
    if not data_list:
        print("ERROR: No data found. Check --data-root.")
        return

    total_pos = sum(
        sum(1 for k in d["patch_info"]["keypoints"] if k["label"] == "positive")
        for d in data_list
    )
    total_neg = sum(
        sum(1 for k in d["patch_info"]["keypoints"] if k["label"] == "negative")
        for d in data_list
    )
    total_kp = total_pos + total_neg
    print(f"\nTotal Patches:    {len(data_list)}")
    print(f"Total Keypoints:  {total_kp:,}  (pos={total_pos:,}, neg={total_neg:,})")
    if total_kp > 0:
        print(f"GT Ki-67 Index:   {total_pos / total_kp * 100:.2f}%")

    if args.model_type == "all":
        keys_to_run = list(MODEL_CONFIGS.keys())
    else:
        keys_to_run = [args.model_type]

    for key in keys_to_run:
        cfg = dict(MODEL_CONFIGS[key])
        if args.model_dir is not None and len(keys_to_run) == 1:
            cfg["model_dir"] = args.model_dir
        try:
            run_model(key, data_list, args.fold, cfg, output_dir=args.output_dir)
        except Exception as exc:
            print(f"\nERROR evaluating {cfg['label']}: {exc}")
            import traceback

            traceback.print_exc()
            print("Continuing with next model...\n")

    print("\n" + "=" * 70)
    print("  ALL EVALUATIONS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

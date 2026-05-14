"""QuPath evaluation script for nuclei segmentation."""

from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as scipy_label
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")

# Reproducibility
np.random.seed(42)
random.seed(42)

# Project root
_BASE = Path(os.path.expanduser("~/projects/ki-67"))

# CONFIGURATION
DATA_ROOT = _BASE / "datasets/dataset_nuclei/test_data_with_tissue"
QUPATH_PRED_DIR = _BASE / "datasets/dataset_nuclei/qupath_pred"
OUTPUT_DIR = _BASE / "nuclei_segmentation/models/final-eval/qupath/"

IMG_HEIGHT = IMG_WIDTH = 512
NUM_CLASSES = 4  # Background / Negative / Positive / Boundaries
MIN_OBJECT_SIZE = 50

CLASS_NAMES = ["Background", "Negative", "Positive", "Boundaries"]
INVERSE_CLASS_MAPPING = {
    0: (255, 255, 255),
    1: (112, 112, 225),
    2: (250, 62, 62),
    3: (0, 0, 0),
}
CLASS_MAPPING = {v: k for k, v in INVERSE_CLASS_MAPPING.items()}

KEYPOINT_TO_CLASS = {"negative": 1, "positive": 2}
JSON_CATEGORY_ID_TO_NAME = {0: "negative", 1: "positive"}
_FORMAT_A_CAT_ID_TO_NAME = {0: "positive", 1: "negative"}

MAX_PATCHES: int | None = None  # override via --max-patches


# HELPERS
def decode_mask_to_colors(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, color in INVERSE_CLASS_MAPPING.items():
        out[mask == cls_id] = color
    return out


def rgb_to_class_mask(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB QuPath prediction image to a class-index mask (uint8)."""
    class_mask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
    for color, class_id in CLASS_MAPPING.items():
        class_mask[np.all(rgb == color, axis=-1)] = class_id
    return class_mask


# Data loading
def load_slide_data(data_root: Path, max_patches: int | None = None) -> list[dict]:
    """Load patch data from test_data_with_tissue/annotations.json.

    Identical to unified_evaluation.load_slide_data -- reads the consolidated
    COCO-format annotations.json and resolves patch image + tissue mask paths.
    """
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

        all_data.append(
            {
                "patch_path": patch_path,
                "mask_path": mask_path,
                "patch_info": {"filename": patch_name, "keypoints": keypoints},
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


# Cancer mask
def load_gt_cancer_mask(mask_path: Path) -> np.ndarray:
    """Load GT tissue mask PNG and return a binary cancer-region map."""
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


# Metric helpers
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


def calculate_correlation_metrics(ki67_results: list[dict]) -> dict:
    """Compute Pearson r (+ R^2 and p-value) and ICC(2,1) for Ki-67 index,
    positive-cell count, and negative-cell count across all patches.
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


# QUPATH EVALUATION LOOP
def run_qupath_evaluation(
    data_list: list[dict],
    qupath_pred_dir: Path,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Match each test patch to its QuPath prediction by filename stem."""
    from PIL import Image

    qupath_lookup: dict[str, Path] = {f.stem: f for f in qupath_pred_dir.glob("*.png")}
    print(f"QuPath prediction files found: {len(qupath_lookup)}")

    all_coverage: list[dict] = []
    ki67_results: list[dict] = []
    samples: list[dict] = []
    matched = unmatched = 0

    print(f"\nRunning QuPath evaluation on {len(data_list)} patches...")

    for i, data in enumerate(data_list):
        stem = Path(data["patch_path"]).stem
        if stem not in qupath_lookup:
            unmatched += 1
            continue

        qp_bgr = cv2.imread(str(qupath_lookup[stem]))
        if qp_bgr is None:
            unmatched += 1
            continue
        pred_mask = rgb_to_class_mask(cv2.cvtColor(qp_bgr, cv2.COLOR_BGR2RGB))

        img_pil = (
            Image.open(str(data["patch_path"]))
            .convert("RGB")
            .resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR)
        )
        img_raw = np.array(img_pil, dtype=np.uint8)

        cancer_mask = load_gt_cancer_mask(data["mask_path"])
        filtered_kps, excluded_kps = filter_keypoints_by_cancer_mask(
            data["patch_info"]["keypoints"], cancer_mask
        )

        pred_mask[cancer_mask == 0] = 0

        pred_processed, pp_stats = apply_post_processing(pred_mask)

        cov = evaluate_patch_coverage(filtered_kps, pred_processed, excluded_kps)
        cov["patch_info"] = data["patch_info"]
        cov["post_processing"] = pp_stats
        all_coverage.append(cov)

        ki67 = evaluate_patch_ki67(filtered_kps, pred_processed)
        ki67["filename"] = data["patch_info"]["filename"]
        ki67_results.append(ki67)

        matched += 1

        entry = {
            "image": img_raw,
            "cancer_mask": cancer_mask,
            "pred_mask": pred_processed,
            "keypoints": filtered_kps,
            "ki67": ki67,
        }
        if len(samples) < 5:
            samples.append(entry)
        elif random.random() < 0.05:
            samples[random.randint(0, len(samples) - 1)] = entry

        if (i + 1) % 50 == 0 or (i + 1) == len(data_list):
            print(f"  Processed {i + 1}/{len(data_list)}  (matched={matched})...")

    print(f"\nMatched {matched} patches  |  Unmatched / missing: {unmatched}")
    return all_coverage, ki67_results, samples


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
        overlay = np.zeros_like(img, dtype=np.uint8)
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

        # Panel 3: QuPath prediction overlay + keypoints
        pred_rgb = decode_mask_to_colors(p_mask)
        panel3 = cv2.addWeighted(img, 0.6, pred_rgb, 0.4, 0)
        axes[i][2].imshow(panel3)
        for kp in kps:
            c = "white" if kp["label"] == "positive" else "cyan"
            axes[i][2].plot(kp["local_x"], kp["local_y"], "x", color=c, markersize=5)
        axes[i][2].axis("off")
        axes[i][2].set_title(
            f"QuPath Prediction  Pred={ki67['pred_index']:.2%}  Err={ki67['ki67_abs_error']:.3f}",
            fontweight="bold",
        )

    plt.tight_layout()
    out_path = output_dir / "qupath_visualization_3_panel.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Visualisation saved -> {out_path}")


# REPORT
def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _val(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}"


def generate_report(
    output_dir: Path,
    metrics: dict,
    ki67_metrics: dict,
    correlation: dict,
    num_patches_total: int,
    num_patches_matched: int,
) -> None:
    ov = metrics["overall"]
    report_path = output_dir / "qupath_evaluation_report.txt"

    with open(report_path, "w") as f:
        f.write("QUPATH NUCLEI SEGMENTATION EVALUATION REPORT\n")
        f.write("=" * 65 + "\n")
        f.write("Model:              QuPath\n")
        f.write(f"Prediction dir:     {QUPATH_PRED_DIR}\n")
        f.write("Cancer Region:      GT masks from test_data_with_tissue\n")
        f.write(f"Total Patches:      {num_patches_total}\n")
        f.write(f"Matched Patches:    {num_patches_matched}\n")
        f.write(
            f"Post-Processing:    boundary removal + small-object removal "
            f"(min_size={MIN_OBJECT_SIZE})\n"
        )
        f.write(f"Generated:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        f.write("\n--- 1. KI-67 INDEX ACCURACY ---\n")
        f.write(f"  Mean Absolute Error (Patch-level): {_val(ki67_metrics['mae'])}\n")
        f.write(
            f"  Global GT Ki-67 Index:             {_val(ki67_metrics['global_gt'])}\n"
        )
        f.write(
            f"  Global Pred Ki-67 Index:           {_val(ki67_metrics['global_pred'])}\n"
        )
        f.write(
            f"  Global Error:                      {_val(ki67_metrics['global_error'])}\n"
        )

        f.write("\n--- 2. KEYPOINT COVERAGE & VALIDITY ---\n")
        f.write("  OVERALL COVERAGE (Keypoint-wise):\n")
        f.write(
            f"    Keypoint Coverage Rate (Correctly predicted): "
            f"{_pct(ov.get('keypoint_coverage_rate', 0.0))}\n"
        )
        f.write(
            f"    Predicted as Background:                      "
            f"{_pct(ov.get('keypoint_background_rate', 0.0))}\n"
        )
        for cls in ["positive", "negative"]:
            kc = metrics["keypoint_coverage"][cls]
            mv = metrics["mask_validity"][cls]
            f.write(f"  {cls.upper()}:\n")
            f.write(f"    Coverage Rate:              {_pct(kc['coverage_rate'])}\n")
            f.write(f"    Mask Validity Rate (w/ KP): {_pct(mv['validity_rate'])}\n")
            f.write(
                f"    False Positive Rate (w/o):  {_pct(mv['false_positive_rate'])}\n"
            )

        f.write("\n--- 3. CORRELATION & AGREEMENT ---\n")
        f.write(
            "  ICC(2,1) -- Two-way mixed, absolute agreement (Shrout & Fleiss 1979):\n"
        )
        icc_ki = correlation["ki67_index_icc"]
        icc_pos = correlation["positive_count_icc"]
        icc_neg = correlation["negative_count_icc"]
        ci_ki_lo = correlation["ki67_index_icc_ci_low"]
        ci_ki_hi = correlation["ki67_index_icc_ci_high"]
        ci_pos_lo = correlation["positive_count_icc_ci_low"]
        ci_pos_hi = correlation["positive_count_icc_ci_high"]
        ci_neg_lo = correlation["negative_count_icc_ci_low"]
        ci_neg_hi = correlation["negative_count_icc_ci_high"]
        f.write(
            f"  Ki-67 Index  ICC={_val(icc_ki)}  95% CI=[{_val(ci_ki_lo)}, {_val(ci_ki_hi)}]\n"
        )
        f.write(
            f"  Positive     ICC={_val(icc_pos)}  95% CI=[{_val(ci_pos_lo)}, {_val(ci_pos_hi)}]\n"
        )
        f.write(
            f"  Negative     ICC={_val(icc_neg)}  95% CI=[{_val(ci_neg_lo)}, {_val(ci_neg_hi)}]\n"
        )
        f.write("  Pearson r (reference):\n")
        f.write(
            f"  Ki-67 Index  r={_val(correlation['ki67_index_pearson'])}  "
            f"R^2={_val(correlation['ki67_index_r2'])}  p={correlation['ki67_index_pval']:.2e}\n"
        )
        f.write(
            f"  Positive     r={_val(correlation['positive_count_pearson'])}  "
            f"R^2={_val(correlation['positive_count_r2'])}  p={correlation['positive_count_pval']:.2e}\n"
        )
        f.write(
            f"  Negative     r={_val(correlation['negative_count_pearson'])}  "
            f"R^2={_val(correlation['negative_count_r2'])}  p={correlation['negative_count_pval']:.2e}\n"
        )

        f.write("\n--- CANCER REGION FILTERING ---\n")
        f.write(
            f"  Total original keypoints:     {ov.get('total_original_keypoints', 0)}\n"
        )
        f.write(
            f"  Keypoints in cancer region:   {ov.get('total_evaluated_keypoints', 0)}\n"
        )
        f.write(
            f"  Cancer region rate:           "
            f"{_pct(ov.get('cancer_region_keypoint_rate', 0.0))}\n"
        )
        excl = ov.get("excluded_keypoints", {})
        f.write(
            f"  Excluded (pos / neg):         "
            f"pos={excl.get('positive', 0)}, neg={excl.get('negative', 0)}\n"
        )

    print(f"\nReport saved -> {report_path}")


def print_summary(
    metrics: dict,
    ki67_metrics: dict,
    correlation: dict,
    num_patches: int,
) -> None:
    ov = metrics["overall"]
    kc = metrics["keypoint_coverage"]
    mv = metrics["mask_validity"]
    bar = "=" * 65

    print(f"\n{bar}")
    print("  RESULTS: QuPath")
    print(f"  ({num_patches} matched patches)")
    print(bar)
    print("\n  --- 1. KI-67 INDEX ACCURACY ---")
    print(f"  MAE (Patch-level):                {_val(ki67_metrics['mae'])}")
    print(f"  Global GT Ki-67 Index:            {_val(ki67_metrics['global_gt'])}")
    print(f"  Global Pred Ki-67 Index:          {_val(ki67_metrics['global_pred'])}")
    print(f"  Global Error:                     {_val(ki67_metrics['global_error'])}")
    print("\n  --- 2. KEYPOINT COVERAGE & VALIDITY ---")
    print("  OVERALL COVERAGE (Keypoint-wise):")
    print(
        f"    Coverage Rate (Correct):        {_pct(ov.get('keypoint_coverage_rate', 0.0))}"
    )
    print(
        f"    Predicted as Background:        {_pct(ov.get('keypoint_background_rate', 0.0))}"
    )
    print("  POSITIVE:")
    print(
        f"    Coverage Rate:                  {_pct(kc['positive']['coverage_rate'])}"
    )
    print(
        f"    Mask Validity Rate (w/ KP):     {_pct(mv['positive']['validity_rate'])}"
    )
    print(
        f"    False Positive Rate (w/o KP):   {_pct(mv['positive']['false_positive_rate'])}"
    )
    print("  NEGATIVE:")
    print(
        f"    Coverage Rate:                  {_pct(kc['negative']['coverage_rate'])}"
    )
    print(
        f"    Mask Validity Rate (w/ KP):     {_pct(mv['negative']['validity_rate'])}"
    )
    print(
        f"    False Positive Rate (w/o KP):   {_pct(mv['negative']['false_positive_rate'])}"
    )
    print("\n  --- 3. CORRELATION & AGREEMENT ---")
    print("  ICC(2,1) -- absolute agreement:")
    print(
        f"    Ki-67 Index  ICC={_val(correlation['ki67_index_icc'])}  "
        f"95% CI=[{_val(correlation['ki67_index_icc_ci_low'])}, {_val(correlation['ki67_index_icc_ci_high'])}]"
    )
    print(
        f"    Positive     ICC={_val(correlation['positive_count_icc'])}  "
        f"95% CI=[{_val(correlation['positive_count_icc_ci_low'])}, {_val(correlation['positive_count_icc_ci_high'])}]"
    )
    print(
        f"    Negative     ICC={_val(correlation['negative_count_icc'])}  "
        f"95% CI=[{_val(correlation['negative_count_icc_ci_low'])}, {_val(correlation['negative_count_icc_ci_high'])}]"
    )
    print("  Pearson r (reference):")
    print(
        f"    Ki-67 Index  r={_val(correlation['ki67_index_pearson'])}  "
        f"R^2={_val(correlation['ki67_index_r2'])}  p={correlation['ki67_index_pval']:.2e}"
    )
    print(
        f"    Positive     r={_val(correlation['positive_count_pearson'])}  "
        f"R^2={_val(correlation['positive_count_r2'])}  p={correlation['positive_count_pval']:.2e}"
    )
    print(
        f"    Negative     r={_val(correlation['negative_count_pearson'])}  "
        f"R^2={_val(correlation['negative_count_r2'])}  p={correlation['negative_count_pval']:.2e}"
    )
    print(bar)


# JSON SERIALISER
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# MAIN
def main() -> None:
    parser = argparse.ArgumentParser(
        description="QuPath nuclei segmentation evaluation"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help=f"Test data root (default: {DATA_ROOT})",
    )
    parser.add_argument(
        "--qupath-pred-dir",
        type=Path,
        default=QUPATH_PRED_DIR,
        help="Flat directory of QuPath PNG predictions",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-patches",
        type=int,
        default=None,
        help="Cap number of patches for a quick test",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  QUPATH NUCLEI SEGMENTATION EVALUATION")
    print("=" * 70)

    data_list = load_slide_data(args.data_root, max_patches=args.max_patches)
    if not data_list:
        print("ERROR: No data found.")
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

    all_coverage, ki67_results, samples = run_qupath_evaluation(
        data_list, args.qupath_pred_dir
    )

    if not all_coverage:
        print("ERROR: No QuPath predictions matched.")
        return

    print("\nAggregating results...")
    agg = aggregate_results(all_coverage)
    metrics = calculate_metrics(agg)
    ki67_m = calculate_ki67_metrics(ki67_results)
    correlation = calculate_correlation_metrics(ki67_results)

    visualize_3_panel(samples, args.output_dir)

    generate_report(
        output_dir=args.output_dir,
        metrics=metrics,
        ki67_metrics=ki67_m,
        correlation=correlation,
        num_patches_total=len(data_list),
        num_patches_matched=len(all_coverage),
    )

    print_summary(metrics, ki67_m, correlation, len(all_coverage))

    full_output = {
        "model": "QuPath",
        "n_patches_total": len(data_list),
        "n_patches_matched": len(all_coverage),
        "metrics": metrics,
        "ki67_metrics": ki67_m,
        "correlation": correlation,
    }
    dump_path = args.output_dir / "qupath_full_metrics_dump.json"
    with open(dump_path, "w") as f:
        json.dump(full_output, f, indent=2, cls=NumpyEncoder)
    print(f"JSON dump saved -> {dump_path}")

    print("\n" + "=" * 70)
    print("  EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

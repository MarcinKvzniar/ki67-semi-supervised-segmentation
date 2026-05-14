"""Compute per-fold patch counts and nuclei class distribution (% of pixels) for the unet_torch_cv_v1 training run."""

from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

# Paths
BASE = Path("~/projects/ki-67").expanduser()
SILVER_MASK = BASE / "datasets/dataset_nuclei/training_0.9_filter_all/mask"
GOLD_MASK = BASE / "datasets/dataset_nuclei/training_annotated/mask"

CLASS_MAPPING = {
    (255, 255, 255): 0,  # Background
    (112, 112, 225): 1,  # Negative
    (250, 62, 62): 2,    # Positive
    (0, 0, 0): 3,        # Boundaries
}
CLASS_NAMES = ["Background", "Negative", "Positive", "Boundaries"]

# Exact fold splits
FOLDS = [
    {  # Fold 1
        "train": [
            "1",
            "3",
            "5",
            "6",
            "10",
            "11",
            "12",
            "13",
            "2",
            "8",
            "19095743-3c9c-4d2f-bb95-a09ccdbba298",
            "49209911-b4da-49b0-95f7-e87d6584c021",
            "b3cdae4a-ed6a-40e0-ae4c-2ccce04db861",
            "217361d9-3380-4172-be35-b590b5c5871f",
            "5bc3e12f-adcf-448e-b5a6-deefcf265013",
            "ce1b9041-284c-410a-8690-96c99512435d",
            "2f37bc1b-7fe8-4f80-a7b1-ee2d8668e3f2",
            "5f1931cd-ba90-43cc-9035-17990871ab81",
            "aef6ca29-a218-4459-9d82-5d9bec074928",
            "e5e70662-62f6-48e6-a37b-7a8907410243",
        ],
        "val": [
            "4",
            "7",
            "9",
            "963a1b43-d11d-47cf-b354-4ce44ffc1b4a",
            "adad0d5f-5554-4edb-8887-c5fff93bce9e",
        ],
    },
    {  # Fold 2
        "train": [
            "1",
            "3",
            "4",
            "5",
            "7",
            "9",
            "10",
            "12",
            "13",
            "8",
            "19095743-3c9c-4d2f-bb95-a09ccdbba298",
            "49209911-b4da-49b0-95f7-e87d6584c021",
            "963a1b43-d11d-47cf-b354-4ce44ffc1b4a",
            "b3cdae4a-ed6a-40e0-ae4c-2ccce04db861",
            "217361d9-3380-4172-be35-b590b5c5871f",
            "adad0d5f-5554-4edb-8887-c5fff93bce9e",
            "ce1b9041-284c-410a-8690-96c99512435d",
            "2f37bc1b-7fe8-4f80-a7b1-ee2d8668e3f2",
            "aef6ca29-a218-4459-9d82-5d9bec074928",
            "e5e70662-62f6-48e6-a37b-7a8907410243",
        ],
        "val": [
            "6",
            "11",
            "2",
            "5bc3e12f-adcf-448e-b5a6-deefcf265013",
            "5f1931cd-ba90-43cc-9035-17990871ab81",
        ],
    },
    {  # Fold 3
        "train": [
            "1",
            "3",
            "4",
            "6",
            "7",
            "9",
            "10",
            "11",
            "13",
            "2",
            "19095743-3c9c-4d2f-bb95-a09ccdbba298",
            "49209911-b4da-49b0-95f7-e87d6584c021",
            "963a1b43-d11d-47cf-b354-4ce44ffc1b4a",
            "b3cdae4a-ed6a-40e0-ae4c-2ccce04db861",
            "217361d9-3380-4172-be35-b590b5c5871f",
            "5bc3e12f-adcf-448e-b5a6-deefcf265013",
            "adad0d5f-5554-4edb-8887-c5fff93bce9e",
            "5f1931cd-ba90-43cc-9035-17990871ab81",
            "aef6ca29-a218-4459-9d82-5d9bec074928",
            "e5e70662-62f6-48e6-a37b-7a8907410243",
        ],
        "val": [
            "5",
            "12",
            "8",
            "ce1b9041-284c-410a-8690-96c99512435d",
            "2f37bc1b-7fe8-4f80-a7b1-ee2d8668e3f2",
        ],
    },
    {  # Fold 4
        "train": [
            "1",
            "4",
            "5",
            "6",
            "7",
            "9",
            "10",
            "11",
            "12",
            "2",
            "8",
            "19095743-3c9c-4d2f-bb95-a09ccdbba298",
            "49209911-b4da-49b0-95f7-e87d6584c021",
            "963a1b43-d11d-47cf-b354-4ce44ffc1b4a",
            "5bc3e12f-adcf-448e-b5a6-deefcf265013",
            "adad0d5f-5554-4edb-8887-c5fff93bce9e",
            "ce1b9041-284c-410a-8690-96c99512435d",
            "2f37bc1b-7fe8-4f80-a7b1-ee2d8668e3f2",
            "5f1931cd-ba90-43cc-9035-17990871ab81",
            "aef6ca29-a218-4459-9d82-5d9bec074928",
        ],
        "val": [
            "3",
            "13",
            "b3cdae4a-ed6a-40e0-ae4c-2ccce04db861",
            "217361d9-3380-4172-be35-b590b5c5871f",
            "e5e70662-62f6-48e6-a37b-7a8907410243",
        ],
    },
    {  # Fold 5
        "train": [
            "3",
            "4",
            "5",
            "6",
            "7",
            "9",
            "11",
            "12",
            "13",
            "2",
            "8",
            "963a1b43-d11d-47cf-b354-4ce44ffc1b4a",
            "b3cdae4a-ed6a-40e0-ae4c-2ccce04db861",
            "217361d9-3380-4172-be35-b590b5c5871f",
            "5bc3e12f-adcf-448e-b5a6-deefcf265013",
            "adad0d5f-5554-4edb-8887-c5fff93bce9e",
            "ce1b9041-284c-410a-8690-96c99512435d",
            "2f37bc1b-7fe8-4f80-a7b1-ee2d8668e3f2",
            "5f1931cd-ba90-43cc-9035-17990871ab81",
            "e5e70662-62f6-48e6-a37b-7a8907410243",
        ],
        "val": [
            "1",
            "10",
            "19095743-3c9c-4d2f-bb95-a09ccdbba298",
            "49209911-b4da-49b0-95f7-e87d6584c021",
            "aef6ca29-a218-4459-9d82-5d9bec074928",
        ],
    },
]


# Helpers
def get_mask_paths(mask_root: Path, case_list):
    paths = []
    for case_id in case_list:
        case_dir = mask_root / case_id
        if case_dir.exists():
            paths.extend(sorted(case_dir.glob("*_mask.png")))
    return paths


def pixel_counts(mask_paths):
    counts = np.zeros(4, dtype=np.int64)
    for p in mask_paths:
        img = np.array(Image.open(p).convert("RGB"))
        for color, cls_idx in CLASS_MAPPING.items():
            counts[cls_idx] += np.sum(np.all(img == color, axis=-1))
    return counts


def analyze_split(case_list, label):
    s_paths = get_mask_paths(SILVER_MASK, case_list)
    g_paths = get_mask_paths(GOLD_MASK, case_list)
    all_paths = s_paths + g_paths
    n_silver = len(s_paths)
    n_gold = len(g_paths)
    n_patches = len(all_paths)
    counts = pixel_counts(tqdm(all_paths, desc=f"  {label}", leave=False))
    total = counts.sum()
    pct = counts / total * 100 if total > 0 else counts
    silver_pct = n_silver / n_patches * 100 if n_patches > 0 else 0.0
    gold_pct = n_gold / n_patches * 100 if n_patches > 0 else 0.0
    return n_patches, n_silver, n_gold, silver_pct, gold_pct, counts, pct


# Main
all_results = []

for fold_idx, fold in enumerate(FOLDS, 1):
    print(f"\nFold {fold_idx}:")
    for split_name in ("train", "val"):
        n, n_s, n_g, s_pct, g_pct, counts, pct = analyze_split(
            fold[split_name], f"Fold {fold_idx} {split_name}"
        )
        all_results.append((fold_idx, split_name, n, n_s, n_g, s_pct, g_pct, pct))
        print(
            f"  {split_name:<5}  patches={n:>5}  "
            f"Silver={n_s:>4} ({s_pct:4.1f}%)  Gold={n_g:>3} ({g_pct:4.1f}%)  |  "
            f"BG={pct[0]:5.1f}%  Neg={pct[1]:5.1f}%  Pos={pct[2]:5.1f}%  Bnd={pct[3]:5.1f}%"
        )

# Summary table
print(f"\n{'=' * 110}")
print("SUMMARY TABLE")
print(f"{'=' * 110}")
header = (
    f"{'Fold':<6} {'Set':<6} {'Patches':>8}  "
    f"{'Silver':>8} {'Silver%':>8}  {'Gold':>6} {'Gold%':>7}  "
    f"{'BG%':>7} {'Neg%':>8} {'Pos%':>8} {'Bnd%':>8}"
)
print(header)
print("-" * 110)
for fold_idx, split_name, n, n_s, n_g, s_pct, g_pct, pct in all_results:
    print(
        f"  {fold_idx:<4} {split_name:<6} {n:>8}  "
        f"{n_s:>8} {s_pct:>7.1f}%  {n_g:>6} {g_pct:>6.1f}%  "
        f"{pct[0]:>7.1f} {pct[1]:>8.1f} {pct[2]:>8.1f} {pct[3]:>8.1f}"
    )
print(f"{'=' * 110}\n")

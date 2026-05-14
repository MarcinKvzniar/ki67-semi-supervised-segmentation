"""Compute per-fold patch counts and tissue class distribution (% of pixels)."""

from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

# Paths
BASE = Path("~/projects/ki-67").expanduser()
SILVER_MASK = BASE / "datasets/dataset_area/ds_3_classes_0.9_filter/mask"
GOLD_MASK = BASE / "datasets/dataset_area/ds_3_classes_finetune/mask"

CLASS_MAPPING = {
    (0, 0, 0): 0,      # Background
    (245, 66, 66): 1,  # Cancer
    (66, 135, 245): 2, # Other
}
CLASS_NAMES = ["Background", "Cancer", "Other"]

# Exact fold splits from run_log
FOLDS = [
    {  # Fold 1
        "train": [
            "4",
            "3",
            "5",
            "6",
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
            "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_1",
            "1459e718-0e93-4c77-a805-ca39145a5afa_0",
            "1459e718-0e93-4c77-a805-ca39145a5afa_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_2",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_3",
            "be28ff4a-39d6-4251-8923-8c11f30b419b_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_1",
            "ce461028-cd14-4a27-88fa-17de478e6f59_8",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_0",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_1",
            "63c5b247-cd35-486a-9c18-a6d188b80378_1",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_1",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_3",
            "e2b10816-15b2-4379-8069-cf8e7609f5dd_0",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_1",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_2",
        ],
        "val": [
            "1",
            "7",
            "13",
            "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_0",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_0",
            "63c5b247-cd35-486a-9c18-a6d188b80378_0",
            "63c5b247-cd35-486a-9c18-a6d188b80378_2",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_2",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_0",
        ],
    },
    {  # Fold 2
        "train": [
            "4",
            "3",
            "1",
            "5",
            "7",
            "13",
            "9",
            "11",
            "12",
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
            "27803a76-3bdb-450b-9db6-93f0ab617c36_2",
            "be28ff4a-39d6-4251-8923-8c11f30b419b_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_1",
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
        ],
        "val": [
            "6",
            "10",
            "2",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_3",
            "ce461028-cd14-4a27-88fa-17de478e6f59_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_8",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_2",
        ],
    },
    {  # Fold 3
        "train": [
            "4",
            "3",
            "1",
            "6",
            "7",
            "13",
            "9",
            "10",
            "12",
            "2",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_0",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_1",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_3",
            "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_0",
            "1459e718-0e93-4c77-a805-ca39145a5afa_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_0",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_2",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_3",
            "ce461028-cd14-4a27-88fa-17de478e6f59_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_1",
            "ce461028-cd14-4a27-88fa-17de478e6f59_8",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_0",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_1",
            "63c5b247-cd35-486a-9c18-a6d188b80378_0",
            "63c5b247-cd35-486a-9c18-a6d188b80378_1",
            "63c5b247-cd35-486a-9c18-a6d188b80378_2",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_2",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_3",
            "e2b10816-15b2-4379-8069-cf8e7609f5dd_0",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_0",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_1",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_2",
        ],
        "val": [
            "5",
            "11",
            "8",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_2",
            "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_1",
            "1459e718-0e93-4c77-a805-ca39145a5afa_0",
            "be28ff4a-39d6-4251-8923-8c11f30b419b_0",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_1",
        ],
    },
    {  # Fold 4
        "train": [
            "4",
            "1",
            "5",
            "6",
            "7",
            "13",
            "9",
            "10",
            "11",
            "2",
            "8",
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
            "ce461028-cd14-4a27-88fa-17de478e6f59_8",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_1",
            "63c5b247-cd35-486a-9c18-a6d188b80378_0",
            "63c5b247-cd35-486a-9c18-a6d188b80378_1",
            "63c5b247-cd35-486a-9c18-a6d188b80378_2",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_1",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_2",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_0",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_1",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_2",
        ],
        "val": [
            "3",
            "12",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_0",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_1",
            "ce461028-cd14-4a27-88fa-17de478e6f59_1",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_0",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_3",
            "e2b10816-15b2-4379-8069-cf8e7609f5dd_0",
        ],
    },
    {  # Fold 5
        "train": [
            "3",
            "1",
            "5",
            "6",
            "7",
            "13",
            "10",
            "11",
            "12",
            "2",
            "8",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_0",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_1",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_2",
            "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_0",
            "0fc625c0-bb5b-46e5-a28c-1b23a4549a95_1",
            "1459e718-0e93-4c77-a805-ca39145a5afa_0",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_0",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_3",
            "be28ff4a-39d6-4251-8923-8c11f30b419b_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_0",
            "ce461028-cd14-4a27-88fa-17de478e6f59_1",
            "ce461028-cd14-4a27-88fa-17de478e6f59_8",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_0",
            "63c5b247-cd35-486a-9c18-a6d188b80378_0",
            "63c5b247-cd35-486a-9c18-a6d188b80378_2",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_1",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_2",
            "84d6c6b5-068c-4dcd-936b-ac4c4731375b_3",
            "e2b10816-15b2-4379-8069-cf8e7609f5dd_0",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_0",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_2",
        ],
        "val": [
            "4",
            "9",
            "0965acd1-3795-4a2e-9cf9-f76093e487e4_3",
            "1459e718-0e93-4c77-a805-ca39145a5afa_1",
            "27803a76-3bdb-450b-9db6-93f0ab617c36_2",
            "d20486c4-ae32-4633-ac24-653c2e377ac4_1",
            "63c5b247-cd35-486a-9c18-a6d188b80378_1",
            "fdd5ab4b-fca7-4a4a-8bbd-89cf33d52949_1",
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
    """Return total pixel counts per class across all masks."""
    counts = np.zeros(3, dtype=np.int64)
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
            f"BG={pct[0]:5.1f}%  Cancer={pct[1]:5.1f}%  Other={pct[2]:5.1f}%"
        )

# Summary table
print(f"\n{'=' * 96}")
print("SUMMARY TABLE")
print(f"{'=' * 96}")
header = (
    f"{'Fold':<6} {'Set':<6} {'Patches':>8}  "
    f"{'Silver':>8} {'Silver%':>8}  {'Gold':>6} {'Gold%':>7}  "
    f"{'BG%':>7} {'Cancer%':>8} {'Other%':>8}"
)
print(header)
print("-" * 96)
for fold_idx, split_name, n, n_s, n_g, s_pct, g_pct, pct in all_results:
    print(
        f"  {fold_idx:<4} {split_name:<6} {n:>8}  "
        f"{n_s:>8} {s_pct:>7.1f}%  {n_g:>6} {g_pct:>6.1f}%  "
        f"{pct[0]:>7.1f} {pct[1]:>8.1f} {pct[2]:>8.1f}"
    )
print(f"{'=' * 96}\n")

"""
Dataset Audit & Manifest Builder for mmld_dataset.

Audits train/val/test splits without loading full 3D voxel arrays into RAM,
verifies triplet integrity (*_volume.nrrd, *_label.npy, *_spacing.npy),
inspects sentinel values for missing landmarks, and exports
manifest.json and manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import nrrd
import numpy as np

ORIG_SPLITS = ("train", "val", "test")
EXPECTED_NUM_LANDMARKS = 14


def discover_samples(split_dir: Path) -> list[dict[str, Any]]:
    """
    Match triplets by stripping '_volume.nrrd' so mixed prefixes
    like '0001' and '1_new' are handled uniformly.
    """
    volume_files = sorted(split_dir.glob("*_volume.nrrd"))
    samples: list[dict[str, Any]] = []

    for vol_path in volume_files:
        stem = vol_path.name[: -len("_volume.nrrd")]
        label_path = split_dir / f"{stem}_label.npy"
        spacing_path = split_dir / f"{stem}_spacing.npy"

        samples.append(
            {
                "sample_id": stem,
                "volume_path": vol_path,
                "label_path": label_path,
                "spacing_path": spacing_path,
                "has_label": label_path.is_file(),
                "has_spacing": spacing_path.is_file(),
            }
        )
    return samples


def inspect_sample(
        rec: dict[str, Any],
        split: str,
        dataset_root: Path
) -> tuple[dict[str, Any] | None, list[str]]:
    """
    Validate one sample triplet and extract metadata + validity mask.
    """
    errors: list[str] = []
    sid = rec["sample_id"]

    if not rec["has_label"]:
        errors.append(f"[{split}/{sid}] Missing label file: {rec['label_path'].name}")
    if not rec["has_spacing"]:
        errors.append(f"[{split}/{sid}] Missing spacing file: {rec['spacing_path'].name}")
    if errors:
        return None, errors

    # 1. Read NRRD header only (fast, zero full-volume disk read)
    try:
        header = nrrd.read_header(str(rec["volume_path"]))
        vol_shape = tuple(int(x) for x in header["sizes"])
        vol_dtype = str(header.get("type", "unknown"))
    except Exception as exc:
        return None, [f"[{split}/{sid}] Failed reading NRRD header: {exc}"]

    if len(vol_shape) != 3:
        errors.append(f"[{split}/{sid}] Expected 3D volume, got shape {vol_shape}")

    # 2. Load label and spacing arrays
    try:
        labels = np.load(rec["label_path"])
        spacing = np.load(rec["spacing_path"])
    except Exception as exc:
        return None, [f"[{split}/{sid}] Failed loading .npy files: {exc}"]

    if labels.shape != (EXPECTED_NUM_LANDMARKS, 3):
        errors.append(
            f"[{split}/{sid}] Expected label shape ({EXPECTED_NUM_LANDMARKS}, 3), got {labels.shape}"
        )
    if spacing.shape != (3,):
        errors.append(f"[{split}/{sid}] Expected spacing shape (3,), got {spacing.shape}")

    if errors:
        return None, errors

    labels_f64 = labels.astype(np.float64)
    spacing_f64 = spacing.astype(np.float64)

    # 3. Check validity: finite and within [0, dim - 1] along all 3 axes
    shape_arr = np.array(vol_shape, dtype=np.float64)
    is_finite = np.isfinite(labels_f64).all(axis=1)
    in_lower = (labels_f64 >= 0.0).all(axis=1)
    in_upper = (labels_f64 < shape_arr[None, :]).all(axis=1)
    valid_mask = (is_finite & in_lower & in_upper).tolist()

    # Collect raw invalid sentinel rows for empirical inspection
    invalid_entries = []
    for lm_idx, is_valid in enumerate(valid_mask):
        if not is_valid:
            invalid_entries.append(
                {
                    "landmark_idx": lm_idx,
                    "raw_coord": [round(float(v), 4) for v in labels_f64[lm_idx]],
                }
            )

    entry = {
        "split": split,
        "sample_id": sid,
        "prefix_style": "new_suffix" if "_new" in sid else "standard",
        "volume_relpath": str(rec["volume_path"].relative_to(dataset_root)),
        "label_relpath": str(rec["label_path"].relative_to(dataset_root)),
        "spacing_relpath": str(rec["spacing_path"].relative_to(dataset_root)),
        "volume_shape": list(vol_shape),
        "volume_dtype": vol_dtype,
        "label_dtype": str(labels.dtype),
        "spacing_mm": [round(float(s), 6) for s in spacing_f64],
        "physical_size_mm": [
            round(float(vol_shape[i] * spacing_f64[i]), 3) for i in range(3)
        ],
        "num_valid_landmarks": int(sum(valid_mask)),
        "valid_mask": valid_mask,
        "invalid_landmarks": invalid_entries,
    }
    return entry, []


def assign_whole_skull_splits(
        entries: list[dict[str, Any]],
        val_size: int = 50,
        test_size: int = 100,
        seed: int = 42
):
    """
    Re-partitions the 558 whole-skull (512, 512, 256) scans into clean
    train / val / test splits stratified by (prefix_style, has_all_14_landmarks),
    while tagging the 100 pre-cropped (128, 128, 64) scans as 'test_cropped_ood'.
    """
    rng = np.random.default_rng(seed)

    whole_skull = []
    for e in entries:
        e["orig_split"] = e["split"]
        if tuple(e["volume_shape"]) != (512, 512, 256):
            e["split"] = "test_cropped_ood"
        else:
            whole_skull.append(e)

    # Stratify by (prefix_style, complete_14_landmarks) so train/val/test match
    strata: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for e in whole_skull:
        key = (e["prefix_style"], e["num_valid_landmarks"] == EXPECTED_NUM_LANDMARKS)
        strata[key].append(e)

    total_ws = len(whole_skull)
    train_items, val_items, test_items = [], [], []

    for key in sorted(strata.keys()):
        group = strata[key]
        perm = rng.permutation(len(group))
        shuffled = [group[i] for i in perm]

        n_val = round(len(shuffled) * (val_size / total_ws))
        n_test = round(len(shuffled) * (test_size / total_ws))

        val_items.extend(shuffled[:n_val])
        test_items.extend(shuffled[n_val: n_val + n_test])
        train_items.extend(shuffled[n_val + n_test:])

    for e in train_items:
        e["split"] = "train"
    for e in val_items:
        e["split"] = "val"
    for e in test_items:
        e["split"] = "test"


def run_audit(dataset_root: Path, output_dir: Path):
    if dataset_root is None or not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    all_entries: list[dict[str, Any]] = []
    all_errors: list[str] = []

    # Summary trackers
    split_counts: dict[str, int] = {}
    shape_counter: Counter[tuple[int, ...]] = Counter()
    vol_dtype_counter: Counter[str] = Counter()
    lbl_dtype_counter: Counter[str] = Counter()
    prefix_counter: Counter[str] = Counter()
    missing_by_landmark: Counter[int] = Counter()
    sentinel_counter: Counter[tuple[float, ...]] = Counter()
    valid_count_hist: Counter[int] = Counter()
    spacings_list: list[list[float]] = []

    for split in ORIG_SPLITS:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            all_errors.append(f"Missing split directory: {split_dir}")
            continue

        raw_samples = discover_samples(split_dir)
        split_counts[split] = len(raw_samples)

        # Check for orphan .npy files without matching _volume.nrrd
        vol_stems = {s["sample_id"] for s in raw_samples}
        for npy_file in sorted(split_dir.glob("*.npy")):
            if npy_file.name.endswith("_label.npy"):
                s_id = npy_file.name[: -len("_label.npy")]
            elif npy_file.name.endswith("_spacing.npy"):
                s_id = npy_file.name[: -len("_spacing.npy")]
            else:
                all_errors.append(f"[{split}] Unexpected .npy file: {npy_file.name}")
                continue
            if s_id not in vol_stems:
                all_errors.append(f"[{split}] Orphan file without volume: {npy_file.name}")

        for rec in raw_samples:
            entry, errs = inspect_sample(rec, split, dataset_root)
            all_errors.extend(errs)
            if entry is None:
                continue

            all_entries.append(entry)
            shape_counter[tuple(entry["volume_shape"])] += 1
            vol_dtype_counter[entry["volume_dtype"]] += 1
            lbl_dtype_counter[entry["label_dtype"]] += 1
            prefix_counter[entry["prefix_style"]] += 1
            valid_count_hist[entry["num_valid_landmarks"]] += 1
            spacings_list.append(entry["spacing_mm"])

            for inv in entry["invalid_landmarks"]:
                missing_by_landmark[inv["landmark_idx"]] += 1
                sentinel_counter[tuple(inv["raw_coord"])] += 1

    # Compute spacing statistics
    spacings_arr = np.array(spacings_list, dtype=np.float64) if spacings_list else np.zeros((0, 3))

    # Print structured audit report
    print("=" * 72)
    print(f"MMLD DATASET AUDIT REPORT — {dataset_root}")
    print("=" * 72)
    print(f"Split counts       : {split_counts} (Total valid triplets: {len(all_entries)})")
    print(f"Prefix styles      : {dict(prefix_counter)}")
    print(f"Volume dtypes      : {dict(vol_dtype_counter)}")
    print(f"Label dtypes       : {dict(lbl_dtype_counter)}")
    print(f"Integrity errors   : {len(all_errors)}")
    if all_errors:
        for err in all_errors[:20]:
            print(f"  ! {err}")
        if len(all_errors) > 20:
            print(f"  ... ({len(all_errors) - 20} more errors)")

    print("\n--- Volume Shapes (top 10) ---")
    for shp, cnt in shape_counter.most_common(10):
        print(f"  {shp}: {cnt} scans")

    if len(spacings_arr) > 0:
        print("\n--- Voxel Spacing Summary (mm) ---")
        print(f"  Min    : {np.round(spacings_arr.min(axis=0), 4).tolist()}")
        print(f"  Median : {np.round(np.median(spacings_arr, axis=0), 4).tolist()}")
        print(f"  Max    : {np.round(spacings_arr.max(axis=0), 4).tolist()}")

    print("\n--- Valid Landmark Count Distribution (out of 14) ---")
    for k in sorted(valid_count_hist.keys(), reverse=True):
        print(f"  {k:2d}/14 valid landmarks : {valid_count_hist[k]} scans")

    print("\n--- Missing Landmarks by Index (0..13) ---")
    if missing_by_landmark:
        for idx in range(EXPECTED_NUM_LANDMARKS):
            cnt = missing_by_landmark.get(idx, 0)
            if cnt > 0:
                print(f"  Landmark {idx:2d} : missing in {cnt} scans")
    else:
        print("  None (all 14 landmarks in bounds across all scans)")

    print("\n--- Top Observed Sentinel / Out-of-Bounds Coordinates ---")
    if sentinel_counter:
        for coord, cnt in sentinel_counter.most_common(15):
            print(f"  {coord} : {cnt} occurrences")
    else:
        print("  None")

    # Reassign splits
    assign_whole_skull_splits(all_entries)

    # Export manifest.json
    manifest_json_path = output_dir / "manifest.json"
    manifest_payload = {
        "dataset_root": str(dataset_root),
        "total_scans": len(all_entries),
        "split_counts": dict(Counter(e["split"] for e in all_entries)),
        "expected_num_landmarks": EXPECTED_NUM_LANDMARKS,
        "samples": all_entries,
    }
    with open(manifest_json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2)

    # Export manifest.csv (flat tabular view for quick inspection)
    manifest_csv_path = output_dir / "manifest.csv"
    csv_fields = [
        "split",
        "orig_split",
        "sample_id",
        "prefix_style",
        "volume_relpath",
        "label_relpath",
        "spacing_relpath",
        "shape_x",
        "shape_y",
        "shape_z",
        "spacing_x",
        "spacing_y",
        "spacing_z",
        "num_valid_landmarks",
        "valid_mask_str",
    ]
    with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for e in all_entries:
            writer.writerow(
                {
                    "split": e["split"],
                    "orig_split": e["orig_split"],
                    "sample_id": e["sample_id"],
                    "prefix_style": e["prefix_style"],
                    "volume_relpath": e["volume_relpath"],
                    "label_relpath": e["label_relpath"],
                    "spacing_relpath": e["spacing_relpath"],
                    "shape_x": e["volume_shape"][0],
                    "shape_y": e["volume_shape"][1],
                    "shape_z": e["volume_shape"][2],
                    "spacing_x": e["spacing_mm"][0],
                    "spacing_y": e["spacing_mm"][1],
                    "spacing_z": e["spacing_mm"][2],
                    "num_valid_landmarks": e["num_valid_landmarks"],
                    "valid_mask_str": "".join("1" if v else "0" for v in e["valid_mask"]),
                }
            )

    print("\n" + "=" * 72)
    print(f"Saved JSON manifest -> {manifest_json_path}")
    print(f"Saved CSV manifest  -> {manifest_csv_path}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Audit mmld_dataset and build manifests.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Path to mmld_dataset root containing train/, val/, test/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data_manifests"),
        help="Directory to write manifest.json and manifest.csv",
    )
    args = parser.parse_args()

    run_audit(args.dataset_root, args.output_dir)


if __name__ == "__main__":
    main()

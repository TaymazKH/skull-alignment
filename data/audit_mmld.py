"""
Dataset Audit & Manifest Builder for mmld_dataset.

Audits train/val/test splits without loading full 3D voxel arrays into RAM,
verifies triplet integrity (*_volume.nrrd, *_label.npy, *_spacing.npy),
inspects sentinel values for missing landmarks, detects coarse anatomical
orientation (perm/flip) from landmarks, and exports manifest.json and manifest.csv.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import nrrd
import numpy as np

ORIG_SPLITS = ("train", "val", "test")
EXPECTED_NUM_LANDMARKS = 14

# MMLD landmark index groups (0..6 = Left mandible, 7..13 = Right mandible)
LEFT_IDXS = [0, 1, 2, 3, 4, 5, 6]
RIGHT_IDXS = [7, 8, 9, 10, 11, 12, 13]
CUSPID_IDXS = [0, 7]
MOLAR2_IDXS = [1, 2, 3, 8, 9, 10]
MOLAR3_IDXS = [4, 5, 6, 11, 12, 13]
CROWN_IDXS = [1, 4, 8, 11]
ROOT_IDXS = [2, 3, 5, 6, 9, 10, 12, 13]


def _mean_valid(pts_mm: np.ndarray, mask: np.ndarray, idxs: list[int]) -> np.ndarray | None:
    sel = [i for i in idxs if mask[i]]
    if not sel:
        return None
    return pts_mm[sel].mean(axis=0)


def _axis_code_from_vectors(v_lr: np.ndarray, v_pa: np.ndarray, v_is: np.ndarray) -> tuple[str, list[int], list[int]]:
    """
    Map anatomical direction vectors (Left->Right, Post->Ant, Inf->Sup)
    to the dominant 3D volume axes and signs.
    Returns (code, perm_to_target_basis, signs) where signs are +1/-1.
    """
    # Standard target axis meaning for LPS:
    #   axis 0 (+): Left (so L->R points toward -axis0 => target sign = -1)
    #   axis 1 (+): Posterior (so P->A points toward -axis1 => target sign = -1)
    #   axis 2 (+): Superior (so I->S points toward +axis2 => target sign = +1)
    vecs = [v_lr, v_pa, v_is]
    used: set[int] = set()
    chosen_axes: list[int] = []
    chosen_signs: list[int] = []

    for v in vecs:
        order = np.argsort(np.abs(v))[::-1]
        ax = int(next(a for a in order if int(a) not in used))
        used.add(ax)
        chosen_axes.append(ax)
        chosen_signs.append(1 if v[ax] >= 0 else -1)

    # Human-readable tag for what +axis0, +axis1, +axis2 point toward
    pos_labels = {
        0: ("L", "R"),  # v_lr points L->R: if +v_lr aligns with +ax, then +ax is R
        1: ("P", "A"),  # v_pa points P->A: if +v_pa aligns with +ax, then +ax is A
        2: ("I", "S"),  # v_is points I->S: if +v_is aligns with +ax, then +ax is S
    }
    axis_letters = ["?", "?", "?"]
    for vec_idx, (ax, sgn) in enumerate(zip(chosen_axes, chosen_signs)):
        neg_lbl, pos_lbl = pos_labels[vec_idx]
        axis_letters[ax] = pos_lbl if sgn > 0 else neg_lbl

    return "".join(axis_letters), chosen_axes, chosen_signs


def detect_orientation(
        labels_f64: np.ndarray,
        spacing_f64: np.ndarray,
        valid_mask: list[bool],
        target_code: str = "LPS",
) -> dict[str, Any]:
    """
    Detect coarse 90/180-degree anatomical orientation from the 14 mandibular landmarks
    and compute the lossless (canon_perm, canon_flip) mapping to target_code (e.g. 'LPS').
    """
    mask = np.asarray(valid_mask, dtype=bool)
    pts_mm = labels_f64 * spacing_f64[None, :]

    left_m = _mean_valid(pts_mm, mask, LEFT_IDXS)
    right_m = _mean_valid(pts_mm, mask, RIGHT_IDXS)
    cusp_m = _mean_valid(pts_mm, mask, CUSPID_IDXS)
    post_m = _mean_valid(pts_mm, mask, MOLAR3_IDXS)
    if post_m is None:
        post_m = _mean_valid(pts_mm, mask, MOLAR2_IDXS)
    crown_m = _mean_valid(pts_mm, mask, CROWN_IDXS)
    root_m = _mean_valid(pts_mm, mask, ROOT_IDXS)

    # Default identity if a scan lacks enough landmarks to estimate axes
    if left_m is None or right_m is None or cusp_m is None or post_m is None:
        return {
            "raw_orientation": "UNK",
            "canon_perm": [0, 1, 2],
            "canon_flip": [False, False, False],
            "canon_det": 1,
        }

    v_lr = right_m - left_m
    v_pa = cusp_m - post_m
    if crown_m is not None and root_m is not None:
        v_is = crown_m - root_m
    else:
        # Cross-product fallback (right-handed anatomical triad)
        v_is = np.cross(v_lr, v_pa)

    raw_code, chosen_axes, chosen_signs = _axis_code_from_vectors(v_lr, v_pa, v_is)

    # Desired sign of (v_lr, v_pa, v_is) along each canonical target axis
    # For LPS: axis 0 is L (-v_lr), axis 1 is P (-v_pa), axis 2 is S (+v_is)
    # For RAS: axis 0 is R (+v_lr), axis 1 is A (+v_pa), axis 2 is S (+v_is)
    target_map = {
        "L": (0, -1), "R": (0, +1),
        "P": (1, -1), "A": (1, +1),
        "I": (2, -1), "S": (2, +1),
    }

    canon_perm = [0, 1, 2]
    canon_flip = [False, False, False]

    for target_ax, letter in enumerate(target_code.upper()):
        vec_idx, desired_sgn = target_map[letter]
        raw_ax = chosen_axes[vec_idx]
        raw_sgn = chosen_signs[vec_idx]
        canon_perm[target_ax] = int(raw_ax)
        canon_flip[target_ax] = bool(raw_sgn != desired_sgn)

    # Build the 3x3 signed permutation matrix to check proper rotation (det == +1)
    M = np.zeros((3, 3), dtype=np.int64)
    for out_ax, (in_ax, do_flip) in enumerate(zip(canon_perm, canon_flip)):
        M[out_ax, in_ax] = -1 if do_flip else 1
    canon_det = int(round(np.linalg.det(M)))

    return {
        "raw_orientation": raw_code,
        "canon_perm": canon_perm,
        "canon_flip": canon_flip,
        "canon_det": canon_det,
    }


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
        dataset_root: Path,
        target_code: str = "LPS",
) -> tuple[dict[str, Any] | None, list[str]]:
    """
    Validate one sample triplet and extract metadata + validity mask + orientation.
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

    # 4. Detect coarse anatomical orientation
    orient_info = detect_orientation(labels_f64, spacing_f64, valid_mask, target_code=target_code)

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
        **orient_info,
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


def run_audit(dataset_root: Path, output_dir: Path, target_code: str = "LPS"):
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
    orient_counter: Counter[str] = Counter()
    det_counter: Counter[int] = Counter()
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
            entry, errs = inspect_sample(rec, split, dataset_root, target_code=target_code)
            all_errors.extend(errs)
            if entry is None:
                continue

            all_entries.append(entry)
            shape_counter[tuple(entry["volume_shape"])] += 1
            vol_dtype_counter[entry["volume_dtype"]] += 1
            lbl_dtype_counter[entry["label_dtype"]] += 1
            prefix_counter[entry["prefix_style"]] += 1
            orient_counter[entry["raw_orientation"]] += 1
            det_counter[entry["canon_det"]] += 1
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
    print(f"Target orientation : {target_code}")
    print(f"Raw orientations   : {dict(orient_counter.most_common())}")
    print(f"Transform det      : {dict(det_counter)}")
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
        "target_orientation": target_code,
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
        "raw_orientation",
        "canon_perm",
        "canon_flip",
        "canon_det",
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
                    "raw_orientation": e["raw_orientation"],
                    "canon_perm": json.dumps(e["canon_perm"]),
                    "canon_flip": json.dumps(e["canon_flip"]),
                    "canon_det": e["canon_det"],
                    "num_valid_landmarks": e["num_valid_landmarks"],
                    "valid_mask_str": "".join("1" if v else "0" for v in e["valid_mask"]),
                }
            )

    print("\n" + "=" * 72)
    print(f"Saved JSON manifest -> {manifest_json_path}")
    print(f"Saved CSV manifest  -> {manifest_csv_path}")
    print("=" * 72)


if __name__ == "__main__":
    import argparse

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
    parser.add_argument(
        "--target-code",
        type=str,
        default="LPS",
        help="Target canonical orientation code (e.g., LPS or RAS).",
    )
    args = parser.parse_args()

    run_audit(args.dataset_root, args.output_dir, target_code=args.target_code)

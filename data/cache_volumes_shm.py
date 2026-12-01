"""
Decompresses MMLD whole-skull .nrrd volumes once into /dev/shm (RAM disk)
as uncompressed uint8 .npy files for near-instant memory-mapped loading.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import nrrd
import numpy as np


def _convert_one(
        rec: dict,
        dataset_root: Path,
        cache_dir: Path,
) -> tuple[str, bool]:
    out_path = cache_dir / f"{rec['split']}_{rec['sample_id']}.npy"
    if out_path.is_file():
        return rec["sample_id"], False

    vol, _ = nrrd.read(str(dataset_root / rec["volume_relpath"]))
    np.save(out_path, np.ascontiguousarray(vol, dtype=np.uint8))
    return rec["sample_id"], True


def main():
    p = argparse.ArgumentParser(description="Cache uncompressed uint8 volumes to /dev/shm.")
    p.add_argument("--manifest", type=Path, default=Path("./data_manifests/manifest.json"))
    p.add_argument("--cache-dir", type=Path, default=Path("/dev/shm/mmld_cache"))
    p.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to cache (train+val ~= 30.7 GB, train+val+test ~= 37.4 GB)",
    )
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    dataset_root = Path(manifest["dataset_root"])
    samples = [s for s in manifest["samples"] if s["split"] in set(args.splits)]

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Caching {len(samples)} volumes to {args.cache_dir} using {args.workers} workers...")

    written = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_convert_one, rec, dataset_root, args.cache_dir) for rec in samples]
        for idx, fut in enumerate(as_completed(futures), start=1):
            _, did_write = fut.result()
            if did_write:
                written += 1
            if idx % 100 == 0 or idx == len(samples):
                print(f"  Progress: {idx}/{len(samples)} (newly written: {written})")

    print("RAM cache ready.")


if __name__ == "__main__":
    main()

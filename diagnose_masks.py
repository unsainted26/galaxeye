"""
diagnose_masks.py — Inspect raw mask values in your dataset.

Run this BEFORE training to understand what values are actually
stored in your target/ mask files.

Usage:
    python diagnose_masks.py --data_root ./dataset
"""

import argparse
import os
import numpy as np
from PIL import Image
from collections import Counter


def inspect_masks(data_root, n_per_split=10):
    for split in ["train", "val", "test"]:
        target_dir = os.path.join(data_root, split, "target")
        if not os.path.isdir(target_dir):
            print(f"[{split}] target/ folder not found at {target_dir}")
            continue

        exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
        files = sorted(
            f for f in os.listdir(target_dir)
            if os.path.splitext(f)[1].lower() in exts
        )

        if not files:
            print(f"[{split}] No mask files found!")
            continue

        print(f"\n{'='*55}")
        print(f"[{split.upper()}]  {len(files)} mask files found")
        print(f"{'='*55}")

        global_counter = Counter()

        for fname in files[:n_per_split]:
            path = os.path.join(target_dir, fname)
            img  = Image.open(path)
            arr  = np.array(img)

            local_vals = Counter(arr.flatten().tolist())
            global_counter.update(local_vals)

            print(f"  {fname}")
            print(f"    shape   : {arr.shape}")
            print(f"    dtype   : {arr.dtype}")
            print(f"    min/max : {arr.min()} / {arr.max()}")
            print(f"    unique values + counts: {dict(sorted(local_vals.items()))}")
            print()

        print(f"  --- Aggregate over first {n_per_split} files ---")
        print(f"  {dict(sorted(global_counter.items()))}")

        # Guess the correct remapping
        vals = set(global_counter.keys())
        print(f"\n  *** DIAGNOSIS ***")
        if vals <= {0, 1}:
            print("  Masks are already BINARY (0=no-change, 1=change).")
            print("  => Use remap mode: 'binary'")
        elif vals <= {0, 255}:
            print("  Masks use 0 and 255.")
            print("  => Use remap mode: 'binary255'  (255->1, 0->0)")
        elif vals <= {0, 1, 2, 3}:
            print("  Masks have 4 classes (0,1,2,3) — original GalaxEye format.")
            print("  => Use remap mode: 'four_class'  (0,1->0 ; 2,3->1)")
        elif vals <= {0, 64, 128, 255}:
            print("  Masks use palette values {0,64,128,255}.")
            print("  => Use remap mode: 'palette'")
        else:
            print(f"  Unexpected values: {vals}")
            print("  => Please inspect manually and tell me the values.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="./dataset")
    parser.add_argument("--n",         default=10, type=int,
                        help="Number of mask files to inspect per split")
    args = parser.parse_args()
    inspect_masks(args.data_root, n_per_split=args.n)
import warnings

import argparse
import logging
from pathlib import Path
import sys

root_path = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root_path))

from src.utils.postprocessing import PostProcessing

warnings.filterwarnings("ignore", category=FutureWarning)

# The 12 (2-train / 1-val / 1-test) batch combinations. Mirrors
# scripts/run_all_splits.py — keep the two lists in sync.
BATCH_SPLITS = [
    "batch_35_36__val_37__test_38",
    "batch_35_36__val_38__test_37",
    "batch_35_37__val_36__test_38",
    "batch_35_37__val_38__test_36",
    "batch_35_38__val_36__test_37",
    "batch_35_38__val_37__test_36",
    "batch_36_37__val_35__test_38",
    "batch_36_37__val_38__test_35",
    "batch_36_38__val_35__test_37",
    "batch_36_38__val_37__test_35",
    "batch_37_38__val_35__test_36",
    "batch_37_38__val_36__test_35",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=BATCH_SPLITS,
        help="Split folder(s) to post-process. Defaults to all 12 batch combinations.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Seed subdir(s) to post-process (match train --seeds).",
    )
    args = parser.parse_args()

    total = len(args.splits) * len(args.seeds)
    logging.info(
        f"Post-processing {len(args.splits)} splits x {len(args.seeds)} seeds "
        f"= {total} runs"
    )

    done = 0
    failed = []
    for seed in args.seeds:
        for split in args.splits:
            tag = f"{split} | seed {seed}"
            try:
                PostProcessing(split, seed=seed)
                done += 1
                logging.info(f"[{done}/{total}] OK: {tag}")
            except Exception as e:  # noqa: BLE001 - keep sweeping on any failure
                failed.append(tag)
                logging.error(f"[{done}/{total}] FAILED: {tag} -> {e}")

    logging.info(
        f"Finished: {done}/{total} succeeded, {len(failed)} failed."
    )
    for tag in failed:
        logging.error(f"  failed: {tag}")

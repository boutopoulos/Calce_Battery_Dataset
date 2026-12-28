"""Aggregate the 36 per-(split, seed) metrics.json files into per-test-cell means.

Each of the 4 cells (CS2_35/36/37/38) is the held-out TEST cell in exactly 3 of
the 12 batch combinations (its 3 val-rotations). Rather than collapsing all 12
combinations into a single number, this groups by test cell, so generalization
is reported per unseen cell.

Reads:  outputs/metrics/<split>/seed_<seed>/metrics.json   (36 files)
Writes (under outputs/metrics/):
  summary_per_testcell_per_seed.json
      seed_<n> -> test_<cell> -> architecture -> {MSE, RMSE, MAE, R2}
      each metric = mean over the 3 combinations sharing that test cell
  summary_per_testcell_seedmean.json
      test_<cell> -> architecture -> {MSE, RMSE, MAE, R2} -> {mean, std, n_seeds}
      mean/std taken across the 3 seeds of the per-seed values above
"""
import argparse
import sys
import json
import logging
import re
import statistics
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))
from src.utils.paths import OUTPUTS  # noqa: E402
METRICS = ["MSE", "RMSE", "MAE", "R2"]
ARCH_ORDER = [
    "LSTM",
    "GRU",
    "Transformer",
    "Mamba",
    "Mamba with attention",
    "Mamba Dual State",
    "Mamba Dual State Separable",
    "Mamba Latent Graph",
    "Mamba Graph",
    "Per-channel GRU",
    "Per-channel LSTM",
    "Per-channel Mamba (R scalar)",
]
TEST_RE = re.compile(r"__test_(\d+)$")


def test_cell(split_name):
    """'batch_36_37__val_38__test_35' -> '35' (None if unparseable)."""
    m = TEST_RE.search(split_name)
    return m.group(1) if m else None


def order_archs(present):
    """Canonical order first, then any extras, keeping only what's present."""
    return [a for a in ARCH_ORDER if a in present] + [
        a for a in present if a not in ARCH_ORDER
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics-dir",
        default=str(OUTPUTS / "metrics"),
        help="Directory holding <split>/seed_<seed>/metrics.json files.",
    )
    args = parser.parse_args()
    metrics_dir = Path(args.metrics_dir)

    files = sorted(metrics_dir.glob("*/seed_*/metrics.json"))
    if not files:
        raise SystemExit(
            f"No metrics found under {metrics_dir}/*/seed_*/metrics.json"
        )
    logging.info(f"Found {len(files)} per-(split, seed) metrics files")

    # seed -> test_cell -> arch -> metric -> [values over the combos]
    acc = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    for f in files:
        seed = f.parent.name  # 'seed_42'
        cell = test_cell(f.parent.parent.name)  # '35'
        if cell is None:
            logging.warning(f"Could not parse test cell from '{f}', skipping")
            continue
        data = json.loads(f.read_text())
        for arch, mvals in data.items():
            for m in METRICS:
                if m in mvals:
                    acc[seed][f"test_{cell}"][arch][m].append(mvals[m])

    # ---- Output 1: per-seed, per-test-cell means over the 3 combos ----
    per_seed = {}
    for seed in sorted(acc):
        per_seed[seed] = {}
        for cell in sorted(acc[seed]):
            per_seed[seed][cell] = {
                arch: {
                    m: round(statistics.mean(v), 6)
                    for m, v in acc[seed][cell][arch].items()
                }
                for arch in order_archs(acc[seed][cell])
            }
    out1 = metrics_dir / "summary_per_testcell_per_seed.json"
    out1.write_text(json.dumps(per_seed, indent=2))
    logging.info(f"Wrote {out1}")

    # ---- Output 2: mean +/- std across seeds ----
    # test_cell -> arch -> metric -> [one per-seed value]
    tmp = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for seed in per_seed:
        for cell in per_seed[seed]:
            for arch, mvals in per_seed[seed][cell].items():
                for m, v in mvals.items():
                    tmp[cell][arch][m].append(v)

    seed_mean = {}
    for cell in sorted(tmp):
        seed_mean[cell] = {}
        for arch in order_archs(tmp[cell]):
            seed_mean[cell][arch] = {
                m: {
                    "mean": round(statistics.mean(vals), 6),
                    "std": round(
                        statistics.stdev(vals) if len(vals) > 1 else 0.0, 6
                    ),
                    "n_seeds": len(vals),
                }
                for m, vals in tmp[cell][arch].items()
            }
    out2 = metrics_dir / "summary_per_testcell_seedmean.json"
    out2.write_text(json.dumps(seed_mean, indent=2))
    logging.info(f"Wrote {out2}")

    # ---- console preview: RMSE mean +/- std, ranked, per test cell ----
    print("\n=== RMSE  (mean ± std over 3 seeds)  per held-out test cell ===")
    for cell in sorted(seed_mean):
        print(f"\n[{cell}]  (each value = mean of 3 val-rotations, ± over 3 seeds)")
        ranked = sorted(
            seed_mean[cell].items(), key=lambda kv: kv[1]["RMSE"]["mean"]
        )
        for arch, md in ranked:
            print(
                f"  {arch:<28} "
                f"{md['RMSE']['mean']:.4f} ± {md['RMSE']['std']:.4f}"
            )


if __name__ == "__main__":
    main()

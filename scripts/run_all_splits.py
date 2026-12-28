import os
import sys
import yaml
import logging
import argparse
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

root_path = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root_path))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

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


def warm_tracking_store(config_path: str):
    """Create the shared mlflow database once, before any worker starts.

    mlflow builds its schema the first time something connects. Several runs
    doing that simultaneously race, and the losers die with "table experiments
    already exists". Doing it here means every worker finds a ready database
    (and skips the schema migration, which is slow on this drive).
    """
    from src.utils.trainer import Trainer
    from src.utils.paths import OUTPUTS

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    mlflow_dir = OUTPUTS / config["paths"].get("mlflow_dir", "mlflow")
    Trainer._setup_mlflow(mlflow_dir, config["experiment"]["name"])


def run_split(config_path: str, split_name: str, seed: int, log_dir=None):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    config["split_method"]["approach"] = split_name

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False
    ) as tmp:
        yaml.dump(config, tmp)
        tmp_path = tmp.name

    train_script = str(root_path / "scripts" / "train.py")
    cmd = [sys.executable, train_script, "--config", tmp_path, "--seed", str(seed)]
    try:
        logging.info(f"Running split: {split_name} | seed: {seed}")
        if log_dir is None:
            subprocess.run(cmd, check=True)
        else:
            # Concurrent runs would interleave their progress bars into an
            # unreadable mess, so each one gets its own log file instead.
            stem = Path(config_path).stem
            log_path = log_dir / f"{stem}__{split_name}__seed_{seed}.log"
            with open(log_path, "w") as fh:
                subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        logging.error(
            f"Split '{split_name}' (seed {seed}) failed with exit code {e.returncode}"
            + (f" -- see {log_path}" if log_dir is not None else "")
        )
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="config/lstm_params.yaml",
        help="Base config — split_method.approach will be overridden per run",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
        help="One or more random seeds; every split is run once per seed.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Restrict to a subset of the 12 combinations. Accepts full names or "
            "a substring filter, e.g. --splits test_38 runs only the three "
            "combinations that hold out CS2_38. Default: all 12."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help=(
            "How many splits to train concurrently on the GPU. These models "
            "are small enough that one run leaves the card mostly idle: 4 "
            "concurrent runs measured ~1.7x the throughput of 1 (each run is "
            "individually slower). Each run keeps its own output directory, "
            "so results are unaffected. With --jobs > 1 the per-run output "
            "goes to outputs/logs/ instead of the terminal."
        ),
    )
    args = parser.parse_args()

    config_path = (root_path / args.config).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    jobs = max(1, args.jobs)

    splits = BATCH_SPLITS
    if args.splits:
        splits = [s for s in BATCH_SPLITS
                  if s in args.splits or any(f in s for f in args.splits)]
        if not splits:
            raise SystemExit(f"No combination matches {args.splits}")
        logging.info(f"Split filter {args.splits} -> {len(splits)} combinations")
    runs = [(split, seed) for seed in args.seeds for split in splits]

    logging.info(
        f"Running {len(splits)} splits x {len(args.seeds)} seeds "
        f"({len(runs)} runs) with config: {args.config} | jobs: {jobs}"
    )

    # Always warm the shared tracking store first: it is also raced when the
    # user starts one sweep per terminal, where each has jobs == 1.
    warm_tracking_store(str(config_path))

    if jobs == 1:
        for split, seed in runs:
            run_split(str(config_path), split, seed)
    else:
        from src.utils.paths import OUTPUTS
        log_dir = OUTPUTS / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Per-run output -> {log_dir}")
        # Threads only wait on subprocesses, so a thread pool is enough to keep
        # `jobs` trainings alive at a time.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [
                pool.submit(run_split, str(config_path), split, seed, log_dir)
                for split, seed in runs
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()
                logging.info(f"Completed {done}/{len(runs)} runs")

    logging.info("All splits completed.")

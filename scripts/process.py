import warnings
import os
import logging
import sys
from pathlib import Path
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=FutureWarning)
root_path = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root_path))
from src.data.Processing import Process
from src.utils.paths import OUTPUTS

load_dotenv()
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT",".")).resolve()

_log_dir = OUTPUTS / "logs"
_log_dir.mkdir(parents=True, exist_ok=True)
_log_file = _log_dir / "processing.log"

_logger = logging.getLogger()
_logger.handlers.clear()
_logger.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
_sh = logging.StreamHandler()
_sh.setFormatter(_fmt)
_fh = logging.FileHandler(_log_file)
_fh.setFormatter(_fmt)
_logger.addHandler(_sh)
_logger.addHandler(_fh)

BATCH_COMBINATIONS = [
    (["CS2_35", "CS2_36"], ["CS2_37"], ["CS2_38"]),
    (["CS2_35", "CS2_36"], ["CS2_38"], ["CS2_37"]),
    (["CS2_35", "CS2_37"], ["CS2_36"], ["CS2_38"]),
    (["CS2_35", "CS2_37"], ["CS2_38"], ["CS2_36"]),
    (["CS2_35", "CS2_38"], ["CS2_36"], ["CS2_37"]),
    (["CS2_35", "CS2_38"], ["CS2_37"], ["CS2_36"]),
    (["CS2_36", "CS2_37"], ["CS2_35"], ["CS2_38"]),
    (["CS2_36", "CS2_37"], ["CS2_38"], ["CS2_35"]),
    (["CS2_36", "CS2_38"], ["CS2_35"], ["CS2_37"]),
    (["CS2_36", "CS2_38"], ["CS2_37"], ["CS2_35"]),
    (["CS2_37", "CS2_38"], ["CS2_35"], ["CS2_36"]),
    (["CS2_37", "CS2_38"], ["CS2_36"], ["CS2_35"]),
]

if __name__ == "__main__":
    process = Process()

    logging.info("Running all 12 batch split combinations")
    for train_ids, val_ids, test_ids in BATCH_COMBINATIONS:
        logging.info(f"Split — train: {train_ids}  val: {val_ids}  test: {test_ids}")
        process.split_by_batches(train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)

    # process.split_by_percentage(0.7, 0.2, 0.1)

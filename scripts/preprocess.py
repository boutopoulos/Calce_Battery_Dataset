import warnings
import os
import logging
import sys
from pathlib import Path
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=FutureWarning)
root_path = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(root_path))
from src.data.Preprocessing import Preprocessing
from src.utils.paths import OUTPUTS

load_dotenv()
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", ".")).resolve()

_log_dir = OUTPUTS / "logs"
_log_dir.mkdir(parents=True, exist_ok=True)
_log_file = _log_dir / "preprocessing.log"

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

if __name__ == "__main__":
    preprocessing = Preprocessing()
    logging.info("Read the data")
    preprocessing.read_data()
    logging.info("Plot the data")
    preprocessing.plot(filename="original")
    logging.info("Plot the data after the removal of noise")
    preprocessing.remove_noise(plot=True)

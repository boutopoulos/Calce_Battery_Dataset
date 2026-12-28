"""Where the data and the outputs live.

Every script takes its folders from here. The defaults are inside the project
folder; the environment variables RAW_DATA, DATA_CLEANED, OUTPUT_DIR and
CONFIG_PATH (or a .env file) override them.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = Path(os.getenv("RAW_DATA", PROJECT_ROOT / "data" / "raw")).resolve()
DATA_CLEANED = Path(
    os.getenv("DATA_CLEANED", PROJECT_ROOT / "data" / "cleaned")
).resolve()
OUTPUTS = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "outputs")).resolve()
CONFIG_PATH = Path(os.getenv("CONFIG_PATH", PROJECT_ROOT / "config")).resolve()

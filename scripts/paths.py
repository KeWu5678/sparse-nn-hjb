"""Default dataset directory used by this checkout's experiment scripts."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "rawdata" / "data"

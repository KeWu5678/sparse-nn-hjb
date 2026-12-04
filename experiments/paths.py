"""Default dataset directory shared by this checkout's training, data generation and studies."""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "rawdata" / "data"

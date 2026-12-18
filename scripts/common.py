"""Shared utilities now live in yat19.storage."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yat19.storage import (
    ARCHIVE, MANIFEST, SPLITS, SPLIT_NAMES,
    read_csv, read_jsonl, validate_corners, write_csv,
)

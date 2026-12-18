"""Backward-compatible command entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yat19.metrics import main, polygon_iou, match_count, measure, evaluate, save_examples


if __name__ == "__main__":
    main()

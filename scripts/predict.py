"""Backward-compatible command entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yat19.inference import main, load_detector, inference_arguments, selected_rows, run_inference

from yat19.geometry import table_record, box_corners, refine_with_lines, draw_tables


if __name__ == "__main__":
    main()

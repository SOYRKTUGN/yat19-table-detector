"""Backward-compatible command entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yat19.dataset import main, make_manifest, choose_pages


if __name__ == "__main__":
    main()

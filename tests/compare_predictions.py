"""Compare two actual prediction files produced on the same scan subset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yat19.storage import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("refactored", type=Path)
    args = parser.parse_args()
    before = read_jsonl(args.baseline)
    after = read_jsonl(args.refactored)

    if before.keys() != after.keys():
        parser.exit(1, "Different sets of page IDs.\n")
    mismatches = [page_id for page_id in before
                  if any(before[page_id][key] != after[page_id][key] for key in ("status", "tables"))]
    print(f"Compared {len(before)} pages; differing pages: {len(mismatches)}")
    if mismatches:
        print("First differing IDs:", ", ".join(mismatches[:10]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()

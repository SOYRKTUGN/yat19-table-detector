import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image

from .storage import ARCHIVE, MANIFEST, SPLITS, SPLIT_NAMES, read_csv, write_csv
from .geometry import box_corners, draw_tables, refine_with_lines, table_record


class TableDetector:
    """Model adapter: one RGB page in, validated quadrilaterals out."""

    def __init__(self, weights, device, confidence, imgsz):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))
        from ultralytics import YOLO

        self.model = YOLO(weights, task="pose")
        self.options = dict(conf=confidence, imgsz=imgsz, device=device, verbose=False)

    def __call__(self, image):
        result = self.model.predict(image, **self.options)[0]
        boxes = result.boxes
        records = (
            table_record(score, box_corners(box), image.size)
            for score, box in zip(boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)
        )
        return [refine_with_lines(record, image) for record in records if record is not None]


def load_detector(model, device, confidence, imgsz):
    return TableDetector(model, device, confidence, imgsz)


def inference_arguments(parser, default_output):
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--split", choices=SPLIT_NAMES)
    subset.add_argument("--pages", type=Path, help="UTF-8 text file with one page ID per line.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path(default_output))
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.175)


def selected_rows(args):
    rows = read_csv(args.manifest)
    if args.pages:
        page_ids = {line.strip() for line in args.pages.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()}
    elif args.split:
        page_ids = {row["page_id"] for row in read_csv(args.splits) if row["split"] == args.split}
    else:
        page_ids = None
    if page_ids is not None:
        missing = page_ids.difference(row["page_id"] for row in rows)
        if missing:
            raise ValueError(f"Page IDs missing from manifest: {sorted(missing)}")
        rows = [row for row in rows if row["page_id"] in page_ids]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No pages selected")
    return rows


def process_page(archive, row, detector, examples):
    page_id = row["page_id"]
    try:
        with Image.open(BytesIO(archive.read(row["zip_path"]))) as source:
            image = source.convert("RGB")
    except (OSError, ValueError, KeyError, BadZipFile, Image.DecompressionBombError) as error:
        return {"page_id": page_id, "status": "read_error", "tables": [], "error": str(error)}

    tables = detector(image)
    if examples:
        draw_tables(image, tables, "lime")
        image.thumbnail((1200, 1200))
        image.save(examples / f"{page_id}.jpg", quality=82)
    return {"page_id": page_id, "status": "ok", "tables": tables}


def run_inference(args, detect, summary=None):
    if not 0 <= args.confidence <= 1:
        raise ValueError("--confidence must be between zero and one")
    rows = selected_rows(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.examples:
        args.examples.mkdir(parents=True, exist_ok=True)

    positive, errors = [], 0
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with ZipFile(args.archive) as archive, temporary.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, start=1):
            record = process_page(archive, row, detect, args.examples)
            errors += record["status"] == "read_error"
            if record["tables"]:
                positive.append({"page_id": record["page_id"], "table_count": len(record["tables"])})
            output.write(json.dumps(record, allow_nan=False) + "\n")
            if index % 100 == 0:
                print(f"{index}/{len(rows)} pages", flush=True)
    temporary.replace(args.output)
    if summary is not None:
        write_csv(summary, ["page_id", "table_count"], positive)
    print(f"Pages: {len(rows)}. With tables: {len(positive)}. Read errors: {errors}.")


def main():
    parser = argparse.ArgumentParser(description="Run a trained YOLO pose model over YAT-19 pages.")
    inference_arguments(parser, "data/final/predictions.jsonl")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--geometry", choices=("lines",), default="lines",
                        help="Use scan lines with box fallback.")
    parser.add_argument("--summary", type=Path, default=Path("data/final/pages_with_tables.csv"))
    args = parser.parse_args()
    detector = load_detector(args.weights, args.device, args.confidence, args.imgsz)
    run_inference(args, detector, args.summary)


if __name__ == "__main__":
    main()

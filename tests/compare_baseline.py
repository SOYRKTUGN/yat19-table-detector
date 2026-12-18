"""Compare the refactored project with a separately extracted original ZIP.

Usage: python tests/compare_baseline.py /path/to/ai_table_detection-main
"""
import argparse
import importlib
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yat19 import annotations, dataset, geometry, inference, metrics
from yat19.storage import read_csv, validate_corners, write_csv
from test_pipeline import page_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.baseline.resolve() / "scripts"))
    baseline_geometry = importlib.import_module("predict")
    baseline_metrics = importlib.import_module("evaluate")
    baseline_dataset = importlib.import_module("prepare_data")
    baseline_annotations = importlib.import_module("convert_annotations")
    sys.path.pop(0)

    files = sorted((ROOT / "annotations").rglob("*.xml"))
    original = baseline_annotations.parse_annotations(files)
    actual = annotations.parse_annotations(files)
    assert actual == original
    labels = 0
    for width, height, tables in actual.values():
        for table in tables:
            assert annotations.yolo_line(table, width, height) == baseline_annotations.yolo_line(table, width, height)
            labels += 1
    print(f"XML and YOLO labels identical: {len(actual)} pages, {labels} table labels.")

    rng = random.Random(42)
    contour_count, refined_count = 0, 0
    for tilt in (-8, -6, -3, -1, 0, 1, 3, 6, 8):
        for size in ((240, 160), (600, 400), (1000, 800)):
            w, h = size
            image = Image.new("RGB", size, "white")
            pencil = ImageDraw.Draw(image)
            delta = round(np.tan(np.deg2rad(tilt)) * (w - 40))
            for y in (h // 5, h // 2, h * 4 // 5):
                pencil.line((20, y - delta // 2, w - 20, y + delta // 2), fill="black", width=2)
            for box in ((0, 0, w - 1, h - 1), (10, 10, w - 10, h - 10), (0, 0, 12, 12)):
                corners = geometry.box_corners(box)
                before = baseline_geometry.table_record(.6, corners, size)
                after = geometry.table_record(.6, corners, size)
                assert before == after
                cv2.setRNGSeed(42)
                expected = baseline_geometry.refine_with_lines(before, image)
                cv2.setRNGSeed(42)
                outcome = geometry.refine_with_lines(after, image)
                assert outcome == expected, (tilt, size, box, outcome, expected)
                refined_count += outcome != after
                contour_count += 1
    print(f"Geometry identical: {contour_count} contours ({refined_count} adjusted).")

    for _ in range(250):
        def generate():
            boxes = []
            for _ in range(rng.randrange(9)):
                x, y = rng.randrange(60), rng.randrange(60)
                boxes.append(validate_corners(geometry.box_corners((x, y, x + rng.randrange(10, 70), y + rng.randrange(10, 70)))))
            return boxes
        predicted, truth = generate(), generate()
        for iou in (.25, .5, .75, 1):
            assert metrics.match_count(predicted, truth, iou) == baseline_metrics.match_count(predicted, truth, iou)
    print("Matching identical: 1000 comparisons.")

    split_rows = [dict(page_id=f"{g}_{i}.png", archive_url=str(g)) for g in range(10) for i in range(20)]
    for seed in range(10):
        assert dataset.choose_pages(split_rows, 30, seed) == baseline_dataset.choose_pages(split_rows, 30, seed)
    print("Split allocation identical: 10 seeds.")

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        archive_path = path / "mini.zip"
        with ZipFile(archive_path, "w") as archive:
            for name in ("b.png", "a.png"):
                archive.writestr("sub/" + name, page_bytes())
            archive.writestr("bad.png", b"invalid")
            archive.writestr("notes.txt", "ignore")
        metadata = path / "metadata.csv"
        write_csv(metadata, ["filename", "archive_url", "date_text"],
                  [dict(filename="a.png", archive_url="case", date_text="")])
        with ZipFile(archive_path) as archive:
            before_rows = baseline_dataset.make_manifest(archive, metadata)
            after_rows = dataset.make_manifest(archive, metadata)
        assert before_rows == after_rows
        manifest = path / "manifest.csv"
        write_csv(manifest, dataset.MANIFEST_FIELDS, after_rows)
        def detect(image):
            return [geometry.table_record(.8, geometry.box_corners((20, 20, 220, 140)), image.size)]
        for label, runner in (("original", baseline_geometry.run_inference), ("refactored", inference.run_inference)):
            output = path / f"{label}.jsonl"
            runner(SimpleNamespace(archive=archive_path, manifest=manifest, split=None, pages=None,
                                    limit=None, output=output, examples=None, confidence=.175),
                   detect, path / f"{label}.csv")
        assert (path / "original.csv").read_bytes() == (path / "refactored.csv").read_bytes()
        from yat19.storage import read_jsonl
        original_predictions = read_jsonl(path / "original.jsonl")
        predictions = read_jsonl(path / "refactored.jsonl")
        # PIL includes a process-specific BytesIO memory address in invalid-image errors.
        for records in (original_predictions, predictions):
            for record in records.values():
                if record["status"] == "read_error":
                    assert record.get("error")
                    record.pop("error")
        assert original_predictions == predictions
        targets = {page_id: dict(tables=[{"corners": table["corners"]} for table in record["tables"]]) for page_id, record in predictions.items()}
        assert metrics.evaluate(targets, predictions, .175) == baseline_metrics.evaluate(targets, predictions, .175)
    print("Manifest, JSONL, CSV and metrics identical on synthetic ZIP.")
    print("PASS — no real YOLO checkpoint inference performed.")


if __name__ == "__main__":
    main()

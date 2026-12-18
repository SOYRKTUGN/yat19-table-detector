"""Small regression suite without downloading the model or the archive."""
import argparse
import csv
import json
import random
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from yat19 import annotations, dataset, geometry, inference, metrics
from yat19.storage import read_csv, read_jsonl, validate_corners, write_csv


def page_bytes():
    image = Image.new("RGB", (240, 160), "white")
    pencil = ImageDraw.Draw(image)
    for y in (20, 50, 80, 110, 140):
        pencil.line((20, y, 220, y), fill="black", width=2)
    result = BytesIO()
    image.save(result, "PNG")
    return result.getvalue()


class PipelineTests(unittest.TestCase):
    def test_geometry(self):
        image = Image.new("RGB", (240, 160), "white")
        record = geometry.table_record(.8, geometry.box_corners((-10, 0, 180, 130)), image.size)
        self.assertEqual(record["corners"][0], [0.0, 0.0])
        self.assertEqual(geometry.refine_with_lines(record, image), record)
        self.assertIsNone(geometry.table_record(.5, [[0, 0]] * 4, image.size))
        self.assertIsNone(geometry.table_record(float("nan"), record["corners"], image.size))

    def test_yolo_label(self):
        rect = {"corners": [[10, 20], [90, 20], [90, 60], [10, 60]]}
        values = list(map(float, annotations.yolo_line(rect, 100, 100).split()))
        self.assertEqual(values, [0, .5, .4, .8, .4, .1, .2, .9, .2, .9, .6, .1, .6])

    def test_matching(self):
        points = lambda box: validate_corners(geometry.box_corners(box))
        a, b = points((0, 0, 40, 20)), points((10, 0, 50, 20))
        self.assertEqual(metrics.match_count([a, b], [a, b], .5), 2)
        self.assertEqual(metrics.match_count([a, a], [a], .5), 1)
        self.assertEqual(metrics.match_count([], [a], .5), 0)

    def test_group_split(self):
        rows = [dict(page_id=f"{g}_{i}.png", archive_url=str(g)) for g in range(10) for i in range(10)]
        split = dataset.choose_pages(rows, 30, 42)
        self.assertEqual(split, dataset.choose_pages(rows, 30, 42))
        groups = {}
        for row in split:
            group = row["page_id"].split("_")[0]
            self.assertEqual(groups.setdefault(group, row["split"]), row["split"])

    def test_archive_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            archive_path, metadata = path / "scans.zip", path / "metadata.csv"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("folder/a.png", page_bytes())
                archive.writestr("folder/b.png", b"broken")
                archive.writestr("folder/readme.txt", "not a scan")
            write_csv(metadata, ["filename", "archive_url", "date_text"],
                      [dict(filename="a.png", archive_url="one", date_text="")])
            with ZipFile(archive_path) as archive:
                rows = dataset.make_manifest(archive, metadata)
            manifest = path / "manifest.csv"
            write_csv(manifest, dataset.MANIFEST_FIELDS, rows)
            args = argparse.Namespace(archive=archive_path, manifest=manifest, split=None, pages=None,
                                      limit=None, output=path / "predictions.jsonl", examples=None,
                                      confidence=.175)
            summary = path / "pages.csv"
            table = dict(score=.8, corners=[[20, 20], [220, 20], [220, 140], [20, 140]])
            inference.run_inference(args, lambda image: [table], summary)
            predictions = read_jsonl(args.output)
            self.assertEqual(predictions["a.png"]["tables"], [table])
            self.assertEqual(predictions["b.png"]["status"], "read_error")
            self.assertEqual(read_csv(summary), [dict(page_id="a.png", table_count="1")])
            truth = {"a.png": {"tables": [{"corners": table["corners"]}]}, "b.png": {"tables": []}}
            rows, errors, _ = metrics.evaluate(truth, predictions, .175)
            self.assertEqual(errors, 1)
            self.assertEqual([row["f1"] for row in rows], [1, 1, 1])

    def test_model_adapter(self):
        from types import SimpleNamespace
        image = Image.new("RGB", (240, 160), "white")

        class FakeModel:
            def __init__(self, path, task):
                self.path, self.task = path, task

            def predict(self, scan, **kwargs):
                self.options = kwargs
                return [SimpleNamespace(boxes=SimpleNamespace(
                    conf=np.array([.8]), xyxy=np.array([[5, 6, 90, 70]])))]

        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeModel)}):
            detector = inference.TableDetector(Path("weights.pt"), "cpu", .175, 416)
            tables = detector(image)
        self.assertEqual(detector.model.options, dict(conf=.175, imgsz=416, device="cpu", verbose=False))
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["corners"], [[5, 6], [90, 6], [90, 70], [5, 70]])


if __name__ == "__main__":
    unittest.main()

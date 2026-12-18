"""Index a ZIP archive and prepare deterministic, case-separated subsets."""
import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

from .storage import ARCHIVE, MANIFEST, SPLITS, SPLIT_NAMES, read_csv, write_csv

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MANIFEST_FIELDS = ["page_id", "zip_path", "archive_url", "date_text"]


def _metadata_index(metadata):
    index = {}
    for item in read_csv(metadata):
        filename = item["filename"]
        if index.setdefault(filename, item) != item:
            raise ValueError(f"Conflicting metadata for {filename}")
    return index


def _image_entries(archive):
    seen = set()
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        key = path.name.casefold()
        if key in seen:
            raise ValueError(f"Duplicate image filename: {path.name}")
        seen.add(key)
        yield path.name, entry.filename


def make_manifest(archive, metadata):
    metadata_index = _metadata_index(metadata)
    def make_row(page, path):
        item = metadata_index.get(page, {})
        return dict(page_id=page, zip_path=path,
                    archive_url=item.get("archive_url", ""), date_text=item.get("date_text", ""))
    return sorted((make_row(*entry) for entry in _image_entries(archive)), key=lambda row: row["page_id"])


def _group_pages(rows):
    groups = defaultdict(list)
    for row in rows:
        group = row["archive_url"]
        if not group:
            raise ValueError(f"Missing archive group for {row['page_id']}")
        groups[group].append(row["page_id"])
    return groups


def _allocate_groups(groups, rng):
    group_names = sorted(groups)
    rng.shuffle(group_names)
    partitions = {split: [] for split in SPLIT_NAMES}
    weights = dict(zip(SPLIT_NAMES, (0.70, 0.15, 0.15)))
    for index, group in enumerate(group_names):
        split = (SPLIT_NAMES[index] if index < len(SPLIT_NAMES)
                 else min(SPLIT_NAMES, key=lambda name: len(partitions[name]) / weights[name]))
        partitions[split].extend(groups[group])
    return partitions


def choose_pages(rows, count, seed):
    groups = _group_pages(rows)
    if len(groups) < 3 or count > len(rows):
        raise ValueError("Need enough pages and at least three archive groups")
    rng = random.Random(seed)
    partitions = _allocate_groups(groups, rng)
    held_out = max(1, round(count * 0.15))
    targets = dict(zip(SPLIT_NAMES, (count - 2 * held_out, held_out, held_out)))
    result = []
    for split, pages in partitions.items():
        amount = targets[split]
        if len(pages) < amount:
            raise ValueError(f"Only {len(pages)} pages are available for {split}")
        result.extend(dict(page_id=page, split=split) for page in sorted(rng.sample(pages, amount)))
    return result


def extract_pages(archive, rows, selected, destination):
    paths = {row["page_id"]: row["zip_path"] for row in rows}
    for item in selected:
        page_id, split = item["page_id"], item["split"]
        if split not in SPLIT_NAMES or page_id not in paths:
            raise ValueError(f"Invalid split row: {item}")
        target = destination / split / page_id
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(paths[page_id]) as source, target.open("wb") as output:
            copyfileobj(source, output)
    return dict(Counter(item["split"] for item in selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.csv"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--sample-size", type=int, help="Create a reproducible annotation split if it is absent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--extract-to", type=Path)
    args = parser.parse_args()
    if args.sample_size is not None and args.sample_size < 3:
        parser.error("--sample-size must be at least 3")
    with ZipFile(args.archive) as archive:
        rows = make_manifest(archive, args.metadata)
        write_csv(args.manifest, MANIFEST_FIELDS, rows)
        print(f"Indexed {len(rows)} pages in {args.manifest}")
        if args.sample_size is not None and not args.splits.exists():
            write_csv(args.splits, ["page_id", "split"], choose_pages(rows, args.sample_size, args.seed))
        if args.extract_to is not None:
            counts = extract_pages(archive, rows, read_csv(args.splits), args.extract_to)
            print(f"Extracted to {args.extract_to}: {counts}")


if __name__ == "__main__":
    main()

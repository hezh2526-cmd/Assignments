"""Download official CASIA-HWDB1.0 GNT archives and form a documented 10-class subset.

The course slides do not identify their ten characters or exact sample list. This
script therefore makes a reproducible subset with the slide's 2382/601 counts,
but does not claim to reproduce the instructor's unspecified subset.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import struct
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

OFFICIAL_PAGE = "https://nlpr.ia.ac.cn/databases/handwriting/Download.html"
OFFICIAL_ARCHIVE_BASE = "https://nlpr.ia.ac.cn/databases/Download/Offline/CharData"
PARTS = ("Gnt1.0TrainPart1", "Gnt1.0TrainPart2", "Gnt1.0TrainPart3", "Gnt1.0Test")


def official_urls():
    # Exact links on the official download page; no preliminary page request.
    return {part: f"{OFFICIAL_ARCHIVE_BASE}/{part}.zip" for part in PARTS}


def download_archives(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    # A completed local cache must work without contacting the official site.
    if all(zipfile.is_zipfile(folder / f"{part}.zip") for part in PARTS):
        print(f"Using four existing GNT archives in {folder}", flush=True)
        return {part: "existing local archive" for part in PARTS}
    urls = official_urls()
    for part in PARTS:
        target = folder / f"{part}.zip"
        if target.exists() and zipfile.is_zipfile(target):
            print(f"Using existing {target}")
            continue
        partial = target.with_suffix(".zip.part")
        print(f"Downloading {urls[part]} -> {target} (large archive)", flush=True)
        try:
            urllib.request.urlretrieve(urls[part], partial)
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                f"Automatic download failed for {part}: {exc}\n"
                f"Download {urls[part]} in a browser and save it as {target}. "
                "After all four ZIP files are present, rerun this script with --offline."
            ) from exc
        if not zipfile.is_zipfile(partial):
            raise RuntimeError(f"Downloaded file is not ZIP: {partial}")
        partial.replace(target)
    return urls


def iter_records(archives, include_bitmap=False):
    for part in PARTS:
        with zipfile.ZipFile(archives / f"{part}.zip") as archive:
            for filename in sorted(n for n in archive.namelist() if n.lower().endswith(".gnt")):
                with archive.open(filename) as stream:
                    while True:
                        header = stream.read(10)
                        if not header:
                            break
                        if len(header) != 10:
                            raise ValueError(f"Truncated GNT record in {filename}")
                        size, code, width, height = struct.unpack("<I2sHH", header)
                        if size != 10 + width * height or not (1 <= width <= 2000 and 1 <= height <= 2000):
                            raise ValueError(f"Invalid GNT record in {filename}: {size}, {width}x{height}")
                        bitmap = stream.read(width * height)
                        if len(bitmap) != width * height:
                            raise ValueError(f"Truncated GNT bitmap in {filename}")
                        yield part, filename, code, width, height, bitmap if include_bitmap else None


def chinese_label(code):
    try:
        value = code.decode("gb18030")
    except UnicodeDecodeError:
        return None
    return value if len(value) == 1 and "\u4e00" <= value <= "\u9fff" else None


def prepare(root: Path, archive_dir: Path, seed: int, download: bool):
    if (root / "train.txt").exists() or (root / "test.txt").exists():
        raise FileExistsError(f"HWDB1 manifests already exist in {root}; remove them manually to regenerate")
    if download:
        urls = download_archives(archive_dir)
    else:
        missing = [str(archive_dir / f"{p}.zip") for p in PARTS
                   if not zipfile.is_zipfile(archive_dir / f"{p}.zip")]
        if missing:
            raise FileNotFoundError(f"Missing GNT archives: {missing}. Use --download.")
        urls = {p: "user-supplied official archive" for p in PARTS}
    counts = {"train": Counter(), "test": Counter()}
    print("First pass: counting classes", flush=True)
    for part, _, code, _, _, _ in iter_records(archive_dir):
        label = chinese_label(code)
        if label:
            counts["test" if part.endswith("Test") else "train"][label] += 1
    eligible = sorted(label for label, n in counts["train"].items()
                      if n >= 239 and counts["test"][label] >= 61)
    if len(eligible) < 10:
        raise ValueError(f"Only {len(eligible)} classes have enough samples")
    chosen = eligible[:10]  # Explicit deterministic rule; not instructor's undocumented list.
    quotas = {"train": [239 if i < 2 else 238 for i in range(10)],
              "test": [61 if i == 0 else 60 for i in range(10)]}
    rng = random.Random(seed)
    selected = {split: {label: set(rng.sample(range(counts[split][label]), quotas[split][i]))
                        for i, label in enumerate(chosen)} for split in ("train", "test")}
    root.mkdir(parents=True, exist_ok=True)
    seen = {"train": Counter(), "test": Counter()}
    records = {"train": [], "test": []}
    print("Second pass: saving selected PNG images", flush=True)
    for part, filename, code, width, height, bitmap in iter_records(archive_dir, include_bitmap=True):
        label = chinese_label(code)
        if label not in selected["train"]:
            continue
        split = "test" if part.endswith("Test") else "train"
        index = seen[split][label]
        seen[split][label] += 1
        if index not in selected[split][label]:
            continue
        class_id = chosen.index(label)
        relative = Path(split) / f"class_{class_id}" / f"{index:05d}.png"
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("L", (width, height), bitmap).save(destination)
        records[split].append((relative.as_posix(), class_id, label, part, filename, index, width, height))
    for split, total in (("train", 2382), ("test", 601)):
        if len(records[split]) != total:
            raise RuntimeError(f"Expected {total} {split} images, got {len(records[split])}")
        with (root / f"{split}.txt").open("w", encoding="utf-8") as stream:
            for relative, class_id, *_ in records[split]:
                stream.write(f"{relative} {class_id}\n")
        with (root / f"{split}_source.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["relative_path", "class_id", "character", "archive", "gnt_file", "class_record_index", "width", "height"])
            writer.writerows(records[split])
    (root / "subset_metadata.json").write_text(json.dumps({
        "official_page": OFFICIAL_PAGE, "archives": urls,
        "selection_rule": "First 10 eligible Chinese characters in Unicode order; each has >=239 train and >=61 test records",
        "sampling_rule": "Python random.Random(seed).sample on per-class ordered GNT records",
        "seed": seed, "classes": chosen, "counts": {"train": 2382, "test": 601},
        "warning": "Reproducible course subset; slide does not specify the instructor's exact 10 characters or samples"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {root}; characters: {chosen}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "HWDB1")
    parser.add_argument("--archive-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "hwdb_archives")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", dest="download", action="store_true", default=True,
                        help="Download missing official ZIPs (default; roughly 3.6 GB total)")
    parser.add_argument("--offline", dest="download", action="store_false",
                        help="Use only four ZIPs already present in --archive-dir")
    args = parser.parse_args()
    prepare(args.root, args.archive_dir, args.seed, args.download)

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

project_root = Path(__file__).resolve().parents[2]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from mri.learned import read_manifest_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract M4Raw H5 files referenced by split manifests into a local cache.")
    parser.add_argument("--manifest_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "calibration", "test"])
    parser.add_argument("--max_files", type=int, default=0)
    return parser.parse_args()


def unique_file_rows(manifest_dir: Path, splits: list[str]) -> list[dict[str, str]]:
    by_filename: dict[str, dict[str, str]] = {}
    for split in splits:
        file_csv = manifest_dir / f"{split}_files.csv"
        rows = read_manifest_rows(file_csv)
        for row in rows:
            by_filename.setdefault(row["filename"], row)
    return list(by_filename.values())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    manifest_dir = Path(args.manifest_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = unique_file_rows(manifest_dir, args.splits)
    rows.sort(key=lambda row: row["filename"])
    if args.max_files > 0:
        rows = rows[: int(args.max_files)]
    if not rows:
        raise RuntimeError("No files selected for extraction.")

    zip_cache: dict[str, zipfile.ZipFile] = {}
    extracted_rows: list[dict[str, Any]] = []
    try:
        for idx, row in enumerate(rows, start=1):
            source_zip = row["source_zip"]
            source_member = row["source_member"]
            filename = row["filename"]
            target = output_dir / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            status = "exists"
            if not target.exists() or target.stat().st_size == 0:
                archive = zip_cache.get(source_zip)
                if archive is None:
                    archive = zipfile.ZipFile(source_zip)
                    zip_cache[source_zip] = archive
                with archive.open(source_member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                status = "extracted"
            extracted_rows.append(
                {
                    "filename": filename,
                    "target_path": str(target),
                    "source_zip": source_zip,
                    "source_member": source_member,
                    "status": status,
                    "bytes": target.stat().st_size,
                }
            )
            if idx % 25 == 0 or idx == len(rows):
                print(f"prepared {idx}/{len(rows)} files into {output_dir}", flush=True)
    finally:
        for archive in zip_cache.values():
            archive.close()

    write_csv(output_dir / "h5_cache_manifest.csv", extracted_rows)
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "manifest_dir": str(manifest_dir),
        "output_dir": str(output_dir),
        "splits": args.splits,
        "num_files": len(rows),
        "elapsed_sec": time.perf_counter() - start,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

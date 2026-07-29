from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


STUDY_PATTERN = re.compile(r"^(?P<study_id>\d+)_")


@dataclass(frozen=True)
class M4RawFileRow:
    source_zip: str
    source_member: str
    official_split: str
    filename: str
    study_id: str
    acquisition: str
    file_size: int
    num_slices: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create grouped train/calibration/test manifests for M4Raw by combining "
            "official train/val zip files and shuffling at study-id level."
        )
    )
    parser.add_argument("--train_zip", type=str, required=True)
    parser.add_argument("--val_zip", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=20260522)
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--calibration_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument(
        "--default_num_slices",
        type=int,
        default=18,
        help="Slice count recorded for each H5 file. M4Raw multicoil v1.5/v1.6 files have 18 slices.",
    )
    return parser.parse_args()


def infer_official_split(member_name: str, zip_path: Path) -> str:
    lowered = f"{zip_path.name}/{member_name}".lower()
    if "train" in lowered:
        return "official_train"
    if "val" in lowered or "validation" in lowered:
        return "official_val"
    if "test" in lowered:
        return "official_test"
    return "unknown"


def infer_study_and_acquisition(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    match = STUDY_PATTERN.match(stem)
    if not match:
        raise ValueError(f"Could not infer study_id from filename: {filename}")
    study_id = match.group("study_id")
    acquisition = stem[len(study_id) + 1 :]
    return study_id, acquisition


def read_zip_rows(zip_path: Path, num_slices: int) -> list[M4RawFileRow]:
    rows: list[M4RawFileRow] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.endswith(".h5"):
                continue
            filename = Path(info.filename).name
            study_id, acquisition = infer_study_and_acquisition(filename)
            rows.append(
                M4RawFileRow(
                    source_zip=str(zip_path),
                    source_member=info.filename,
                    official_split=infer_official_split(info.filename, zip_path),
                    filename=filename,
                    study_id=study_id,
                    acquisition=acquisition,
                    file_size=int(info.file_size),
                    num_slices=int(num_slices),
                )
            )
    if not rows:
        raise RuntimeError(f"No H5 files found in {zip_path}")
    return rows


def validate_fractions(train_frac: float, calibration_frac: float, test_frac: float) -> None:
    values = [train_frac, calibration_frac, test_frac]
    if any(value <= 0.0 for value in values):
        raise ValueError(f"All split fractions must be positive, got {values}")
    total = sum(values)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1, got {total:.8f}")


def assign_groups(study_ids: list[str], seed: int, train_frac: float, calibration_frac: float) -> dict[str, str]:
    shuffled = list(study_ids)
    rng = random.Random(int(seed))
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_count = int(round(total * train_frac))
    calibration_count = int(round(total * calibration_frac))
    if train_count + calibration_count >= total:
        calibration_count = max(1, total - train_count - 1)
    test_count = total - train_count - calibration_count
    if min(train_count, calibration_count, test_count) <= 0:
        raise ValueError(
            "Split fractions produce an empty split at study level: "
            f"train={train_count}, calibration={calibration_count}, test={test_count}, total={total}"
        )

    assignments: dict[str, str] = {}
    for study_id in shuffled[:train_count]:
        assignments[study_id] = "train"
    for study_id in shuffled[train_count : train_count + calibration_count]:
        assignments[study_id] = "calibration"
    for study_id in shuffled[train_count + calibration_count :]:
        assignments[study_id] = "test"
    return assignments


def dataclass_rows(rows: list[M4RawFileRow], assignments: dict[str, str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        output.append(
            {
                "split": assignments[row.study_id],
                "study_id": row.study_id,
                "filename": row.filename,
                "acquisition": row.acquisition,
                "official_split": row.official_split,
                "source_zip": row.source_zip,
                "source_member": row.source_member,
                "file_size": row.file_size,
                "num_slices": row.num_slices,
            }
        )
    return output


def slice_rows(file_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    image_id = 0
    for file_row in file_rows:
        for slice_index in range(int(file_row["num_slices"])):
            rows.append(
                {
                    "image_id": image_id,
                    "split": file_row["split"],
                    "study_id": file_row["study_id"],
                    "filename": file_row["filename"],
                    "acquisition": file_row["acquisition"],
                    "slice_index": slice_index,
                    "official_split": file_row["official_split"],
                    "source_zip": file_row["source_zip"],
                    "source_member": file_row["source_member"],
                }
            )
            image_id += 1
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def split_summary(file_rows: list[dict[str, Any]], slice_manifest_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"splits": {}}
    for split in ["train", "calibration", "test"]:
        split_files = [row for row in file_rows if row["split"] == split]
        split_slices = [row for row in slice_manifest_rows if row["split"] == split]
        study_ids = sorted({row["study_id"] for row in split_files})
        official_counts: dict[str, int] = defaultdict(int)
        acquisition_counts: dict[str, int] = defaultdict(int)
        for row in split_files:
            official_counts[row["official_split"]] += 1
            acquisition_counts[row["acquisition"]] += 1
        summary["splits"][split] = {
            "num_studies": len(study_ids),
            "num_files": len(split_files),
            "num_slices": len(split_slices),
            "study_ids": study_ids,
            "official_split_file_counts": dict(sorted(official_counts.items())),
            "acquisition_file_counts": dict(sorted(acquisition_counts.items())),
        }
    return summary


def main() -> None:
    args = parse_args()
    validate_fractions(args.train_frac, args.calibration_frac, args.test_frac)

    train_zip = Path(args.train_zip)
    val_zip = Path(args.val_zip)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_zip_rows(train_zip, args.default_num_slices) + read_zip_rows(val_zip, args.default_num_slices)
    rows = sorted(rows, key=lambda item: (item.study_id, item.acquisition, item.filename))
    study_ids = sorted({row.study_id for row in rows})
    assignments = assign_groups(study_ids, args.seed, args.train_frac, args.calibration_frac)
    file_manifest = dataclass_rows(rows, assignments)
    slice_manifest = slice_rows(file_manifest)

    write_csv(output_dir / "all_files.csv", file_manifest)
    write_csv(output_dir / "all_slices.csv", slice_manifest)
    for split in ["train", "calibration", "test"]:
        write_csv(output_dir / f"{split}_files.csv", [row for row in file_manifest if row["split"] == split])
        write_csv(output_dir / f"{split}_slices.csv", [row for row in slice_manifest if row["split"] == split])

    summary = split_summary(file_manifest, slice_manifest)
    summary.update(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "seed": int(args.seed),
            "split_fractions": {
                "train": float(args.train_frac),
                "calibration": float(args.calibration_frac),
                "test": float(args.test_frac),
            },
            "grouping_unit": "study_id",
            "default_num_slices": int(args.default_num_slices),
            "num_total_studies": len(study_ids),
            "num_total_files": len(file_manifest),
            "num_total_slices": len(slice_manifest),
            "train_zip": str(train_zip),
            "val_zip": str(val_zip),
            "output_dir": str(output_dir),
            "command": " ".join(sys.argv),
        }
    )
    with open(output_dir / "split_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    with open(output_dir / "README.md", "w", encoding="utf-8") as handle:
        handle.write("# M4Raw grouped split manifest\n\n")
        handle.write(f"- Seed: `{args.seed}`\n")
        handle.write("- Grouping unit: `study_id`\n")
        handle.write(f"- Total studies: `{len(study_ids)}`\n")
        handle.write(f"- Total files: `{len(file_manifest)}`\n")
        handle.write(f"- Total slice-images: `{len(slice_manifest)}`\n\n")
        handle.write("| split | studies | files | slice-images |\n")
        handle.write("| --- | ---: | ---: | ---: |\n")
        for split in ["train", "calibration", "test"]:
            data = summary["splits"][split]
            handle.write(
                f"| {split} | {data['num_studies']} | {data['num_files']} | {data['num_slices']} |\n"
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

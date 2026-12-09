from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create file-level train/calibration/test manifests from a fastMRI scan CSV. "
            "Use this after analyze_fastmri_dataset.py, so split planning is based on "
            "the actually downloaded H5 subset and not on public aggregate counts."
        )
    )
    parser.add_argument("--file_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--acquisition", type=str, default="", help="Optional exact acquisition filter such as AXT2.")
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument(
        "--group_by_patient", action="store_true",
        help="Keep all volumes with the same patient_id together. Requires patient IDs in the scan CSV.",
    )
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--calibration_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument(
        "--max_total_gib",
        type=float,
        default=0.0,
        help="Optional size cap for selected files before splitting. 0 means no cap.",
    )
    parser.add_argument(
        "--selection_order",
        type=str,
        default="shuffled",
        choices=["shuffled", "smallest_first", "largest_first", "path"],
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate_fractions(train_frac: float, calibration_frac: float, test_frac: float) -> None:
    values = [float(train_frac), float(calibration_frac), float(test_frac)]
    if any(value <= 0.0 for value in values):
        raise ValueError(f"All split fractions must be positive, got {values}.")
    total = sum(values)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1, got {total:.8f}.")


def select_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = [dict(row) for row in rows if not args.acquisition or row.get("acquisition") == args.acquisition]
    if not selected:
        raise RuntimeError(f"No rows matched acquisition={args.acquisition!r}.")

    rng = random.Random(int(args.seed))
    if args.selection_order == "shuffled":
        rng.shuffle(selected)
    elif args.selection_order == "smallest_first":
        selected.sort(key=lambda row: (int(row["file_size_bytes"]), row.get("relative_path", row["filename"])))
    elif args.selection_order == "largest_first":
        selected.sort(key=lambda row: (-int(row["file_size_bytes"]), row.get("relative_path", row["filename"])))
    elif args.selection_order == "path":
        selected.sort(key=lambda row: row.get("relative_path", row["filename"]))

    max_total_bytes = int(float(args.max_total_gib) * (1024**3))
    if max_total_bytes <= 0:
        return selected

    capped: list[dict[str, Any]] = []
    total = 0
    for row in selected:
        file_size = int(row["file_size_bytes"])
        if capped and total + file_size > max_total_bytes:
            continue
        capped.append(row)
        total += file_size
    if not capped:
        raise RuntimeError(f"Size cap {args.max_total_gib} GiB is smaller than the first selected H5 file.")
    return capped


def assign_splits(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    group_key = "patient_id" if args.group_by_patient else "relative_path"
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = row.get(group_key, row["filename"] if not args.group_by_patient else "")
        if not key:
            raise ValueError("Missing patient_id; rerun the scan and confirm patient IDs are present.")
        groups[key].append(row)
    shuffled = list(groups)
    rng = random.Random(int(args.seed) + 17)
    rng.shuffle(shuffled)

    total = len(shuffled)
    if total < 3:
        raise ValueError(f"Need at least 3 groups to create train/calibration/test splits, got {total}.")
    train_count = int(round(total * float(args.train_frac)))
    calibration_count = int(round(total * float(args.calibration_frac)))
    train_count = max(1, train_count)
    calibration_count = max(1, calibration_count)
    if train_count + calibration_count > total - 1:
        train_count = max(1, total - 2)
        calibration_count = 1
    test_count = total - train_count - calibration_count
    if min(train_count, calibration_count, test_count) <= 0:
        raise ValueError(
            "Split fractions produce an empty split at file level: "
            f"train={train_count}, calibration={calibration_count}, test={test_count}, total={total}"
        )

    split_by_path: dict[str, str] = {}
    for split, group_keys in (
        ("train", shuffled[:train_count]),
        ("calibration", shuffled[train_count : train_count + calibration_count]),
        ("test", shuffled[train_count + calibration_count :]),
    ):
        for key in group_keys:
            for row in groups[key]:
                split_by_path[row.get("relative_path", row["filename"])] = split

    output: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["split"] = split_by_path[item.get("relative_path", item["filename"])]
        output.append(item)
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
                    "filename": file_row["filename"],
                    "relative_path": file_row.get("relative_path", file_row["filename"]),
                    "acquisition": file_row.get("acquisition", ""),
                    "field_strength": file_row.get("field_strength", ""),
                    "official_split": file_row.get("official_split", ""),
                    "slice_index": slice_index,
                }
            )
            image_id += 1
    return rows


def split_summary(file_rows: list[dict[str, Any]], slices: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"splits": {}}
    for split in ["train", "calibration", "test"]:
        split_files = [row for row in file_rows if row["split"] == split]
        split_slices = [row for row in slices if row["split"] == split]
        acquisition_counts: dict[str, int] = defaultdict(int)
        field_counts: dict[str, int] = defaultdict(int)
        for row in split_files:
            acquisition_counts[str(row.get("acquisition", ""))] += 1
            field_counts[str(row.get("field_strength", ""))] += 1
        summary["splits"][split] = {
            "num_files": len(split_files),
            "num_slices": len(split_slices),
            "total_size_gib": sum(int(row["file_size_bytes"]) for row in split_files) / (1024**3),
            "acquisition_file_counts": dict(sorted(acquisition_counts.items())),
            "field_strength_file_counts": dict(sorted(field_counts.items())),
        }
    return summary


def main() -> None:
    args = parse_args()
    validate_fractions(args.train_frac, args.calibration_frac, args.test_frac)
    file_csv = Path(args.file_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = select_rows(read_csv(file_csv), args)
    split_files = assign_splits(selected, args)
    split_slices = slice_rows(split_files)

    write_csv(output_dir / "all_files.csv", split_files)
    write_csv(output_dir / "all_slices.csv", split_slices)
    for split in ["train", "calibration", "test"]:
        write_csv(output_dir / f"{split}_files.csv", [row for row in split_files if row["split"] == split])
        write_csv(output_dir / f"{split}_slices.csv", [row for row in split_slices if row["split"] == split])

    summary = split_summary(split_files, split_slices)
    total_bytes = sum(int(row["file_size_bytes"]) for row in split_files)
    summary.update(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "file_csv": str(file_csv),
            "output_dir": str(output_dir),
            "acquisition": str(args.acquisition),
            "seed": int(args.seed),
            "split_fractions": {
                "train": float(args.train_frac),
                "calibration": float(args.calibration_frac),
                "test": float(args.test_frac),
            },
            "selection_order": str(args.selection_order),
            "max_total_gib": float(args.max_total_gib),
            "num_total_files": len(split_files),
            "num_total_slices": len(split_slices),
            "total_size_gib": total_bytes / (1024**3),
            "grouping_unit": "patient_id" if args.group_by_patient else "fastMRI H5 file / volume",
        }
    )
    with open(output_dir / "split_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    lines = [
        "# fastMRI Split Manifest",
        "",
        f"- Source file CSV: `{file_csv}`",
        f"- Acquisition filter: `{args.acquisition or 'all'}`",
        f"- Grouping unit: {summary['grouping_unit']}",
        f"- Total files: `{summary['num_total_files']}`",
        f"- Total slice-images: `{summary['num_total_slices']}`",
        f"- Total size GiB: `{summary['total_size_gib']:.2f}`",
        "",
        "| split | files | slices | size GiB |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split in ["train", "calibration", "test"]:
        data = summary["splits"][split]
        lines.append(
            f"| {split} | {data['num_files']} | {data['num_slices']} | {data['total_size_gib']:.2f} |"
        )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

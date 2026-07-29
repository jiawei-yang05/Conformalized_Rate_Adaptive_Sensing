from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter an existing M4Raw split manifest to one acquisition label.")
    parser.add_argument("--input_manifest_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--acquisition", type=str, required=True, help="Acquisition label such as T101 or FLAIR01.")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--train_studies", type=int, default=72)
    parser.add_argument("--calibration_studies", type=int, default=30)
    parser.add_argument("--test_studies", type=int, default=56)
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


def filter_rows(rows: list[dict[str, str]], acquisition: str) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if row.get("acquisition") != acquisition:
            continue
        item = dict(row)
        if "image_id" in item:
            item["image_id"] = len(filtered)
        filtered.append(item)
    return filtered


def allocate_stratum_counts(
    stratum_sizes: dict[tuple[str, int], int],
    split_counts: dict[str, int],
) -> dict[tuple[str, int], dict[str, int]]:
    total = sum(stratum_sizes.values())
    if total != sum(split_counts.values()):
        raise ValueError("Requested study counts do not match the filtered acquisition total.")
    splits = ("train", "calibration", "test")
    allocations: dict[tuple[str, int], dict[str, int]] = {}
    fractions: dict[tuple[tuple[str, int], str], float] = {}
    stratum_remaining: dict[tuple[str, int], int] = {}
    split_remaining = dict(split_counts)
    for stratum, size in stratum_sizes.items():
        allocations[stratum] = {}
        for split in splits:
            exact = size * split_counts[split] / total
            base = int(exact)
            allocations[stratum][split] = base
            fractions[(stratum, split)] = exact - base
            split_remaining[split] -= base
        stratum_remaining[stratum] = size - sum(allocations[stratum].values())

    while sum(split_remaining.values()):
        candidates = [
            (fractions[(stratum, split)], stratum, split)
            for stratum in stratum_sizes
            for split in splits
            if stratum_remaining[stratum] > 0 and split_remaining[split] > 0
        ]
        if not candidates:
            raise RuntimeError("Could not round stratified study counts to the requested totals.")
        _, stratum, split = max(candidates, key=lambda item: (item[0], item[1], item[2]))
        allocations[stratum][split] += 1
        stratum_remaining[stratum] -= 1
        split_remaining[split] -= 1
        fractions[(stratum, split)] = -1.0
    return allocations


def stratified_study_assignments(
    file_rows: list[dict[str, Any]],
    *,
    seed: int,
    train_studies: int,
    calibration_studies: int,
    test_studies: int,
) -> dict[str, str]:
    requested = {
        "train": int(train_studies),
        "calibration": int(calibration_studies),
        "test": int(test_studies),
    }
    if any(value <= 0 for value in requested.values()):
        raise ValueError(f"All requested study counts must be positive, got {requested}.")

    official_by_study: dict[str, str] = {}
    for row in file_rows:
        study_id = row["study_id"]
        official_split = row["official_split"]
        previous = official_by_study.setdefault(study_id, official_split)
        if previous != official_split:
            raise ValueError(f"Study {study_id} appears in multiple official splits.")
    study_ids = sorted(official_by_study)
    if sum(requested.values()) != len(study_ids):
        raise ValueError(f"Requested {sum(requested.values())} studies, found {len(study_ids)}.")

    date_quartile = {
        study_id: min(3, 4 * rank // len(study_ids))
        for rank, study_id in enumerate(study_ids)
    }
    strata: dict[tuple[str, int], list[str]] = defaultdict(list)
    for study_id in study_ids:
        strata[(official_by_study[study_id], date_quartile[study_id])].append(study_id)
    allocations = allocate_stratum_counts(
        {stratum: len(ids) for stratum, ids in strata.items()},
        requested,
    )

    rng = random.Random(int(seed))
    assignments: dict[str, str] = {}
    for stratum in sorted(strata):
        ids = list(strata[stratum])
        rng.shuffle(ids)
        offset = 0
        for split in ("train", "calibration", "test"):
            count = allocations[stratum][split]
            for study_id in ids[offset : offset + count]:
                assignments[study_id] = split
            offset += count
    if len(assignments) != len(study_ids):
        raise AssertionError("Not every study received exactly one split assignment.")
    return assignments


def apply_assignments(rows: list[dict[str, Any]], assignments: dict[str, str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["split"] = assignments[item["study_id"]]
        if "image_id" in item:
            item["image_id"] = len(output)
        output.append(item)
    return output


def split_summary(file_rows: list[dict[str, Any]], slice_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"splits": {}}
    for split in ["train", "calibration", "test"]:
        split_files = [row for row in file_rows if row["split"] == split]
        split_slices = [row for row in slice_rows if row["split"] == split]
        study_ids = sorted({row["study_id"] for row in split_files})
        official_counts: dict[str, int] = defaultdict(int)
        for row in split_files:
            official_counts[row["official_split"]] += 1
        summary["splits"][split] = {
            "num_studies": len(study_ids),
            "num_files": len(split_files),
            "num_slices": len(split_slices),
            "study_ids": study_ids,
            "official_split_file_counts": dict(sorted(official_counts.items())),
        }
    return summary


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_manifest_dir)
    output_dir = Path(args.output_dir)
    acquisition = str(args.acquisition)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output_dir}")

    all_files = filter_rows(read_csv(input_dir / "all_files.csv"), acquisition)
    all_slices = filter_rows(read_csv(input_dir / "all_slices.csv"), acquisition)
    if not all_files or not all_slices:
        raise RuntimeError(f"No rows found for acquisition={acquisition!r} in {input_dir}.")
    file_studies = {row["study_id"] for row in all_files}
    slices_by_study: dict[str, int] = defaultdict(int)
    for row in all_slices:
        slices_by_study[row["study_id"]] += 1
    if file_studies != set(slices_by_study):
        raise ValueError("Filtered file and slice manifests do not contain the same studies.")
    if acquisition == "T101" and set(slices_by_study.values()) != {18}:
        raise ValueError("The T101 rerun requires exactly 18 selected slices per study.")
    requested_counts = (args.train_studies, args.calibration_studies, args.test_studies)
    if any(requested_counts):
        assignments = stratified_study_assignments(
            all_files,
            seed=args.seed,
            train_studies=args.train_studies,
            calibration_studies=args.calibration_studies,
            test_studies=args.test_studies,
        )
        all_files = apply_assignments(all_files, assignments)
        all_slices = apply_assignments(all_slices, assignments)

    write_csv(output_dir / "all_files.csv", all_files)
    write_csv(output_dir / "all_slices.csv", all_slices)
    for split in ["train", "calibration", "test"]:
        write_csv(output_dir / f"{split}_files.csv", [row for row in all_files if row["split"] == split])
        write_csv(output_dir / f"{split}_slices.csv", [row for row in all_slices if row["split"] == split])

    summary = split_summary(all_files, all_slices)
    summary.update(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "input_manifest_dir": str(input_dir),
            "output_dir": str(output_dir),
            "acquisition": acquisition,
            "grouping_unit": "study_id",
            "seed": int(args.seed) if any(requested_counts) else None,
            "requested_study_counts": (
                {
                    "train": int(args.train_studies),
                    "calibration": int(args.calibration_studies),
                    "test": int(args.test_studies),
                }
                if any(requested_counts)
                else None
            ),
            "stratification": (
                "official split x chronological study-id quartile"
                if any(requested_counts)
                else "inherited from input manifest"
            ),
            "num_total_studies": len({row["study_id"] for row in all_files}),
            "num_total_files": len(all_files),
            "num_total_slices": len(all_slices),
        }
    )
    with open(output_dir / "split_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    with open(output_dir / "README.md", "w", encoding="utf-8") as handle:
        handle.write(f"# M4Raw {acquisition} split manifest\n\n")
        handle.write(f"- Source manifest: `{input_dir}`\n")
        handle.write(f"- Acquisition: `{acquisition}`\n")
        handle.write("- Grouping unit: `study_id`\n")
        if any(requested_counts):
            handle.write(f"- Seed: `{args.seed}`\n")
            handle.write("- Stratification: official split x chronological study-id quartile\n")
        else:
            handle.write("- Split roles inherited from source manifest\n")
        handle.write(f"- Total studies: `{summary['num_total_studies']}`\n")
        handle.write(f"- Total files: `{summary['num_total_files']}`\n")
        handle.write(f"- Total slice-images: `{summary['num_total_slices']}`\n\n")
        handle.write("| split | studies | files | slice-images |\n")
        handle.write("| --- | ---: | ---: | ---: |\n")
        for split in ["train", "calibration", "test"]:
            data = summary["splits"][split]
            handle.write(f"| {split} | {data['num_studies']} | {data['num_files']} | {data['num_slices']} |\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

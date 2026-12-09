from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

project_root = Path(__file__).resolve().parents[3]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from mri.fastmri_io import FastMRIMetadata, inspect_fastmri_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan a local fastMRI H5 tree and summarize file size, acquisition labels, "
            "slice counts, and header-derived encoding metadata."
        )
    )
    parser.add_argument("--h5_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--acquisition",
        type=str,
        default="",
        help="Optional exact acquisition filter such as AXT2. Leave empty to summarize all labels.",
    )
    parser.add_argument(
        "--official_split",
        type=str,
        default="",
        help="Optional split label to attach to every file when scanning one downloaded split directory.",
    )
    parser.add_argument("--max_files", type=int, default=0)
    parser.add_argument("--follow_symlinks", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def iter_h5_files(root: Path, *, follow_symlinks: bool) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix == ".h5" else []
    pattern = "**/*.h5" if follow_symlinks else "*.h5"
    if follow_symlinks:
        return sorted(path for path in root.glob(pattern) if path.is_file())
    return sorted(path for path in root.rglob("*.h5") if path.is_file() and not path.is_symlink())


def maybe_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def field_strength(attrs: dict[str, Any]) -> str:
    for key in ("systemFieldStrength_T", "systemFieldStrength", "field_strength"):
        if key in attrs:
            return str(attrs[key])
    return ""


def metadata_to_row(metadata: FastMRIMetadata, root: Path, official_split: str) -> dict[str, Any]:
    encoding = metadata.encoding
    encoded = encoding.encoded_matrix
    recon = encoding.recon_matrix
    padding_left = encoding.padding_left
    padding_right = encoding.padding_right
    padding_count = ""
    if padding_left is not None and padding_right is not None:
        padding_count = int(padding_right) - int(padding_left) + 1

    return {
        "filename": metadata.path.name,
        "relative_path": metadata.path.relative_to(root).as_posix() if root.is_dir() else metadata.path.name,
        "official_split": official_split,
        "acquisition": metadata.acquisition,
        "field_strength": field_strength(metadata.attrs) or encoding.field_strength or "",
        "patient_id": metadata.attrs.get("patient_id", ""),
        "num_slices": metadata.num_slices,
        "num_coils": metadata.num_coils,
        "height": metadata.image_shape[0],
        "width": metadata.image_shape[1],
        "kspace_shape": "x".join(str(dim) for dim in metadata.kspace_shape),
        "kspace_dtype": metadata.kspace_dtype,
        "reconstruction_key": metadata.reconstruction_key or "",
        "reconstruction_shape": (
            "" if metadata.reconstruction_shape is None else "x".join(str(dim) for dim in metadata.reconstruction_shape)
        ),
        "reconstruction_dtype": metadata.reconstruction_dtype or "",
        "encoded_x": "" if encoded is None else encoded.x,
        "encoded_y": "" if encoded is None else encoded.y,
        "encoded_z": "" if encoded is None else encoded.z,
        "recon_x": "" if recon is None else recon.x,
        "recon_y": "" if recon is None else recon.y,
        "recon_z": "" if recon is None else recon.z,
        "padding_left": "" if padding_left is None else padding_left,
        "padding_right": "" if padding_right is None else padding_right,
        "padding_count": padding_count,
        "file_size_bytes": metadata.file_size_bytes,
        "file_size_gib": metadata.file_size_bytes / (1024**3),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["acquisition"]), str(row["field_strength"]), str(row["official_split"]))].append(row)

    output: list[dict[str, Any]] = []
    for (acquisition, strength, official_split), group in sorted(groups.items()):
        total_bytes = sum(int(row["file_size_bytes"]) for row in group)
        total_slices = sum(int(row["num_slices"]) for row in group)
        output.append(
            {
                "acquisition": acquisition,
                "field_strength": strength,
                "official_split": official_split,
                "num_files": len(group),
                "num_slices": total_slices,
                "total_size_gib": total_bytes / (1024**3),
                "mean_slices_per_file": total_slices / max(1, len(group)),
                "mean_size_mib_per_file": total_bytes / max(1, len(group)) / (1024**2),
                "mean_size_mib_per_slice": total_bytes / max(1, total_slices) / (1024**2),
            }
        )
    return output


def readme_lines(metadata: dict[str, Any], summary_rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "# fastMRI Dataset Scan",
        "",
        f"- H5 root: `{metadata['h5_root']}`",
        f"- Acquisition filter: `{metadata['acquisition'] or 'all'}`",
        f"- Files scanned: `{metadata['num_files']}`",
        f"- Slices scanned: `{metadata['num_slices']}`",
        f"- Total size GiB: `{metadata['total_size_gib']:.2f}`",
        "",
        "## Acquisition Summary",
        "",
        "| acquisition | field strength | official split | files | slices | total GiB | MiB/file | MiB/slice |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['acquisition'] or '(missing)'} | {row['field_strength'] or '(missing)'} | "
            f"{row['official_split'] or '(unspecified)'} | {row['num_files']} | {row['num_slices']} | "
            f"{row['total_size_gib']:.2f} | {row['mean_size_mib_per_file']:.2f} | "
            f"{row['mean_size_mib_per_slice']:.2f} |"
        )
    return lines


def main() -> None:
    args = parse_args()
    h5_root = Path(args.h5_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = iter_h5_files(h5_root, follow_symlinks=bool(args.follow_symlinks))
    if int(args.max_files) > 0:
        paths = paths[: int(args.max_files)]
    if not paths:
        raise RuntimeError(f"No .h5 files found under {h5_root}.")

    file_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for idx, path in enumerate(paths):
        try:
            metadata = inspect_fastmri_file(path)
            if args.acquisition and metadata.acquisition != args.acquisition:
                continue
            file_rows.append(metadata_to_row(metadata, h5_root, str(args.official_split)))
        except Exception as exc:  # noqa: BLE001 - data scout should keep scanning other files.
            errors.append({"path": str(path), "error": repr(exc)})
        if (idx + 1) % 100 == 0 or idx + 1 == len(paths):
            print(f"scanned {idx + 1}/{len(paths)} files", flush=True)

    if not file_rows:
        raise RuntimeError(f"No files matched acquisition={args.acquisition!r}. Errors: {len(errors)}")

    summary_rows = summarize(file_rows)
    total_bytes = sum(int(row["file_size_bytes"]) for row in file_rows)
    total_slices = sum(int(row["num_slices"]) for row in file_rows)
    run_metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "h5_root": str(h5_root),
        "output_dir": str(output_dir),
        "acquisition": str(args.acquisition),
        "official_split": str(args.official_split),
        "max_files": int(args.max_files),
        "num_files": len(file_rows),
        "num_slices": total_slices,
        "total_size_bytes": total_bytes,
        "total_size_gib": total_bytes / (1024**3),
        "num_errors": len(errors),
    }

    write_csv(output_dir / "fastmri_files.csv", file_rows)
    write_csv(output_dir / "fastmri_acquisition_summary.csv", summary_rows)
    write_csv(output_dir / "fastmri_scan_errors.csv", errors)
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, indent=2)
    (output_dir / "README.md").write_text(
        "\n".join(readme_lines(run_metadata, summary_rows)) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_metadata, indent=2))


if __name__ == "__main__":
    main()

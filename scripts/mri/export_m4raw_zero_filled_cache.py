from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

project_root = Path(__file__).resolve().parents[2]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from mri.io import inspect_m4raw_file, read_m4raw_slice
from mri.learned import (
    ENTROPY_16BIN_DEFINITION,
    FEATURE_NAMES,
    build_m4raw_sampling_mask,
    image_features,
    monotone_loss_envelope,
    one_step_fourier_residuals_from_masks,
    resolve_h5_path,
    resolve_theta_grid,
)
from mri.masks import active_phase_column_bounds
from mri.ops import robust_normalize_image, zero_filled_reconstruction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export the M4Raw zero-filled RSS baseline cache "
            "from grouped file manifests."
        )
    )
    parser.add_argument("--manifest_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--h5_root",
        type=str,
        default="",
        help="Optional existing H5 cache. When set, read it directly instead of extracting source zips.",
    )
    parser.add_argument("--splits", nargs="+", default=["calibration", "test"])
    parser.add_argument("--theta_min", type=float, default=0.04)
    parser.add_argument("--theta_max", type=float, default=1.0)
    parser.add_argument("--theta_step", type=float, default=0.02)
    parser.add_argument(
        "--theta_counts",
        type=str,
        default="16,20,24,28,32,36,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,165,170,175,180,185,190,195",
        help="Optional comma-separated acquired-line counts for active-support masks, e.g. 16,20,...,195.",
    )
    parser.add_argument(
        "--theta_count_denominator",
        type=int,
        default=195,
        help="Denominator used to convert theta_counts to theta_grid values.",
    )
    parser.add_argument("--center_fraction", type=float, default=0.08)
    parser.add_argument("--mask_seed", type=int, default=0)
    parser.add_argument("--mask_order", type=str, default="low_to_high", choices=["low_to_high"])
    parser.add_argument("--mask_mode", type=str, default="active_support", choices=["active_support"])
    parser.add_argument("--active_threshold", type=float, default=1e-8)
    parser.add_argument("--lag_window", type=int, default=3)
    parser.add_argument("--max_calibration_slices", type=int, default=0)
    parser.add_argument("--max_test_slices", type=int, default=0)
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=20260723,
        help="If >0, shuffle selected rows within each split before applying max_*_slices.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--write_h5_cache", action="store_true", help="Keep extracted H5 files under output_dir/h5.")
    return parser.parse_args()


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_theta_grid(theta_min: float, theta_max: float, theta_step: float) -> np.ndarray:
    values = np.arange(theta_min, theta_max + 0.5 * theta_step, theta_step, dtype=np.float32)
    values[-1] = np.float32(theta_max)
    return np.unique(np.clip(values, theta_min, theta_max)).astype(np.float32)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def split_limit(split: str, args: argparse.Namespace) -> int:
    if split == "calibration":
        return int(args.max_calibration_slices)
    if split == "test":
        return int(args.max_test_slices)
    return 0


def load_selected_slices(manifest_dir: Path, splits: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in splits:
        path = manifest_dir / f"{split}_slices.csv"
        split_rows = read_csv(path)
        if int(args.sample_seed) > 0:
            rng = random.Random(int(args.sample_seed) + sum(ord(ch) for ch in split))
            rng.shuffle(split_rows)
        limit = split_limit(split, args)
        if limit > 0:
            split_rows = split_rows[:limit]
        rows.extend(split_rows)

    normalized: list[dict[str, Any]] = []
    for image_id, row in enumerate(rows):
        item = dict(row)
        item["image_id"] = image_id
        item["split_role"] = item.pop("split")
        item["dataset_name"] = f"m4raw_{item['split_role']}"
        item["slice_index"] = int(item["slice_index"])
        normalized.append(item)
    return normalized


def l1_value(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(a - b)).item())


def mse_value(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.mean((a - b) ** 2).item())


def extract_member(
    archive_cache: dict[str, zipfile.ZipFile],
    source_zip: str,
    source_member: str,
    target_path: Path,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    archive = archive_cache.get(source_zip)
    if archive is None:
        archive = zipfile.ZipFile(source_zip)
        archive_cache[source_zip] = archive
    with archive.open(source_member) as src, open(target_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return target_path


def close_archives(archive_cache: dict[str, zipfile.ZipFile]) -> None:
    for archive in archive_cache.values():
        archive.close()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    manifest_dir = Path(args.manifest_dir)
    output_dir = Path(args.output_dir)
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    h5_dir = output_dir / "h5"
    h5_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    theta_grid, theta_counts = resolve_theta_grid(
        theta_min=args.theta_min,
        theta_max=args.theta_max,
        theta_step=args.theta_step,
        theta_counts=args.theta_counts,
        theta_count_denominator=args.theta_count_denominator,
    )
    slice_rows = load_selected_slices(manifest_dir, args.splits, args)
    if not slice_rows:
        raise RuntimeError("No slice rows selected.")

    num_images = len(slice_rows)
    num_steps = len(theta_grid)
    num_features = len(FEATURE_NAMES)

    target_features = np.zeros((num_images, num_features), dtype=np.float32)
    input_features = np.zeros((num_images, num_steps, num_features), dtype=np.float32)
    recon_features = np.zeros((num_images, num_steps, num_features), dtype=np.float32)
    loss_l1 = np.zeros((num_images, num_steps), dtype=np.float32)
    loss_mse = np.zeros((num_images, num_steps), dtype=np.float32)
    loss_weighted = np.zeros((num_images, num_steps), dtype=np.float32)
    input_recon_l1 = np.zeros((num_images, num_steps), dtype=np.float32)
    input_recon_mse = np.zeros((num_images, num_steps), dtype=np.float32)
    pairwise_recon_l1 = np.zeros((num_images, num_steps, num_steps), dtype=np.float32)
    pairwise_recon_mse = np.zeros((num_images, num_steps, num_steps), dtype=np.float32)
    horizontal_one_step_residual = np.zeros((num_images, num_steps), dtype=np.float32)

    sampled_fractions = np.zeros((num_steps,), dtype=np.float32)
    active_support_start = np.zeros((num_images,), dtype=np.int32)
    active_support_end = np.zeros((num_images,), dtype=np.int32)
    active_support_count = np.zeros((num_images,), dtype=np.int32)
    manifest_rows: list[dict[str, Any]] = []
    archive_cache: dict[str, zipfile.ZipFile] = {}
    per_file_counts: dict[tuple[str, str], int] = defaultdict(int)
    temp_dir_context = tempfile.TemporaryDirectory(prefix="m4raw_h5_")
    temp_dir = Path(temp_dir_context.name)

    try:
        print(f"output_dir={output_dir}")
        print(f"device={device}")
        print(f"images={num_images} theta_steps={num_steps}")
        for image_id, row in enumerate(slice_rows):
            source_zip = row["source_zip"]
            source_member = row["source_member"]
            filename = row["filename"]
            if args.h5_root:
                h5_path = resolve_h5_path(row, args.h5_root)
            else:
                extract_root = h5_dir if args.write_h5_cache else temp_dir
                h5_path = extract_member(
                    archive_cache,
                    source_zip=source_zip,
                    source_member=source_member,
                    target_path=extract_root / filename,
                )
            sample = read_m4raw_slice(h5_path, int(row["slice_index"]))
            kspace = torch.from_numpy(sample["kspace"]).to(device)
            support_start, support_end, support_count = active_phase_column_bounds(
                sample["kspace"],
                relative_threshold=args.active_threshold,
            )
            active_support_start[image_id] = int(support_start)
            active_support_end[image_id] = int(support_end)
            active_support_count[image_id] = int(support_count)
            target = robust_normalize_image(torch.as_tensor(sample["reconstruction_rss"], dtype=torch.float32)).to(device)
            target_features[image_id] = image_features(target)

            recons: list[torch.Tensor] = []
            masks: list[np.ndarray] = []
            for step, theta in enumerate(theta_grid):
                mask = build_m4raw_sampling_mask(
                    sample["kspace"],
                    float(theta),
                    mode=args.mask_mode,
                    center_fraction=args.center_fraction,
                    seed=args.mask_seed,
                    order_mode=args.mask_order,
                    active_threshold=args.active_threshold,
                )
                masks.append(mask)
                if image_id == 0:
                    sampled_fractions[step] = float(np.mean(mask))
                recon = robust_normalize_image(zero_filled_reconstruction(kspace, mask, device=device)).to(device)
                recons.append(recon)
                loss_l1[image_id, step] = l1_value(recon, target)
                loss_mse[image_id, step] = mse_value(recon, target)
                loss_weighted[image_id, step] = loss_l1[image_id, step]
                input_features[image_id, step] = image_features(recon)
                recon_features[image_id, step] = input_features[image_id, step]

            for step in range(num_steps):
                current = recons[step]
                input_recon_l1[image_id, step] = 0.0
                input_recon_mse[image_id, step] = 0.0
                for lag in range(1, min(args.lag_window, step) + 1):
                    past = recons[step - lag]
                    pairwise_recon_l1[image_id, step, step - lag] = l1_value(current, past)
                    pairwise_recon_l1[image_id, step - lag, step] = pairwise_recon_l1[image_id, step, step - lag]
                    pairwise_recon_mse[image_id, step, step - lag] = mse_value(current, past)
                    pairwise_recon_mse[image_id, step - lag, step] = pairwise_recon_mse[image_id, step, step - lag]
            horizontal_one_step_residual[image_id] = one_step_fourier_residuals_from_masks(
                target,
                recons,
                masks,
            )

            manifest_rows.append(
                {
                    "image_id": image_id,
                    "dataset_name": row["dataset_name"],
                    "split_role": row["split_role"],
                    "dataset_pos": per_file_counts[(row["split_role"], filename)],
                    "source_split": row["official_split"],
                    "source_index": row["slice_index"],
                    "label": row["acquisition"],
                    "label_name": row["acquisition"],
                    "study_id": row["study_id"],
                    "filename": filename,
                    "slice_index": row["slice_index"],
                    "source_zip": source_zip,
                    "source_member": source_member,
                }
            )
            per_file_counts[(row["split_role"], filename)] += 1
            if (image_id + 1) % 50 == 0 or image_id + 1 == num_images:
                elapsed = time.perf_counter() - start
                print(f"processed {image_id + 1}/{num_images} images in {elapsed:.1f}s", flush=True)
            if not args.h5_root and not args.write_h5_cache and h5_path.parent == temp_dir:
                try:
                    h5_path.unlink()
                except FileNotFoundError:
                    pass

        np.save(cache_dir / "theta_grid.npy", theta_grid)
        if theta_counts is not None:
            np.save(cache_dir / "theta_counts.npy", theta_counts)
        np.save(cache_dir / "sampled_fractions.npy", sampled_fractions)
        np.save(cache_dir / "active_support_start.npy", active_support_start)
        np.save(cache_dir / "active_support_end.npy", active_support_end)
        np.save(cache_dir / "active_support_count.npy", active_support_count)
        np.save(cache_dir / "target_features.npy", target_features)
        np.save(cache_dir / "input_features.npy", input_features)
        np.save(cache_dir / "recon_features.npy", recon_features)
        np.save(cache_dir / "loss_l1.npy", loss_l1)
        np.save(cache_dir / "loss_mse.npy", loss_mse)
        np.save(cache_dir / "loss_weighted.npy", loss_weighted)
        np.save(cache_dir / "loss_mono.npy", monotone_loss_envelope(loss_l1))
        np.save(cache_dir / "input_recon_l1.npy", input_recon_l1)
        np.save(cache_dir / "input_recon_mse.npy", input_recon_mse)
        np.save(cache_dir / "pairwise_recon_l1.npy", pairwise_recon_l1)
        np.save(cache_dir / "pairwise_recon_mse.npy", pairwise_recon_mse)
        np.save(
            cache_dir / "horizontal_one_step_residual.npy",
            horizontal_one_step_residual,
        )
        write_csv(cache_dir / "manifest.csv", manifest_rows)
        with open(cache_dir / "feature_names.json", "w", encoding="utf-8") as handle:
            json.dump({"feature_names": FEATURE_NAMES}, handle, indent=2)

        split_counts: dict[str, int] = defaultdict(int)
        for row in manifest_rows:
            split_counts[row["split_role"]] += 1
        metadata = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv),
            "manifest_dir": str(manifest_dir),
            "h5_root": str(args.h5_root),
            "output_dir": str(output_dir),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "num_images": num_images,
            "num_steps": num_steps,
            "split_counts": dict(sorted(split_counts.items())),
            "theta_grid": theta_grid.tolist(),
            "theta_counts": None if theta_counts is None else theta_counts.tolist(),
            "theta_count_denominator": None if theta_counts is None else int(args.theta_count_denominator),
            "sampled_fractions": sampled_fractions.tolist(),
            "center_fraction": args.center_fraction,
            "mask_seed": args.mask_seed,
            "mask_order": args.mask_order,
            "mask_mode": args.mask_mode,
            "active_threshold": args.active_threshold,
            "active_support_count_summary": {
                "min": int(np.min(active_support_count)),
                "max": int(np.max(active_support_count)),
                "mean": float(np.mean(active_support_count)),
            },
            "sample_seed": int(args.sample_seed),
            "lag_window": args.lag_window,
            "feature_names": FEATURE_NAMES,
            "entropy_16bin_definition": ENTROPY_16BIN_DEFINITION,
            "loss_mono_source": "cumulative minimum of loss_l1 along increasing theta",
            "horizontal_one_step_residual": "For step s>=1, FFT-shifted residual target - recon(theta_{s-1}) restricted to columns newly added by mask_s over mask_{s-1}, divided by H*W.",
            "checkpoint_config": {
                "source": "zero_filled_rss",
                "condition_mode": "none",
                "physics_mode": "m4raw_cartesian",
            },
            "elapsed_sec": time.perf_counter() - start,
        }
        with open(cache_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False)
        with open(output_dir / "README.md", "w", encoding="utf-8") as handle:
            handle.write("# M4Raw zero-filled RSS cache\n\n")
            handle.write(f"- Images: `{num_images}`\n")
            handle.write(f"- Theta steps: `{num_steps}`\n")
            handle.write(f"- Split counts: `{metadata['split_counts']}`\n")
            handle.write(f"- Elapsed seconds: `{metadata['elapsed_sec']:.2f}`\n")
        print("SUMMARY")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
    finally:
        close_archives(archive_cache)
        temp_dir_context.cleanup()


if __name__ == "__main__":
    main()

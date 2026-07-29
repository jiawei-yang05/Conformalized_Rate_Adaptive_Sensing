from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.append(str(src_path))

from hv_residuals import compute_mri_next_band_residuals
from trajectory_cache import build_input_stack, load_grayscale_tensor, load_model, read_json, read_manifest_rows, write_json
from trajectory_features import get_condition_kwargs_from_config, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Section-4 horizontal next-band residuals for an existing trajectory cache."
    )
    parser.add_argument("--cache_dir", type=str, required=True, help="Path to a cache directory or its parent study dir.")
    parser.add_argument(
        "--output_path",
        type=str,
        default="",
        help="Output .npy path. Defaults to cache/horizontal_one_step_residual.npy for full exports.",
    )
    parser.add_argument("--max_images", type=int, default=0, help="Optional smoke limit. Requires explicit --output_path.")
    parser.add_argument("--start_index", type=int, default=0, help="0-based manifest row offset for smoke exports.")
    parser.add_argument("--max_residual_step", type=int, default=10, help="Export residual steps 0..N.")
    parser.add_argument("--seed_from_path", type=str, default="", help="Optional existing residual .npy/.partial.npy used to seed matching prefix rows.")
    parser.add_argument("--seed_completed_rows", type=int, default=-1, help="Rows to copy from seed. Default infers from the seed partial json or the seed shape.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted .partial.npy export.")
    parser.add_argument("--checkpoint_every", type=int, default=100)
    parser.add_argument("--image_batch_size", type=int, default=1, help="Number of images to process per model forward group.")
    parser.add_argument("--device", type=str, default="", help="Optional torch device override, e.g. cpu.")
    return parser.parse_args()


def resolve_cache_dir(path_text: str) -> Path:
    path = Path(path_text).expanduser().resolve()
    if (path / "metadata.json").exists() and (path / "manifest.csv").exists():
        return path
    if (path / "cache" / "metadata.json").exists() and (path / "cache" / "manifest.csv").exists():
        return path / "cache"
    raise FileNotFoundError(f"Could not find metadata.json and manifest.csv under {path} or {path / 'cache'}.")


def infer_seed_completed_rows(seed_path: Path) -> int | None:
    if seed_path.name.endswith(".partial.npy"):
        progress_path = seed_path.with_name(seed_path.name[: -len(".partial.npy")] + ".partial.json")
        if progress_path.exists():
            return int(read_json(progress_path)["completed_rows"])
    return None


def main() -> None:
    args = parse_args()
    cache_dir = resolve_cache_dir(args.cache_dir)
    metadata = read_json(cache_dir / "metadata.json")
    manifest_rows = read_manifest_rows(cache_dir / "manifest.csv")
    theta_grid = np.load(cache_dir / "theta_grid.npy").astype(np.float64)

    max_images = int(args.max_images)
    start_index = int(args.start_index)
    if start_index < 0:
        raise ValueError(f"start_index must be nonnegative, got {start_index}.")
    if max_images < 0:
        raise ValueError(f"max_images must be nonnegative, got {max_images}.")
    if start_index >= len(manifest_rows):
        raise ValueError(f"start_index {start_index} is outside manifest length {len(manifest_rows)}.")
    if int(args.max_residual_step) < 0:
        raise ValueError(f"max_residual_step must be nonnegative, got {args.max_residual_step}.")
    full_num_steps = int(theta_grid.shape[0])
    residual_num_steps = full_num_steps
    if int(args.max_residual_step) > 0:
        residual_num_steps = min(full_num_steps, int(args.max_residual_step) + 1)
    residual_theta_grid = theta_grid[:residual_num_steps]

    is_partial = max_images > 0 or start_index > 0
    if args.output_path:
        output_path = Path(args.output_path).expanduser().resolve()
    else:
        if is_partial:
            raise ValueError("Partial exports require an explicit --output_path so they are not mistaken for full cache arrays.")
        output_path = cache_dir / "horizontal_one_step_residual.npy"
    sidecar_path = output_path.with_suffix(".json")
    partial_path = output_path.with_suffix(".partial.npy")
    progress_path = output_path.with_suffix(".partial.json")

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")
    if int(args.checkpoint_every) <= 0:
        raise ValueError(f"checkpoint_every must be positive, got {args.checkpoint_every}.")
    image_batch_size = int(args.image_batch_size)
    if image_batch_size <= 0:
        raise ValueError(f"image_batch_size must be positive, got {image_batch_size}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    end_index = len(manifest_rows) if max_images <= 0 else min(len(manifest_rows), start_index + max_images)
    selected_rows = manifest_rows[start_index:end_index]
    if not selected_rows:
        raise RuntimeError("No manifest rows selected for export.")

    device = torch.device(args.device) if args.device else get_device()
    model, model_path, config = load_model(project_root, str(metadata["exp_name"]), device)
    condition_kwargs = get_condition_kwargs_from_config(config)
    if condition_kwargs["physics_mode"] != "mri":
        raise ValueError(
            "Horizontal next-band residual export currently supports "
            f"physics_mode='mri', got {condition_kwargs['physics_mode']!r}."
        )

    expected_shape = (len(selected_rows), residual_num_steps)
    completed_rows = 0
    if args.resume and partial_path.exists() and progress_path.exists():
        progress = read_json(progress_path)
        completed_rows = int(progress["completed_rows"])
        residual_matrix = np.load(partial_path, mmap_mode="r+")
        if residual_matrix.shape != expected_shape or residual_matrix.dtype != np.float32:
            raise ValueError(
                f"Partial array has shape/dtype {residual_matrix.shape}/{residual_matrix.dtype}; "
                f"expected {expected_shape}/float32."
            )
        if completed_rows < 0 or completed_rows > len(selected_rows):
            raise ValueError(f"Invalid completed_rows={completed_rows} in {progress_path}.")
    else:
        if partial_path.exists() or progress_path.exists():
            raise FileExistsError(
                f"Partial export exists at {partial_path} or {progress_path}. Use --resume or remove it explicitly."
            )
        residual_matrix = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.float32,
            shape=expected_shape,
        )
        write_json(
            progress_path,
            {
                "output_path": str(output_path),
                "partial_path": str(partial_path),
                "start_index": start_index,
                "num_images": len(selected_rows),
                "num_steps": int(residual_num_steps),
                "full_num_steps": int(full_num_steps),
                "max_residual_step": int(residual_num_steps - 1),
                "completed_rows": 0,
            },
        )
        if args.seed_from_path:
            if start_index != 0:
                raise ValueError("Seeding from an existing residual cache currently requires start_index=0.")
            seed_path = Path(args.seed_from_path).expanduser().resolve()
            if not seed_path.exists():
                raise FileNotFoundError(f"Seed residual path does not exist: {seed_path}")
            seed = np.load(seed_path, mmap_mode="r")
            if seed.ndim != 2:
                raise ValueError(f"Seed residual array must be 2D, got shape {seed.shape}.")
            if seed.shape[0] < len(selected_rows):
                raise ValueError(f"Seed residual rows {seed.shape[0]} are fewer than selected rows {len(selected_rows)}.")
            if seed.shape[1] < residual_num_steps:
                raise ValueError(f"Seed residual columns {seed.shape[1]} are fewer than required {residual_num_steps}.")
            seed_rows = int(args.seed_completed_rows)
            if seed_rows < 0:
                inferred_rows = infer_seed_completed_rows(seed_path)
                seed_rows = int(seed.shape[0] if inferred_rows is None else inferred_rows)
            seed_rows = min(seed_rows, len(selected_rows))
            if seed_rows < 0:
                raise ValueError(f"Invalid seed row count: {seed_rows}")
            if seed_rows > 0:
                residual_matrix[:seed_rows] = seed[:seed_rows, :residual_num_steps]
                residual_matrix.flush()
            completed_rows = seed_rows
            write_json(
                progress_path,
                {
                    "output_path": str(output_path),
                    "partial_path": str(partial_path),
                    "start_index": start_index,
                    "num_images": len(selected_rows),
                    "num_steps": int(residual_num_steps),
                    "full_num_steps": int(full_num_steps),
                    "max_residual_step": int(residual_num_steps - 1),
                    "completed_rows": int(completed_rows),
                    "seed_from_path": str(seed_path),
                    "seed_completed_rows": int(seed_rows),
                },
            )
    print(f"Cache: {cache_dir}")
    print(f"Rows: {start_index}..{end_index - 1} ({len(selected_rows)} images)")
    print(f"Theta steps: {full_num_steps}")
    print(f"Residual steps: 0..{residual_num_steps - 1}")
    print(f"Model: {model_path}")
    print(f"Device: {device}")
    print(f"Output: {output_path}")
    print(f"Resume row: {completed_rows}")
    print(f"Image batch size: {image_batch_size}")

    progress_bar = tqdm(total=len(selected_rows), initial=completed_rows, desc="HV residuals")
    next_checkpoint_row = ((completed_rows // int(args.checkpoint_every)) + 1) * int(args.checkpoint_every)
    for batch_start in range(completed_rows, len(selected_rows), image_batch_size):
        batch_rows = selected_rows[batch_start : batch_start + image_batch_size]
        input_batches: list[torch.Tensor] = []
        clean_arrays: list[np.ndarray] = []
        trajectory_arrays: list[np.ndarray] = []

        for manifest_row in batch_rows:
            clean_img = load_grayscale_tensor(project_root / manifest_row["target_relpath"], device)
            trajectory = torch.load(project_root / manifest_row["trajectory_relpath"], map_location=device)
            input_batch, _, _ = build_input_stack(clean_img, trajectory, residual_theta_grid, **condition_kwargs)
            input_batches.append(input_batch)
            clean_arrays.append(clean_img.squeeze(0).detach().cpu().numpy().astype(np.float32))
            trajectory_arrays.append(trajectory.detach().cpu().numpy().astype(np.int64))

        with torch.no_grad():
            recon_batch = torch.clamp(model(torch.cat(input_batches, dim=0)), 0.0, 1.0)
        recon_np_all = recon_batch.squeeze(1).detach().cpu().numpy().astype(np.float32)

        recon_offset = 0
        for batch_offset, input_batch in enumerate(input_batches):
            num_steps = int(input_batch.shape[0])
            recon_np = recon_np_all[recon_offset : recon_offset + num_steps]
            recon_offset += num_steps
            residual_matrix[batch_start + batch_offset] = compute_mri_next_band_residuals(
                clean_arrays[batch_offset],
                recon_np,
                trajectory_arrays[batch_offset],
                residual_theta_grid,
            )

        rows_done = batch_start + len(batch_rows)
        progress_bar.update(len(batch_rows))
        if rows_done >= next_checkpoint_row or rows_done == len(selected_rows):
            residual_matrix.flush()
            write_json(
                progress_path,
                {
                    "output_path": str(output_path),
                    "partial_path": str(partial_path),
                    "start_index": start_index,
                    "num_images": len(selected_rows),
                    "num_steps": int(theta_grid.shape[0]),
                    "full_num_steps": int(full_num_steps),
                    "max_residual_step": int(residual_num_steps - 1),
                    "completed_rows": rows_done,
                },
            )
            while next_checkpoint_row <= rows_done:
                next_checkpoint_row += int(args.checkpoint_every)
    progress_bar.close()

    residual_matrix.flush()
    del residual_matrix
    os.replace(partial_path, output_path)
    sidecar = {
        "cache_dir": str(cache_dir),
        "output_path": str(output_path),
        "residual_name": output_path.stem,
        "is_partial": bool(is_partial),
        "start_index": start_index,
        "num_images": int(expected_shape[0]),
        "num_steps": int(expected_shape[1]),
        "full_num_steps": int(full_num_steps),
        "max_residual_step": int(residual_num_steps - 1),
        "manifest_image_ids": [int(row["image_id"]) for row in selected_rows],
        "exp_name": metadata.get("exp_name"),
        "model_path": str(model_path),
        "theta_grid_mode": metadata.get("theta_grid_mode"),
        "theta_grid": residual_theta_grid.tolist(),
        "full_theta_grid": theta_grid.tolist(),
        "definition": "step s>=1 uses FFT-shifted residual clean - recon(theta_{s-1}) on newly acquired MRI columns trajectory[keep_{s-1}:keep_s], divided by H*W",
        "command": " ".join(sys.argv),
    }
    write_json(sidecar_path, sidecar)
    progress_path.unlink()
    print(json.dumps({key: sidecar[key] for key in ["is_partial", "num_images", "num_steps", "output_path"]}, indent=2))


if __name__ == "__main__":
    main()

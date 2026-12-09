"""Export resumable, independently verifiable T101 m38 CoRAS feature stages."""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from coras.storage import run_directory, save, sha256, write_json


COUNTS = np.array([16, 20, 24, 28, 32, 36, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85,
                   90, 95, *range(100, 196, 5)], dtype=np.int32)
THETA = COUNTS.astype(np.float32) / np.float32(195)
DEFAULT_STOPS = (17, 38)
MAP_START = 3


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
SIDE = 256


def packed_surprisal(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    bins = np.minimum((np.clip(image, 0, 1) * 16).astype(np.uint8), 15)
    probabilities = np.bincount(bins.ravel(), minlength=16) / bins.size
    active = probabilities > 0
    values = -np.log(probabilities[active]) / np.log(16.0)
    table = np.zeros(16, dtype=np.float32)
    table[active] = values
    return bins, table, float(probabilities[active] @ values)


def load_base(raw: Path, learned: Path, limit: int) -> tuple[list[dict], dict, dict]:
    files = ("manifest.csv", "theta_counts.npy", "theta_grid.npy", "loss_mse.npy")
    fingerprints = {
        role: {name: sha256(root / name) for name in names}
        for role, root, names in (
            ("raw", raw, files),
            ("learned", learned, files + ("target_features.npy", "hv_one_step_residual.npy", "metadata.json")),
        )
    }
    if fingerprints["raw"]["manifest.csv"] != fingerprints["learned"]["manifest.csv"]:
        raise ValueError("Raw and learned manifests must have identical ordered rows")
    for root in (raw, learned):
        np.testing.assert_array_equal(np.load(root / "theta_counts.npy"), COUNTS)
        np.testing.assert_allclose(np.load(root / "theta_grid.npy"), THETA, rtol=1e-7, atol=0)
    metadata = json.loads((learned / "metadata.json").read_text())
    if (metadata["mask_mode"], metadata["mask_order"], metadata["checkpoint_epoch"]) != (
        "active_support", "low_to_high", 15
    ):
        raise ValueError("Expected the original low-to-high T101 m38 epoch-15 cache")
    all_rows = read_rows(learned / "manifest.csv")
    if [int(row["image_id"]) for row in all_rows] != list(range(len(all_rows))):
        raise ValueError("Cache image IDs do not match its ordered rows")
    roles = ("calibration", "test")
    grouped = [[row for row in all_rows if row["split_role"] == role] for role in roles]
    if [len(rows) for rows in grouped] != [540, 1008]:
        raise ValueError("Expected the frozen split of 540 calibration and 1,008 test slices")
    rows = sorted(
        [row for group in grouped for row in (group[:limit] if limit else group)],
        key=lambda row: int(row["image_id"]),
    )
    ids = np.array([int(row["image_id"]) for row in rows], dtype=np.int32)
    base = {
        "row_ids": ids,
        "study_id": np.array([row["study_id"] for row in rows]),
        "filename": np.array([row["filename"] for row in rows]),
        "slice_index": np.array([int(row["slice_index"]) for row in rows], dtype=np.int32),
        "split_role": np.array([row["split_role"] for row in rows]),
        "theta_counts": COUNTS,
        "theta_grid": THETA,
        "raw_loss_mse": np.load(raw / "loss_mse.npy")[ids],
        "legacy_learned_loss_mse": np.load(learned / "loss_mse.npy")[ids],
        "true_entropy": np.load(learned / "target_features.npy")[ids, 4],
        "legacy_one_step": np.load(learned / "hv_one_step_residual.npy")[ids],
    }
    return rows, base, fingerprints


def reconstruct_chunk(rows: list[dict], start: int, stop: int, h5_root: Path, model, device) -> dict:
    import torch
    from export_m4raw_learned_cache import (
        build_m4raw_sampling_mask, make_model_input, read_m4raw_slice,
        resolve_h5_path, robust_normalize_image, zero_filled_reconstruction,
    )

    steps = np.arange(start, stop, dtype=np.int32)
    map_steps = steps[steps >= MAP_START]
    shape = (len(rows), len(steps))
    result = {
        "row_ids": np.array([int(row["image_id"]) for row in rows], dtype=np.int32),
        "steps": steps,
        "map_steps": map_steps,
        "one_step": np.full(shape, np.nan, dtype=np.float32),
        "two_step": np.full(shape, np.nan, dtype=np.float32),
        "learned_loss_mse": np.empty(shape, dtype=np.float32),
        "recon_entropy": np.empty(shape, dtype=np.float32),
        "surprisal_bins": np.empty((len(rows), len(map_steps), SIDE, SIDE), dtype=np.uint8),
        "surprisal_table": np.empty((len(rows), len(map_steps), 16), dtype=np.float32),
    }
    with torch.inference_mode():
        for idx, row in enumerate(rows):
            sample = read_m4raw_slice(resolve_h5_path(row, h5_root), int(row["slice_index"]))
            kspace = torch.from_numpy(sample["kspace"]).to(device)
            target = robust_normalize_image(torch.from_numpy(sample["reconstruction_rss"])).to(device)
            previous_mask = None
            errors = deque(maxlen=2)
            # The two boundary reconstructions are cheap to replay and keep each stage numeric.
            for step in range(max(0, start - 2), stop):
                theta = float(THETA[step])
                mask = build_m4raw_sampling_mask(sample["kspace"], theta, mode="active_support",
                                                 order_mode="low_to_high").astype(bool)
                if not np.array_equal(np.flatnonzero(mask), expected_columns(step)):
                    raise ValueError(f"Unexpected T101 mask for cache row {row['image_id']} at step {step}")
                zero_filled = robust_normalize_image(zero_filled_reconstruction(kspace, mask))
                recon = model(make_model_input(zero_filled, mask, theta).unsqueeze(0))[0, 0]
                error = target - recon
                if step >= start:
                    col = step - start
                    if previous_mask is not None:
                        added = np.flatnonzero(mask & ~previous_mask)
                        for lag, previous in enumerate(reversed(errors), start=1):
                            energy = previous[:, added].abs().square().sum() / (SIDE * SIDE)
                            result[("one_step", "two_step")[lag - 1]][idx, col] = energy.item()
                    bins, table, entropy = packed_surprisal(recon.cpu().numpy())
                    result["learned_loss_mse"][idx, col] = error.square().mean().item()
                    result["recon_entropy"][idx, col] = entropy
                    if step >= MAP_START:
                        map_col = step - max(start, MAP_START)
                        result["surprisal_bins"][idx, map_col] = bins
                        result["surprisal_table"][idx, map_col] = table
                if step + 1 < stop:
                    errors.append(torch.fft.fftshift(torch.fft.fft2(error, norm="ortho")))
                previous_mask = mask
    return result


def expected_columns(step: int) -> np.ndarray:
    # Original masks are center-out on the 195-column support [30, 224],
    # with the lower column acquired first at equal distance from the center.
    count = int(COUNTS[step])
    return np.arange(127 - count // 2, 127 + (count + 1) // 2)


def verify_file(root: Path, receipt: dict) -> None:
    path = root / receipt["file"]
    if sha256(path) != receipt["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")


def verify_stage(root: Path, stop: int) -> dict:
    path = root / f"stage-{stop:02d}.json"
    stage = json.loads(path.read_text())
    if stage["stop"] != stop:
        raise ValueError(f"Unexpected stage endpoint in {path}")
    if stage["start"]:
        verify_stage(root, stage["start"])
    for receipt in (stage["protocol"], stage["base"], *stage["chunks"]):
        verify_file(root, receipt)
    return stage


def receipt(root: Path, path: Path) -> dict:
    return {"file": path.relative_to(root).as_posix(), "sha256": sha256(path)}


def export(args) -> None:
    import torch
    from export_m4raw_learned_cache import load_model, resolve_h5_path

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rows, base, inputs = load_base(args.raw_cache, args.learned_cache, args.per_role_limit)
    staged_files = {resolve_h5_path(row, args.h5_root).resolve() for row in rows}
    protocol = {
        "format": 1,
        "stops": list(DEFAULT_STOPS),
        "map_start": MAP_START,
        "inputs": inputs,
        "h5_files": {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in sorted(staged_files)},
        "checkpoint": sha256(args.checkpoint),
        "device": str(device),
        "threads": args.threads,
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
        "chunk_rows": args.chunk_rows,
        "row_ids": base["row_ids"].tolist(),
        "code": {
            path.relative_to(PROJECT).as_posix(): sha256(path)
            for path in [
                Path(__file__).resolve(), Path(__file__).with_name("export_m4raw_learned_cache.py"),
                *(PROJECT / "src/mri").glob("*.py"), *(PROJECT / "src").glob("unet*.py"),
            ]
        },
    }
    with run_directory(args.output, protocol, args.resume) as root:
        base_path = root / "base.npz"
        if base_path.exists():
            with np.load(base_path, allow_pickle=False) as saved:
                for key, array in base.items():
                    np.testing.assert_array_equal(saved[key], array)
        else:
            save(base_path, **base)
        model = None
        written = 0
        for start, stop in zip((0, *DEFAULT_STOPS), DEFAULT_STOPS):
            if stop > args.through:
                break
            stage_path = root / f"stage-{stop:02d}.json"
            if stage_path.exists():
                verify_stage(root, stop)
                print(f"Stage {stop} already verified", flush=True)
                continue
            chunks = []
            for left in range(0, len(rows), args.chunk_rows):
                shard = root / f"steps-{start:02d}-{stop:02d}" / f"rows-{left:04d}.npz"
                marker = shard.with_suffix(".json")
                if marker.exists():
                    saved = json.loads(marker.read_text())
                    verify_file(root, saved)
                    chunks.append(saved)
                    continue
                if args.max_chunks and written >= args.max_chunks:
                    return
                if model is None:
                    model, checkpoint = load_model(args.checkpoint, device)
                    if checkpoint["epoch"] != 15:
                        raise ValueError("Expected the epoch-15 reconstruction checkpoint")
                    del checkpoint
                right = min(left + args.chunk_rows, len(rows))
                data = reconstruct_chunk(rows[left:right], start, stop, args.h5_root, model, device)
                old = {key: base[key][left:right, start:stop] for key in
                       ("legacy_learned_loss_mse", "legacy_one_step")}
                summary = {
                    "max_mse_delta": float(np.max(np.abs(data["learned_loss_mse"] - old["legacy_learned_loss_mse"]))),
                    "max_one_step_delta": float(np.max(np.abs(
                        np.nan_to_num(data["one_step"]) - old["legacy_one_step"]
                    ))),
                }
                save(shard, **data)
                saved = {**receipt(root, shard), "rows": [left, right], **summary}
                write_json(marker, saved)
                chunks.append(saved)
                written += 1
                print(f"Stage {stop}, rows {right}/{len(rows)}: {summary}", flush=True)
            write_json(stage_path, {
                "start": start, "stop": stop, "protocol": receipt(root, root / "protocol.json"),
                "base": receipt(root, base_path), "chunks": chunks,
            })
            print(f"Published {stage_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--learned-cache", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--h5-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk-rows", type=int, default=8)
    parser.add_argument("--per-role-limit", type=int, default=0, help="Limit slices for a smoke run")
    parser.add_argument("--max-chunks", type=int, default=0, help="Return after writing this many chunks")
    parser.add_argument("--through", type=int, choices=DEFAULT_STOPS, default=DEFAULT_STOPS[0])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-through", type=int, choices=DEFAULT_STOPS)
    args = parser.parse_args()
    if args.verify_through:
        stage = verify_stage(args.output, args.verify_through)
        print(f"Verified stage {stage['stop']} with {len(stage['chunks'])} chunks")
        return
    if not all((args.raw_cache, args.learned_cache, args.checkpoint, args.h5_root)):
        parser.error("--raw-cache, --learned-cache, --checkpoint and --h5-root are required for export")
    if min(args.threads, args.chunk_rows) < 1 or min(args.per_role_limit, args.max_chunks) < 0:
        parser.error("Threads and chunk rows must be positive. Limits must be nonnegative")
    export(args)


if __name__ == "__main__":
    main()

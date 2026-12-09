"""Train a rate-conditioned fastMRI U-Net with ordered three-stage draws."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from run_knee_pilot import (
    MIXED_GRID, KneeResidualCNN, build_nested_cartesian_order, get_device, load_selection,
    mixed_grid_counts, mixed_grid_order, positive_int, prepare_slice, write_completion,
    write_manifest_rows,
)
from mri.fastmri_io import inspect_fastmri_file
from mri.learned import mean_mse_per_sample, monotone_path_penalty, read_manifest_rows


START4_GRID = "low-to-high-start4"
EARLY_END = 128
VALIDATION_LINES = [4, 16, 24, 32, 40, 44, 48, 52, 64, 80, 96, 128, 160, 192, 240, 288]


def stage_counts(config, support):
    if config["sampling_grid"] == MIXED_GRID:
        return mixed_grid_counts(support)
    return [n for n in config["line_counts"] if n < support] + [support]


def prepare_path(root, row, config, counts=None):
    if config["sampling_grid"] == MIXED_GRID:
        return prepare_slice(root, row, config["size"], [], sampling_grid=MIXED_GRID)
    return prepare_slice(root, row, config["size"], [],
                         line_counts=config["line_counts"] if counts is None else counts,
                         normalization_lines=4, clip=False, scale_floor=config["scale_floor"])


def stage_validation(args, config, *, directory_name="validation"):
    rows = read_manifest_rows(args.validation_sample)
    allowed = {(row["relative_path"].replace("\\", "/"), int(row["slice_index"]))
               for row in read_manifest_rows(args.manifest) if row["split"] == "calibration"}
    keys = [(row["relative_path"], int(row["slice_index"])) for row in rows]
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= allowed:
        raise ValueError("Validation rows must be distinct and belong to the calibration role.")
    bounds = [inspect_fastmri_file(args.h5_root / path).encoding for path in sorted({path for path,_ in keys})]
    smallest_support = min(info.padding_right - info.padding_left + 1 for info in bounds)
    counts = [n for n in VALIDATION_LINES if n in config["line_counts"] and n < smallest_support]
    if not any(32 <= n <= EARLY_END for n in counts):
        raise ValueError("Expected a fixed validation stage in the 32–128-line range.")
    output = args.output / directory_name
    output.mkdir()
    size = config["size"]
    images = np.lib.format.open_memmap(output / "images.npy", mode="w+", dtype=np.float16,
                                      shape=(len(rows), len(counts) + 2, size, size))
    fractions = np.empty((len(rows), len(counts) + 1), dtype=np.float32)
    for i, row in enumerate(rows):
        raw, target, actual, retained, *_ = prepare_path(args.h5_root, row, config, counts)
        if retained[:-1].tolist() != counts:
            raise ValueError("Validation geometry cannot support the fixed diagnostic counts.")
        images[i, :-1] = raw.numpy()
        images[i, -1] = target.numpy()
        fractions[i] = actual
    images.flush()
    np.save(output / "fractions.npy", fractions)
    write_manifest_rows(output / "manifest.csv", rows)
    return {"slices": len(rows), "line_counts_before_full": counts, "directory": directory_name}


def stage(args: argparse.Namespace) -> dict:
    rows, digest = load_selection(args, ("train",), allow_shared_volumes=args.allow_shared_volumes)
    config = {"size": args.size, "sampling_grid": MIXED_GRID, "manifest_sha256": digest}
    if args.allow_shared_volumes:
        config["split_unit"] = "within_volume_slice"
    if args.line_grid:
        grid = json.loads(args.line_grid.read_text(encoding="utf-8"))
        counts = grid["line_counts_before_full_endpoint"]
        if (grid["name"] != START4_GRID or grid["mask_order"] != "low_to_high"
                or not counts or counts[0] != 4 or counts != sorted(set(counts))):
            raise ValueError("Expected the ordered four-line-start low-to-high grid.")
        config.update(sampling_grid=START4_GRID, line_counts=counts, scale_floor=1e-12)
        prefix_scales = [prepare_path(args.h5_root, row, config, [4])[-1] for row in rows]
        config["scale_floor"] = max(float(np.quantile(prefix_scales, .10)), 1e-12)
        config["early_end_lines"] = EARLY_END
    elif args.validation_sample:
        raise ValueError("The fixed validation bank requires --line-grid.")
    orders = {}
    for path in sorted({row["relative_path"] for row in rows}):
        info = inspect_fastmri_file(args.h5_root / path)
        width = info.image_shape[-1]
        encoding = info.encoding
        center = width // 2
        offset = center - encoding.phase_encoding_center
        left, right = offset + encoding.padding_left, offset + encoding.padding_right + 1
        key = (width, left, right)
        if key in orders:
            continue
        order = build_nested_cartesian_order(width, order_mode="low_to_high")
        order = order[(order >= left) & (order < right)]
        retained = mixed_grid_order(order, center) if config["sampling_grid"] == MIXED_GRID else order
        assert np.array_equal(np.sort(retained), np.arange(left, right))
        assert np.array_equal(retained[:4], order[:4])
        orders[key] = retained

    if config["sampling_grid"] == START4_GRID:
        # The saved candidate lists the common geometries. Extend its 16-line tail for wider training files.
        last_count = config["line_counts"][-1]
        largest_support = max(map(len, orders.values()))
        config["line_counts"].extend(range(last_count + 16, largest_support, 16))
    max_steps = max(len(stage_counts(config, len(order))) for order in orders.values())
    args.output.mkdir(parents=True, exist_ok=False)
    images = np.lib.format.open_memmap(args.output / "images.npy", mode="w+", dtype=np.float16,
                                      shape=(len(rows), max_steps + 1, args.size, args.size))
    fractions = np.full((len(rows), max_steps), np.nan, dtype=np.float32)
    scales = np.empty(len(rows), dtype=np.float32)
    for index, row in enumerate(rows):
        raw, target, actual, counts, _, _, scale = prepare_path(args.h5_root, row, config)
        assert counts.tolist() == stage_counts(config, int(counts[-1]))
        images[index, :len(counts)] = raw.numpy()
        images[index, -1] = target.numpy()
        fractions[index, :len(counts)] = actual
        scales[index] = scale
        if (index + 1) % 256 == 0 or index + 1 == len(rows):
            print(f"Staged {index + 1}/{len(rows)} slices", flush=True)
    images.flush()
    np.save(args.output / "fractions.npy", fractions)
    np.save(args.output / "intensity_scale.npy", scales)
    write_manifest_rows(args.output / "manifest.csv", rows)
    mixed_protocol = {
        "name": MIXED_GRID, "initial_lines": 4, "additional_lines": 8,
        "selection": "initial four nearest; in each subsequent batch take two nearest unseen, then six unseen with lowest fixed SHA-256 priority of the signed offset",
        "priority_key_format": f"{MIXED_GRID}:20261125:{{signed_offset}}",
        "normalization": "one P99.5 scale from the four-line zero-filled crop; no upper clipping",
    }
    protocol = mixed_protocol if config["sampling_grid"] == MIXED_GRID else {
        "name": START4_GRID, "line_counts_before_full_endpoint": config["line_counts"],
        "normalization": "four-line crop P99.5 with a floor frozen at training-only P10",
        "scale_floor": config["scale_floor"],
    }
    protocol["geometries"] = [{"encoded_width": width, "active_bounds": [left, right], "sequence": order.tolist()}
                              for (width, left, right), order in sorted(orders.items())]
    (args.output / "grid.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    validation = stage_validation(args, config) if args.validation_sample else None
    return {"config": config, "slices": len(rows), "seed": args.seed, "max_steps": max_steps,
            "validation": validation}


class TrajectoryBank(Dataset):
    def __init__(self, path: Path, early_count: int | None = None):
        self.images = np.load(path / "images.npy", mmap_mode="r")
        self.fractions = np.load(path / "fractions.npy")
        self.valid = np.isfinite(self.fractions)
        self.early_count = early_count
        self.stage_counts = self.valid.sum(axis=1)
        if early_count is not None and (early_count < 2 or np.any(self.stage_counts < early_count + 2)):
            raise ValueError("Early-focused sampling requires at least two stages in each part of the grid.")

    def draw_epoch(self, rng: np.random.Generator) -> np.ndarray:
        if self.early_count is not None:
            early = self.early_count
            n = len(self)
            early_pair = rng.random(n) < .8
            left = rng.integers(0, early - 1, size=n)
            right = rng.integers(early, self.stage_counts - 1)
            self.indices = np.stack([
                np.where(early_pair, left, rng.integers(0, early, size=n)),
                np.where(early_pair, left + 1, right),
                np.where(early_pair, rng.integers(early, self.stage_counts), right + 1),
            ], axis=1)
            return self.indices
        priorities = rng.random(self.fractions.shape)
        priorities[~self.valid] = np.inf
        self.indices = np.sort(np.argpartition(priorities, 2, axis=1)[:, :3], axis=1)
        return self.indices

    def __len__(self):
        return len(self.fractions)

    def __getitem__(self, index):
        steps = self.indices[index]
        images = self.images[index, [*steps, -1]].astype(np.float32)
        return torch.from_numpy(images), self.fractions[index, steps], steps


@torch.inference_mode()
def fixed_validation(model, validation, settings, device):
    model.eval()
    early_counts = np.asarray(settings["line_counts_before_full"])
    early = np.flatnonzero((early_counts >= 32) & (early_counts <= EARLY_END)).tolist()
    late_transitions = early_counts >= EARLY_END
    target_mse, zero_mse = [], []
    for i, fractions in enumerate(validation.fractions):
        values = torch.from_numpy(validation.images[i].astype(np.float32)).to(device)
        raw, target = values[:-1, None], values[-1:]
        rates = torch.from_numpy(fractions).to(device)
        outputs = torch.cat([model(x, r).clamp_min(0) for x,r in zip(raw.split(8), rates.split(8))])
        target_mse.append((outputs[:,0] - target).square().mean(dim=(-2,-1)).cpu().numpy())
        zero_mse.append((raw[:,0] - target).square().mean(dim=(-2,-1)).cpu().numpy())
    path = np.asarray(target_mse)
    raw_path = np.asarray(zero_mse)
    rising = np.diff(path, axis=1) > 1e-7
    model_early = float(path[:, early].mean())
    raw_early = float(raw_path[:, early].mean())
    return {"mean_mse": float(path.mean()), "mean_zero_filled_mse": float(raw_path.mean()),
            "early_mse": model_early, "early_zero_filled_mse": raw_early,
            "early_mse_reduction_pct": 100*(1-model_early/raw_early),
            "adjacent_upward_rate": float(rising.mean()),
            "late_adjacent_upward_rate": float(rising[:, late_transitions].mean())}


def train(args: argparse.Namespace) -> dict:
    meta = json.loads((args.bank / "metadata.json").read_text(encoding="utf-8"))
    config = meta["config"]
    early_focused = config["sampling_grid"] == START4_GRID
    early_count = sum(n <= config["early_end_lines"] for n in config["line_counts"]) if early_focused else None
    bank = TrajectoryBank(args.bank, early_count)
    validation_settings = meta.get("validation")
    validation = TrajectoryBank(args.bank / validation_settings.get("directory", "validation")) if validation_settings else None
    n, steps, size = meta["slices"], meta["max_steps"], config["size"]
    if (config["sampling_grid"] not in (MIXED_GRID, START4_GRID) or bank.fractions.shape != (n, steps)
            or bank.images.shape != (n, steps + 1, size, size) or np.any(bank.valid.sum(axis=1) < 3)):
        raise ValueError("Training bank has inconsistent shape or fewer than three valid rates per slice.")
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    model = KneeResidualCNN(args.unet_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    loader = DataLoader(bank, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    rate_rng = np.random.default_rng(args.seed)
    draws, history = [], []
    best_mse, best_epoch = float("inf"), None
    args.output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        draws.append(bank.draw_epoch(rate_rng))
        totals = torch.zeros(4, device=device)
        for images, rates, stages in loader:
            images, rates = images.to(device), rates.to(device)
            raw = images[:, :3].flatten(0, 1)[:, None]
            target = images[:, 3:4].expand(-1, 3, -1, -1).flatten(0, 1)[:, None]
            prediction = model(raw, rates.flatten()).clamp_min(0)
            path = mean_mse_per_sample(prediction, target).reshape(-1, 3)
            mse = path.mean()
            reconstruction = mse
            if early_focused:
                weights = 1 + (stages.to(device) < early_count).float()
                reconstruction = (path * weights).sum() / weights.sum()
            penalty = monotone_path_penalty(path)
            loss = reconstruction + penalty
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                uphill = (path[:, 1:] > path[:, :-1]).float().mean()
                totals += torch.stack([mse, reconstruction, penalty, uphill]) * len(images)
        mse, weighted, mono, uphill = (totals / n).cpu().tolist()
        if not np.isfinite([mse, weighted, mono, uphill]).all():
            raise ValueError(f"Nonfinite training metrics in epoch {epoch}.")
        record = {"epoch": epoch, "mse": mse, "weighted_mse": weighted, "total_loss": weighted + mono,
                  "monotone_penalty": mono, "upward_rate": uphill,
                  "seconds": round(time.perf_counter() - started, 3)}
        if validation is not None:
            scores = fixed_validation(model, validation, meta["validation"], device)
            record["validation"] = scores
            if scores["early_mse"] < best_mse:
                best_mse, best_epoch = scores["early_mse"], epoch
                state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
                torch.save({"config": config, "unet_width": args.unet_width, "epoch": epoch,
                            "state_dict": state}, args.output / "best_front_model.pth")
            print(f"epoch {epoch}: fixed early MSE {scores['early_mse']:.6g}, "
                  f"gain vs zero-fill {scores['early_mse_reduction_pct']:+.2f}%", flush=True)
        history.append(record)
        print(f"epoch {epoch}/{args.epochs}: MSE {mse:.6g}, penalty {mono:.6g}, "
              f"uphill {uphill:.2%}, {record['seconds']:.2f} s", flush=True)

    torch.save({"config": config, "unet_width": args.unet_width, "epoch": args.epochs,
                "state_dict": model.cpu().state_dict()}, args.output / "model.pth")
    np.save(args.output / "rate_assignments.npy", np.stack(draws))
    return {"config": config, "slices": n, "seed": args.seed, "device": str(device),
            "batch_size": args.batch_size, "num_parameters": sum(p.numel() for p in model.parameters()),
            "unet_width": args.unet_width, "optimizer": "AdamW", "learning_rate": args.lr,
            "rates_per_slice_epoch": 3, "monotone_weight": 1, "history": history,
            "early_pair_probability": .8 if early_focused else None,
            "early_reconstruction_weight": 2 if early_focused else 1,
            "best_fixed_validation_epoch": best_epoch}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    staging = subcommands.add_parser("stage")
    training = subcommands.add_parser("train")
    for command in (staging, training):
        command.add_argument("--threads", type=positive_int, default=4)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--seed", type=int, default=20261125)
    staging.add_argument("--h5-root", type=Path, required=True)
    staging.add_argument("--manifest", type=Path, required=True)
    staging.add_argument("--limit", type=positive_int)
    staging.add_argument("--size", type=positive_int, default=320)
    staging.add_argument("--line-grid", type=Path)
    staging.add_argument("--validation-sample", type=Path)
    staging.add_argument("--allow-shared-volumes", action="store_true",
                         help="Permit a volume to span roles in a within-volume slice experiment.")
    training.add_argument("--bank", type=Path, required=True)
    training.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    training.add_argument("--epochs", type=positive_int, default=15)
    training.add_argument("--unet-width", type=positive_int, default=16)
    training.add_argument("--batch-size", type=positive_int, default=4)
    training.add_argument("--lr", type=float, default=1e-4)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    result = {"stage": stage, "train": train}[args.command](args)
    result["wall_seconds"] = round(time.perf_counter() - started, 3)
    write_completion(args.output, result)


if __name__ == "__main__":
    main()

"""Stage, train and export a small fastMRI single-coil reconstruction baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from mri.fastmri_io import read_fastmri_slice
from mri.learned import FEATURE_NAMES, image_features, read_manifest_rows, write_manifest_rows
from mri.masks import build_nested_cartesian_order
from mri.ops import center_crop_2d, centered_ifft2
from unet import UNet


DEFAULT_RATES = "0.08,0.12,0.18,0.25,0.35,0.50,0.75,1.0"
ROLES = ("train", "calibration", "test")
MIXED_GRID = "center4-mixed8"


def mixed_grid_counts(support: int) -> list[int]:
    return [*range(4, support, 8), support]


def mixed_grid_order(center_out_order: np.ndarray, center: int) -> np.ndarray:
    """Use a shared deterministic priority on signed offsets, independent of the volume."""
    outer_priority = sorted(center_out_order[4:].tolist(), key=lambda col: hashlib.sha256(
        f"{MIXED_GRID}:20261125:{col - center}".encode("ascii")
    ).digest())
    result = center_out_order[:4].tolist()
    nearest = center_out_order[4:].tolist()
    remaining = set(nearest)
    while remaining:
        central = [col for col in nearest if col in remaining][:2]
        remaining.difference_update(central)
        dispersed = [col for col in outer_priority if col in remaining][:6]
        remaining.difference_update(dispersed)
        result.extend(central + dispersed)
    return np.asarray(result, dtype=np.int64)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_rates(text: str) -> list[float]:
    rates = [float(value) for value in text.split(",")]
    if not all(0 < value <= 1 for value in rates) or any(a >= b for a, b in zip(rates, rates[1:])):
        raise argparse.ArgumentTypeError("rates must be strictly increasing and in (0, 1]")
    return rates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="Precompute a compact training-only image bank.")
    train = commands.add_parser("train", help="Train from the image bank on CPU or GPU.")
    export = commands.add_parser("export", help="Export input and model trajectories for calibration/test.")
    for command in (stage, train, export):
        command.add_argument("--output", type=Path, required=True, help="New directory for this stage.")
        command.add_argument("--threads", type=positive_int, default=4)
    for command in (stage, export):
        command.add_argument("--h5-root", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True, help="Patient-grouped all_slices.csv.")
        command.add_argument("--limit", type=positive_int, help="Random slice cap per role.")
        command.add_argument("--seed", type=int, default=20261125)
    for command in (train, export):
        command.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
        command.add_argument("--batch-size", type=positive_int, default=8)
    stage.add_argument("--size", type=positive_int, default=128)
    stage.add_argument("--rates", type=parse_rates, default=DEFAULT_RATES)
    stage.add_argument("--all-rates", action="store_true",
                       help="Save all rates for each slice and reassign rates every training epoch.")
    train.add_argument("--bank", type=Path, required=True)
    train.add_argument("--epochs", type=positive_int, default=1)
    train.add_argument("--unet-width", type=positive_int, help="Use a U-Net with this many base channels.")
    train.add_argument("--seed", type=int, default=20261125)
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--save-images", action="store_true", help="Store float16 image stacks.")
    export.add_argument("--mse-threshold", type=float, help="Optional threshold for first-hit indices.")
    return parser.parse_args()


def get_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if (name == "cuda" and not torch.cuda.is_available()) or (
        name == "mps" and not torch.backends.mps.is_available()
    ):
        raise RuntimeError(f"Requested device {name} is unavailable in this PyTorch environment.")
    return torch.device(name)


def write_completion(directory: Path, metadata: dict) -> None:
    pending = directory / "metadata.json.tmp"
    pending.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(directory / "metadata.json")


def load_selection(
    args: argparse.Namespace, roles: tuple[str, ...], *, allow_shared_volumes: bool = False,
) -> tuple[list[dict], str]:
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    rows = read_manifest_rows(args.manifest)
    role_by_path = {}
    seen = set()
    for row in rows:
        path = row["relative_path"].replace("\\", "/")
        role = row["split"]
        key = (path, int(row["slice_index"]))
        if role not in ROLES or key in seen:
            raise ValueError(f"Invalid or overlapping manifest rows for {key}.")
        if not allow_shared_volumes and role_by_path.setdefault(path, role) != role:
            raise ValueError(f"Volume occurs in multiple roles: {path}.")
        seen.add(key)
        row["relative_path"] = path
    selected = []
    rng = np.random.default_rng(args.seed)
    for role in roles:
        candidates = [row for row in rows if row["split"] == role]
        if not candidates:
            raise ValueError(f"No slices in {role}.")
        if args.limit is not None and len(candidates) > args.limit:
            indices = np.sort(rng.choice(len(candidates), args.limit, replace=False))
            candidates = [candidates[index] for index in indices]
        selected.extend(candidates)
    for index, row in enumerate(selected):
        row["source_image_id"] = row["image_id"]
        row["image_id"] = index
        row["split_role"] = row["split"]
    return selected, digest


def prepare_slice(
    root: Path, row: dict, size: int, rates: list[float], steps: list[int] | None = None,
    *, line_counts: list[int] | None = None, sampling_grid: str | None = None,
    clip: bool | None = None, normalization_lines: int | None = None, scale_floor: float = 1e-12,
) -> tuple:
    sample = read_fastmri_slice(root / row["relative_path"], int(row["slice_index"]),
                                reconstruction_key="reconstruction_esc")
    kspace = torch.from_numpy(sample["kspace"])
    if kspace.shape[0] != 1:
        raise ValueError("The knee pilot requires single-coil k-space.")
    target = torch.from_numpy(sample["reconstruction_esc"])
    width = kspace.shape[-1]
    encoding = sample["encoding"]
    minimum, maximum, center = encoding.padding_left, encoding.padding_right, encoding.phase_encoding_center
    if minimum is None or maximum is None or center is None or not minimum <= center <= maximum:
        raise ValueError(f"Missing or invalid phase encoding limits in {sample['path']}.")
    offset = width // 2 - center
    left, right = offset + minimum, offset + maximum + 1
    if not 0 <= left < right <= width:
        raise ValueError(f"Phase encoding support {(left, right)} outside width {width}.")
    order = build_nested_cartesian_order(width, order_mode="low_to_high")
    order = order[(order >= left) & (order < right)]
    support = len(order)
    if sampling_grid == MIXED_GRID:
        order = mixed_grid_order(order, width // 2)
        counts = np.asarray(mixed_grid_counts(support), dtype=np.int32)
    elif sampling_grid is None:
        if normalization_lines is None:
            counts = np.clip(np.rint(np.asarray(rates) * support).astype(np.int32), 1, support)
        else:
            if line_counts is None or not 1 <= normalization_lines <= support:
                raise ValueError("Explicit normalization requires a line grid and an in-support prefix.")
            counts = np.array([normalization_lines], dtype=np.int32)
    else:
        raise ValueError(f"Unsupported sampling grid: {sampling_grid}")
    scale_count = int(counts[0])
    if line_counts is not None:
        if not line_counts or line_counts[0] < 1 or any(a >= b for a, b in zip(line_counts, line_counts[1:])):
            raise ValueError("Line counts must be positive and strictly increasing.")
        counts = np.asarray([count for count in line_counts if count < support] + [support], dtype=np.int32)
        if counts[0] < scale_count:
            raise ValueError(f"First requested line count precedes the {scale_count}-line normalization prefix.")
    if steps is None:
        steps = list(range(len(counts)))
    if clip is None:
        clip = sampling_grid is None
    fractions = counts.astype(np.float32) / len(order)
    scaled = {}
    for count in sorted({scale_count, *(int(counts[step]) for step in steps)}):
        mask = torch.zeros(width, dtype=torch.bool)
        mask[order[:count]] = True
        magnitude = centered_ifft2(kspace[0] * mask).abs()
        cropped = center_crop_2d(magnitude, tuple(target.shape))
        if count == scale_count:
            # Use the first observable prefix to set one scale for the full path.
            scale = max(float(np.quantile(cropped.numpy(), 0.995)), scale_floor)
        scaled[count] = resize_image(cropped, size, scale, clip=clip)
    raw = torch.stack([scaled[int(counts[step])] for step in steps])
    target = resize_image(target, size, scale, clip=clip)
    if not torch.isfinite(raw).all() or not torch.isfinite(target).all():
        raise ValueError(f"Nonfinite image in {sample['path']} slice {row['slice_index']}.")
    line_energy = kspace.abs().square().sum(dim=(0, 1)).numpy()
    prefix_energy = np.cumsum(line_energy[order], dtype=np.float64)[counts - 1]
    energy = np.diff(prefix_energy, prepend=0).astype(np.float32)
    return raw, target, fractions, counts, energy, (left, right), scale


def resize_image(image: torch.Tensor, size: int, scale: float, *, clip: bool = True) -> torch.Tensor:
    image = image[None, None]
    if image.shape[-2:] != (size, size):
        image = F.interpolate(image, (size, size), mode="area")
    resized = image[0, 0] / scale
    return resized.clamp(0, 1) if clip else resized


def stage_bank(args: argparse.Namespace) -> dict:
    rows, digest = load_selection(args, ("train",))
    args.output.mkdir(parents=True, exist_ok=False)
    config = {"size": args.size, "rates": args.rates, "manifest_sha256": digest}
    rate_count = len(args.rates)
    choices = np.random.default_rng(args.seed).permutation(np.arange(len(rows)) % rate_count)
    input_count = rate_count if args.all_rates else 1
    images = np.lib.format.open_memmap(args.output / "images.npy", mode="w+", dtype=np.float16,
                                      shape=(len(rows), input_count + 1, args.size, args.size))
    fraction_shape = (len(rows), rate_count) if args.all_rates else (len(rows),)
    fractions = np.empty(fraction_shape, dtype=np.float32)
    for index, (row, step) in enumerate(zip(rows, choices)):
        steps = None if args.all_rates else [int(step)]
        raw, target, rates, *_ = prepare_slice(args.h5_root, row, args.size, args.rates, steps)
        images[index, :-1] = raw.numpy()
        images[index, -1] = target.numpy()
        fractions[index] = rates if args.all_rates else rates[step]
    images.flush()
    np.save(args.output / "fractions.npy", fractions)
    write_manifest_rows(args.output / "manifest.csv", rows)
    return {"config": config, "slices": len(rows), "seed": args.seed}


class TrainBank(Dataset):
    def __init__(self, directory: Path):
        self.images = np.load(directory / "images.npy", mmap_mode="r")
        self.fractions = np.load(directory / "fractions.npy")
        self.rate_indices = None

    def __len__(self) -> int:
        return len(self.fractions)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, np.float32]:
        if self.rate_indices is not None:
            step = self.rate_indices[index]
            return torch.from_numpy(self.images[index, [step, -1]].astype(np.float32)), self.fractions[index, step]
        return torch.from_numpy(self.images[index].astype(np.float32)), self.fractions[index]


class KneeResidualCNN(nn.Module):
    def __init__(self, unet_width: int | None = None):
        super().__init__()
        if unet_width is None:
            self.residual = nn.Sequential(
                nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, padding=2, dilation=2), nn.ReLU(),
                nn.Conv2d(16, 16, 3, padding=4, dilation=4), nn.ReLU(),
                nn.Conv2d(16, 1, 3, padding=1),
            )
            output = self.residual[-1]
        else:
            self.residual = UNet(n_channels_in=2, n_channels_out=1, base_channels=unet_width)
            output = self.residual.out.conv
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(self, raw: torch.Tensor, fractions: torch.Tensor) -> torch.Tensor:
        rate = fractions.reshape(-1, 1, 1, 1)
        return raw + (1 - rate) * self.residual(torch.cat([raw, rate.expand_as(raw)], dim=1))


def train_model(args: argparse.Namespace) -> dict:
    bank_metadata = json.loads((args.bank / "metadata.json").read_text(encoding="utf-8"))
    dataset = TrainBank(args.bank)
    size = bank_metadata["config"]["size"]
    rate_count = len(bank_metadata["config"]["rates"])
    resample = dataset.fractions.ndim == 2
    fraction_shape = (len(dataset), rate_count) if resample else (len(dataset),)
    image_channels = rate_count + 1 if resample else 2
    if (len(dataset) != bank_metadata["slices"] or dataset.fractions.shape != fraction_shape
            or dataset.images.shape != (len(dataset), image_channels, size, size)):
        raise ValueError("Training bank arrays disagree with metadata.")
    if args.unet_width is not None:
        if size < 16:
            raise ValueError("Four U-Net pooling stages require image sides of at least 16 pixels.")
        if size < 32 and (args.batch_size == 1 or len(dataset) % args.batch_size == 1):
            raise ValueError("A 1×1 U-Net bottleneck needs at least two training images in each batch.")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    model = KneeResidualCNN(args.unet_width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    losses = []
    epoch_seconds = []
    rate_history = []
    rate_rng = np.random.default_rng(bank_metadata["seed"])
    for epoch in range(args.epochs):
        started = time.perf_counter()
        if resample:
            dataset.rate_indices = rate_rng.permutation(np.arange(len(dataset)) % rate_count)
            rate_history.append(dataset.rate_indices)
        total = 0.0
        for images, fractions in loader:
            images, fractions = images.to(device), fractions.to(device)
            raw, target = images[:, :1], images[:, 1:]
            optimizer.zero_grad()
            loss = F.mse_loss(model(raw, fractions), target)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
        losses.append(total / len(dataset))
        epoch_seconds.append(round(time.perf_counter() - started, 3))
        if not np.isfinite(losses[-1]):
            raise ValueError(f"Training MSE is nonfinite at epoch {epoch + 1}.")
        print(f"epoch {epoch + 1}: training MSE {losses[-1]:.6g}, {epoch_seconds[-1]:.2f} s", flush=True)
    checkpoint = {"config": bank_metadata["config"], "unet_width": args.unet_width,
                  "state_dict": model.cpu().state_dict()}
    torch.save(checkpoint, args.output / "model.pth")
    if resample:
        np.save(args.output / "rate_assignments.npy", np.stack(rate_history))
    return {"device": str(device), "slices": len(dataset), "training_mse": losses,
            "epoch_seconds": epoch_seconds, "unet_width": args.unet_width,
            "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "optimizer": "Adam", "threads": args.threads, "batch_size": args.batch_size,
            "config": checkpoint["config"], "seed": args.seed,
            "rate_assignment": "resampled_per_epoch" if resample else "fixed"}


@torch.inference_mode()
def export_bundle(args: argparse.Namespace) -> dict:
    rows, digest = load_selection(args, ("calibration", "test"))
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if digest != config["manifest_sha256"]:
        raise ValueError("Use the original patient-grouped manifest used to stage the training bank.")
    threshold = args.mse_threshold
    if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError("MSE threshold must be finite and nonnegative.")
    unet_width = checkpoint.get("unet_width")
    model = KneeResidualCNN(unet_width).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    args.output.mkdir(parents=True, exist_ok=False)
    size, rates = config["size"], config["rates"]
    n, t, f = len(rows), len(rates), len(FEATURE_NAMES)
    values = {
        name: np.empty((n, t), dtype=np.float32)
        for name in ("loss_l1", "loss_mse", "loss_raw_l1", "loss_raw_mse", "sampled_fractions", "band_energy")
    }
    values.update(
        sampled_counts=np.empty((n, t), dtype=np.int32),
        support_bounds=np.empty((n, 2), dtype=np.int32),
        intensity_scale=np.empty(n, dtype=np.float32),
        target_features=np.empty((n, f), dtype=np.float32),
        input_features=np.empty((n, t, f), dtype=np.float32),
        recon_features=np.empty((n, t, f), dtype=np.float32),
    )
    maps = {}
    if args.save_images:
        for name, shape in (("target", (n, size, size)), ("zero_filled", (n, t, size, size)),
                            ("reconstruction", (n, t, size, size))):
            maps[name] = np.lib.format.open_memmap(args.output / f"{name}.npy", mode="w+",
                                                  dtype=np.float16, shape=shape)
    for index, row in enumerate(rows):
        raw, target, fractions, counts, energy, bounds, scale = prepare_slice(
            args.h5_root, row, size, rates, list(range(t)))
        recon = torch.cat([
            model(raw_batch.to(device), fraction_batch.to(device)).clamp(0, 1).cpu()
            for raw_batch, fraction_batch in zip(raw[:, None].split(args.batch_size),
                                                  torch.from_numpy(fractions).split(args.batch_size))
        ])[:, 0]
        for suffix, images in (("", recon), ("_raw", raw)):
            residual = images - target
            values[f"loss{suffix}_l1"][index] = residual.abs().mean(dim=(1, 2)).numpy()
            values[f"loss{suffix}_mse"][index] = residual.square().mean(dim=(1, 2)).numpy()
        values["sampled_fractions"][index] = fractions
        values["sampled_counts"][index] = counts
        values["band_energy"][index] = energy
        values["support_bounds"][index] = bounds
        values["intensity_scale"][index] = scale
        values["target_features"][index] = image_features(target)
        values["input_features"][index] = np.stack([image_features(image) for image in raw])
        values["recon_features"][index] = np.stack([image_features(image) for image in recon])
        if maps:
            maps["target"][index] = target.numpy()
            maps["zero_filled"][index] = raw.numpy()
            maps["reconstruction"][index] = recon.numpy()
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("Nonfinite values in the exported trajectories.")
    for array in maps.values():
        array.flush()
    if threshold is not None:
        for name in ("loss_mse", "loss_raw_mse"):
            hits = values[name] <= threshold
            values[f"{name}_first_hit"] = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
    np.savez_compressed(args.output / "trajectories.npz", theta_grid=np.asarray(rates), **values)
    write_manifest_rows(args.output / "manifest.csv", rows)
    return {
        "device": str(device), "config": config, "slices": n, "target": "reconstruction_esc",
        "unet_width": unet_width,
        "mask_order": "low_to_high", "normalization": "first_prefix_cropped_p99.5",
        "role_counts": {role: sum(row["split"] == role for row in rows) for role in ROLES[1:]},
        "feature_names": FEATURE_NAMES, "mse_threshold": threshold, "saved_images": bool(maps),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), "seed": args.seed,
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    action = {"stage": stage_bank, "train": train_model, "export": export_bundle}[args.command]
    metadata = action(args)
    metadata["wall_seconds"] = round(time.perf_counter() - start, 3)
    write_completion(args.output, metadata)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

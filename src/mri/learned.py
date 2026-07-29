from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from unet import UNet

from .io import read_m4raw_slice
from .masks import build_active_support_cartesian_mask, build_cartesian_mask
from .ops import robust_normalize_image, zero_filled_reconstruction


FEATURE_NAMES = ["mean", "std", "p95", "nonzero_frac", "entropy_16bin"]
ENTROPY_16BIN_DEFINITION = (
    "Normalized Shannon entropy of a 16-bin intensity histogram over [0, 1], divided by log(16)."
)


def build_theta_grid(theta_min: float, theta_max: float, theta_step: float) -> np.ndarray:
    values = np.arange(theta_min, theta_max + 0.5 * theta_step, theta_step, dtype=np.float32)
    values[-1] = np.float32(theta_max)
    return np.unique(np.clip(values, theta_min, theta_max)).astype(np.float32)


def parse_theta_counts(text: str) -> np.ndarray:
    values = [int(chunk.strip()) for chunk in str(text).split(",") if chunk.strip()]
    if not values:
        raise ValueError("theta_counts must contain at least one integer.")
    counts = np.asarray(values, dtype=np.int32)
    if np.any(counts < 1):
        raise ValueError(f"theta_counts must be positive, got {values}.")
    if np.unique(counts).shape[0] != counts.shape[0]:
        raise ValueError(f"theta_counts must not contain duplicates, got {values}.")
    if np.any(np.diff(counts) <= 0):
        raise ValueError(f"theta_counts must be strictly increasing, got {values}.")
    return counts


def build_theta_grid_from_counts(theta_counts: np.ndarray, denominator: int) -> np.ndarray:
    counts = np.asarray(theta_counts, dtype=np.int32)
    denom = int(denominator)
    if denom < 1:
        raise ValueError(f"theta count denominator must be positive, got {denominator}.")
    if int(counts[-1]) > denom:
        raise ValueError(f"theta_counts max {int(counts[-1])} exceeds denominator {denom}.")
    return (counts.astype(np.float32) / np.float32(denom)).astype(np.float32)


def resolve_theta_grid(
    *,
    theta_min: float,
    theta_max: float,
    theta_step: float,
    theta_counts: str = "",
    theta_count_denominator: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    if str(theta_counts).strip():
        counts = parse_theta_counts(theta_counts)
        theta_grid = build_theta_grid_from_counts(counts, int(theta_count_denominator))
        return theta_grid, counts
    return build_theta_grid(theta_min, theta_max, theta_step), None


def read_manifest_rows(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty manifest: {path}")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def image_features(image: torch.Tensor) -> np.ndarray:
    flat = image.detach().flatten().float()
    hist, _ = np.histogram(flat.cpu().numpy(), bins=16, range=(0.0, 1.0))
    probs = hist.astype(np.float64)
    probs = probs / max(probs.sum(), 1.0)
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log(probs)) / np.log(16))
    return np.asarray(
        [
            float(flat.mean().item()),
            float(flat.std(unbiased=False).item()),
            float(torch.quantile(flat, 0.95).item()),
            float((flat > 1e-4).float().mean().item()),
            entropy,
        ],
        dtype=np.float32,
    )


def monotone_loss_envelope(loss: np.ndarray) -> np.ndarray:
    values = np.asarray(loss, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"loss must have shape (N, T), got {values.shape}.")
    return np.minimum.accumulate(values, axis=1).astype(np.float32)


def one_step_fourier_residuals_from_masks(
    target: torch.Tensor,
    recon_stack: torch.Tensor | list[torch.Tensor],
    masks: list[np.ndarray | torch.Tensor],
) -> np.ndarray:
    """Compute Section-4 next-band residuals from a nested Cartesian mask path."""
    if isinstance(recon_stack, list):
        recons = torch.stack([torch.as_tensor(recon) for recon in recon_stack], dim=0)
    else:
        recons = torch.as_tensor(recon_stack)
    target_tensor = torch.as_tensor(target, dtype=torch.float32, device=recons.device)
    if target_tensor.ndim != 2:
        raise ValueError(f"target must have shape (H, W), got {tuple(target_tensor.shape)}.")
    if recons.ndim != 3:
        raise ValueError(f"recon_stack must have shape (T, H, W), got {tuple(recons.shape)}.")
    if tuple(recons.shape[1:]) != tuple(target_tensor.shape):
        raise ValueError(f"recon shape {tuple(recons.shape[1:])} does not match target {tuple(target_tensor.shape)}.")
    if len(masks) != int(recons.shape[0]):
        raise ValueError(f"masks length {len(masks)} does not match recon steps {int(recons.shape[0])}.")

    height, width = int(target_tensor.shape[-2]), int(target_tensor.shape[-1])
    mask_columns: list[torch.Tensor] = []
    for mask in masks:
        mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=recons.device)
        if mask_tensor.ndim == 1:
            if int(mask_tensor.shape[0]) != width:
                raise ValueError(f"1D mask width {int(mask_tensor.shape[0])} does not match target width {width}.")
            column_mask = mask_tensor > 0.5
        elif mask_tensor.ndim == 2:
            if tuple(mask_tensor.shape) != (height, width):
                raise ValueError(f"2D mask shape {tuple(mask_tensor.shape)} does not match target {(height, width)}.")
            column_mask = torch.any(mask_tensor > 0.5, dim=0)
        else:
            raise ValueError(f"mask must be 1D or 2D, got shape {tuple(mask_tensor.shape)}.")
        mask_columns.append(column_mask)

    residuals = np.zeros((int(recons.shape[0]),), dtype=np.float32)
    normalizer = float(height * width)
    for step in range(1, int(recons.shape[0])):
        new_columns = mask_columns[step] & (~mask_columns[step - 1])
        if not bool(torch.any(new_columns).item()):
            continue
        image_residual = target_tensor - recons[step - 1].to(device=recons.device, dtype=torch.float32)
        k_residual = torch.fft.fftshift(torch.fft.fft2(image_residual, norm="ortho"), dim=(-2, -1))
        value = torch.sum(torch.abs(k_residual[:, new_columns]) ** 2) / normalizer
        residuals[step] = float(value.detach().cpu().item())
    return residuals


def resolve_h5_path(row: dict[str, Any], h5_root: str | Path) -> Path:
    root = Path(h5_root)
    candidates = [
        root / str(row["filename"]),
        root / str(row.get("source_member", "")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not resolve H5 file for manifest row. "
        f"Tried: {[str(path) for path in candidates]}"
    )


def expand_column_mask(mask: np.ndarray | torch.Tensor, height: int) -> torch.Tensor:
    mask_tensor = torch.as_tensor(mask, dtype=torch.float32)
    if mask_tensor.ndim == 1:
        return mask_tensor.view(1, -1).expand(int(height), -1).clone()
    if mask_tensor.ndim == 2:
        return mask_tensor
    raise ValueError(f"mask must be 1D or 2D, got shape {tuple(mask_tensor.shape)}.")


def make_model_input(
    zero_filled: torch.Tensor,
    mask: np.ndarray | torch.Tensor,
    theta: float | torch.Tensor,
) -> torch.Tensor:
    if zero_filled.ndim != 2:
        raise ValueError(f"zero_filled must have shape (H, W), got {tuple(zero_filled.shape)}.")
    height, width = int(zero_filled.shape[-2]), int(zero_filled.shape[-1])
    mask_2d = expand_column_mask(mask, height=height).to(device=zero_filled.device)
    if mask_2d.shape != (height, width):
        raise ValueError(f"expanded mask shape {tuple(mask_2d.shape)} does not match image {(height, width)}.")
    theta_value = float(theta.detach().cpu().item()) if isinstance(theta, torch.Tensor) else float(theta)
    theta_plane = torch.full_like(zero_filled, theta_value, dtype=torch.float32, device=zero_filled.device)
    return torch.stack([zero_filled.float(), mask_2d.float(), theta_plane], dim=0)


def build_m4raw_sampling_mask(
    kspace: np.ndarray | torch.Tensor,
    theta: float,
    *,
    mode: str = "nominal",
    center_fraction: float = 0.08,
    seed: int = 0,
    order_mode: str = "random_outer",
    active_threshold: float = 1e-8,
) -> np.ndarray:
    if isinstance(kspace, torch.Tensor):
        kspace_array = kspace.detach().cpu().numpy()
    else:
        kspace_array = np.asarray(kspace)
    if mode == "nominal":
        return build_cartesian_mask(
            kspace_array.shape[-1],
            float(theta),
            center_fraction=center_fraction,
            seed=seed,
            order_mode=order_mode,
        )
    if mode == "active_support":
        return build_active_support_cartesian_mask(
            kspace_array,
            float(theta),
            center_fraction=center_fraction,
            seed=seed,
            order_mode=order_mode,
            relative_threshold=active_threshold,
        )
    raise ValueError(f"Unknown mask mode {mode!r}; expected 'nominal' or 'active_support'.")


def sample_theta_sequence(
    *,
    count: int,
    theta_min: float,
    theta_max: float,
    min_gap: float,
    rng: random.Random,
) -> list[float]:
    if count < 1:
        raise ValueError(f"count must be positive, got {count}.")
    if not 0.0 < theta_min <= theta_max <= 1.0:
        raise ValueError(f"Invalid theta range [{theta_min}, {theta_max}].")

    bands = [
        (theta_min, min(theta_max, 0.20)),
        (max(theta_min, 0.20), min(theta_max, 0.55)),
        (max(theta_min, 0.55), theta_max),
    ]
    bands = [(lo, hi) for lo, hi in bands if lo <= hi]
    for _ in range(200):
        values = [rng.uniform(*rng.choice(bands)) for _ in range(count)]
        values.sort()
        if all(values[idx + 1] - values[idx] >= min_gap for idx in range(len(values) - 1)):
            return values

    values = np.linspace(theta_min, theta_max, num=count, dtype=np.float32)
    return [float(value) for value in values.tolist()]


def sample_theta_sequence_from_grid(
    *,
    theta_grid: np.ndarray,
    count: int,
    rng: random.Random,
) -> list[float]:
    values = [float(value) for value in np.asarray(theta_grid, dtype=np.float32).tolist()]
    if count < 1:
        raise ValueError(f"count must be positive, got {count}.")
    if not values:
        raise ValueError("theta_grid must contain at least one value.")
    if count >= len(values):
        return values
    indices = sorted(rng.sample(range(len(values)), count))
    return [values[index] for index in indices]


class M4RawMonotoneTrainDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        h5_root: str | Path,
        theta_count: int = 3,
        theta_min: float = 0.04,
        theta_max: float = 1.0,
        theta_min_gap: float = 0.10,
        theta_grid_values: np.ndarray | None = None,
        center_fraction: float = 0.08,
        mask_seed: int = 0,
        mask_order: str = "random_outer",
        mask_mode: str = "nominal",
        active_threshold: float = 1e-8,
        random_seed: int = 0,
    ):
        if not rows:
            raise ValueError("M4RawMonotoneTrainDataset received no rows.")
        self.rows = [dict(row) for row in rows]
        self.h5_root = Path(h5_root)
        self.theta_count = int(theta_count)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.theta_min_gap = float(theta_min_gap)
        self.theta_grid_values = None if theta_grid_values is None else np.asarray(theta_grid_values, dtype=np.float32)
        self.center_fraction = float(center_fraction)
        self.mask_seed = int(mask_seed)
        self.mask_order = str(mask_order)
        self.mask_mode = str(mask_mode)
        self.active_threshold = float(active_threshold)
        self.random_seed = int(random_seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[int(index)]
        rng = random.Random(self.random_seed + 104729 * int(index) + random.randrange(10**9))
        h5_path = resolve_h5_path(row, self.h5_root)
        sample = read_m4raw_slice(h5_path, int(row["slice_index"]))
        kspace = torch.from_numpy(sample["kspace"])
        target = robust_normalize_image(torch.as_tensor(sample["reconstruction_rss"], dtype=torch.float32))
        if self.theta_grid_values is None:
            theta_values = sample_theta_sequence(
                count=self.theta_count,
                theta_min=self.theta_min,
                theta_max=self.theta_max,
                min_gap=self.theta_min_gap,
                rng=rng,
            )
        else:
            theta_values = sample_theta_sequence_from_grid(
                theta_grid=self.theta_grid_values,
                count=self.theta_count,
                rng=rng,
            )

        inputs: list[torch.Tensor] = []
        zero_filled_images: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for theta in theta_values:
            mask = build_m4raw_sampling_mask(
                kspace,
                float(theta),
                mode=self.mask_mode,
                center_fraction=self.center_fraction,
                seed=self.mask_seed,
                order_mode=self.mask_order,
                active_threshold=self.active_threshold,
            )
            zero_filled = robust_normalize_image(zero_filled_reconstruction(kspace, mask))
            inputs.append(make_model_input(zero_filled, mask, theta))
            zero_filled_images.append(zero_filled.unsqueeze(0).float())
            masks.append(expand_column_mask(mask, height=zero_filled.shape[-2]).unsqueeze(0))

        return {
            "inputs": torch.stack(inputs, dim=0).float(),
            "zero_filled": torch.stack(zero_filled_images, dim=0).float(),
            "target": target.unsqueeze(0).float(),
            "theta": torch.tensor(theta_values, dtype=torch.float32),
            "mask": torch.stack(masks, dim=0).float(),
            "filename": row["filename"],
            "slice_index": int(row["slice_index"]),
        }


class M4RawResidualUNet(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int = 3,
        out_channels: int = 1,
        residual_scale: float = 1.0,
        clamp_output: bool = True,
    ):
        super().__init__()
        self.backbone = UNet(n_channels_in=in_channels, n_channels_out=out_channels, bilinear=True)
        self.residual_scale = float(residual_scale)
        self.clamp_output = bool(clamp_output)

    def forward(self, inputs: torch.Tensor, theta: torch.Tensor | None = None) -> torch.Tensor:
        if inputs.ndim != 4:
            raise ValueError(f"inputs must have shape (B, C, H, W), got {tuple(inputs.shape)}.")
        zero_filled = inputs[:, :1]
        if theta is None:
            theta_values = inputs[:, 2:3, :1, :1]
        else:
            theta_values = theta.view(-1, 1, 1, 1).to(device=inputs.device, dtype=inputs.dtype)
        gate = torch.clamp(1.0 - theta_values, min=0.0, max=1.0)
        residual = self.backbone(inputs)
        output = zero_filled + self.residual_scale * gate * residual
        if self.clamp_output:
            output = torch.clamp(output, 0.0, 1.0)
        return output


def mean_mse_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.square(pred - target).flatten(start_dim=1).mean(dim=1)


def monotone_path_penalty(losses: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    if losses.ndim != 2:
        raise ValueError(f"losses must have shape (B, K), got {tuple(losses.shape)}.")
    if losses.shape[1] < 2:
        return losses.new_tensor(0.0)
    return torch.relu(losses[:, 1:] - losses[:, :-1] + float(margin)).mean()

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from trajectory_cache import (
    build_input_stack,
    build_manifest_rows,
    load_cache_arrays,
    load_grayscale_tensor,
    load_model,
    make_study_dir,
    read_json,
    read_manifest_rows,
    save_sample_bundle,
    write_json,
    write_manifest,
    write_markdown,
)


FEATURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "foreground_frac_005",
    "foreground_frac_010",
    "foreground_frac_030",
    "total_variation_l1",
    "gradient_energy_l2",
    "center_mass_ratio",
    "border_mass_ratio",
    "high_freq_ratio",
    "row_center_of_mass",
    "col_center_of_mass",
    "entropy_16bin",
]

DEFAULT_LOCAL_GAP_PATCH_SIZE = 4
DEFAULT_LOCAL_GAP_WINDOW_SIZE = 3
LOCAL_GAP_SUMMARY_SPECS = (
    ("mean", None),
    ("var", None),
    ("q75", 0.75),
    ("q90", 0.90),
)


def get_local_gap_summary_keys(
    window_size: int = DEFAULT_LOCAL_GAP_WINDOW_SIZE,
    metric_name: str = "l1",
) -> list[str]:
    return [f"gap_local_monotone{window_size}_{metric_name}_{suffix}" for suffix, _ in LOCAL_GAP_SUMMARY_SPECS]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_default_theta_grid() -> np.ndarray:
    return np.arange(0.04, 1.01, 0.02, dtype=np.float32)


def get_effective_mri_theta_grid(
    width: int = 32,
    min_keep: int = 1,
    max_keep: int | None = None,
) -> np.ndarray:
    if width < 1:
        raise ValueError(f"width must be positive, got {width}.")
    if max_keep is None:
        max_keep = width
    min_keep = int(min_keep)
    max_keep = int(max_keep)
    if min_keep < 1 or max_keep > width or min_keep > max_keep:
        raise ValueError(
            f"Expected 1 <= min_keep <= max_keep <= width, got "
            f"min_keep={min_keep}, max_keep={max_keep}, width={width}."
        )
    keep_counts = np.arange(min_keep, max_keep + 1, dtype=np.float32)
    return (keep_counts / float(width)).astype(np.float32)


def format_float_token(value: float) -> str:
    return f"{value:.4f}".replace(".", "p")


def get_condition_kwargs_from_config(config: dict[str, Any]) -> dict[str, Any]:
    physics_kwargs: dict[str, Any] = {}
    if "center_fraction" in config:
        physics_kwargs["center_fraction"] = config["center_fraction"]
    if "mri_order" in config:
        physics_kwargs["mri_order"] = config["mri_order"]
    if "block_size" in config:
        physics_kwargs["block_size"] = config["block_size"]
    if "base_down_factor" in config:
        physics_kwargs["base_down_factor"] = config["base_down_factor"]
    return {
        "condition_mode": config.get("condition_mode", "none"),
        "physics_mode": config.get("physics_mode", "mri"),
        "physics_kwargs": physics_kwargs,
    }


def weighted_l1_losses(
    recon_batch: torch.Tensor,
    clean_img: torch.Tensor,
    threshold: float = 0.1,
    background_weight: float = 0.05,
) -> np.ndarray:
    clean_batch = clean_img.unsqueeze(0).expand_as(recon_batch)
    diff = (recon_batch - clean_batch).abs()
    foreground = (clean_batch > threshold).float()
    weights = foreground + (1.0 - foreground) * background_weight
    weighted = (diff * weights).mean(dim=(1, 2, 3))
    return weighted.detach().cpu().numpy().astype(np.float32)


def compute_basic_losses(recon_batch: torch.Tensor, clean_img: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    clean_batch = clean_img.unsqueeze(0).expand_as(recon_batch)
    diff = recon_batch - clean_batch
    l1 = diff.abs().mean(dim=(1, 2, 3))
    mse = diff.pow(2).mean(dim=(1, 2, 3))
    return (
        l1.detach().cpu().numpy().astype(np.float32),
        mse.detach().cpu().numpy().astype(np.float32),
    )


def compute_image_features(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    h, w = image.shape

    features = []
    features.append(float(np.mean(image)))
    features.append(float(np.std(image)))
    features.append(float(np.mean(image > 0.05)))
    features.append(float(np.mean(image > 0.10)))
    features.append(float(np.mean(image > 0.30)))

    tv_h = np.abs(np.diff(image, axis=0)).mean() if h > 1 else 0.0
    tv_w = np.abs(np.diff(image, axis=1)).mean() if w > 1 else 0.0
    features.append(float(tv_h + tv_w))

    grad_h = np.square(np.diff(image, axis=0)).mean() if h > 1 else 0.0
    grad_w = np.square(np.diff(image, axis=1)).mean() if w > 1 else 0.0
    features.append(float(grad_h + grad_w))

    total_mass = float(np.sum(image)) + 1e-8
    center_slice_h = slice(h // 4, h - h // 4)
    center_slice_w = slice(w // 4, w - w // 4)
    center_mass = float(np.sum(image[center_slice_h, center_slice_w])) / total_mass
    border_mask = np.ones((h, w), dtype=bool)
    border_mask[center_slice_h, center_slice_w] = False
    border_mass = float(np.sum(image[border_mask])) / total_mass
    features.append(center_mass)
    features.append(border_mass)

    fft = np.fft.fftshift(np.fft.fft2(image))
    energy = np.abs(fft) ** 2
    total_energy = float(np.sum(energy)) + 1e-8
    low_energy = float(np.sum(energy[center_slice_h, center_slice_w])) / total_energy
    features.append(float(max(0.0, 1.0 - low_energy)))

    row_coords = np.linspace(0.0, 1.0, h, dtype=np.float32)
    col_coords = np.linspace(0.0, 1.0, w, dtype=np.float32)
    row_mass = np.sum(image, axis=1)
    col_mass = np.sum(image, axis=0)
    features.append(float(np.sum(row_mass * row_coords) / total_mass))
    features.append(float(np.sum(col_mass * col_coords) / total_mass))

    hist, _ = np.histogram(image, bins=16, range=(0.0, 1.0))
    probs = hist.astype(np.float64)
    probs = probs / max(probs.sum(), 1.0)
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log(probs)) / math.log(16))
    features.append(entropy)

    return np.array(features, dtype=np.float32)


def compute_stack_features(stack: np.ndarray) -> np.ndarray:
    return np.stack([compute_image_features(image) for image in stack], axis=0).astype(np.float32)


def compute_pairwise_distances(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = stack.reshape(stack.shape[0], -1).astype(np.float32)
    diffs = flat[:, None, :] - flat[None, :, :]
    pairwise_l1 = np.mean(np.abs(diffs), axis=-1, dtype=np.float32)
    pairwise_mse = np.mean(np.square(diffs), axis=-1, dtype=np.float32)
    return pairwise_l1.astype(np.float32), pairwise_mse.astype(np.float32)


def _extract_patch_vectors(stack: np.ndarray, patch_size: int) -> np.ndarray:
    if stack.ndim != 3:
        raise ValueError(f"Expected stack with shape (steps, H, W), got {stack.shape}.")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")

    num_steps, height, width = stack.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Patch size {patch_size} does not evenly divide image shape {(height, width)}."
        )

    rows = height // patch_size
    cols = width // patch_size
    patches = stack.reshape(num_steps, rows, patch_size, cols, patch_size)
    patches = patches.transpose(0, 1, 3, 2, 4)
    return patches.reshape(num_steps, rows * cols, patch_size * patch_size).astype(np.float32)


def compute_patchwise_pairwise_distances(
    stack: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    patch_vectors = _extract_patch_vectors(stack, patch_size)
    diffs = patch_vectors[:, None, :, :] - patch_vectors[None, :, :, :]
    pairwise_l1 = np.mean(np.abs(diffs), axis=-1, dtype=np.float32)
    pairwise_mse = np.mean(np.square(diffs), axis=-1, dtype=np.float32)
    return (
        np.transpose(pairwise_l1.astype(np.float32), (2, 0, 1)),
        np.transpose(pairwise_mse.astype(np.float32), (2, 0, 1)),
    )


def _summarize_patch_paths(
    patch_paths: np.ndarray,
    window_size: int,
    metric_name: str,
) -> dict[str, np.ndarray]:
    summary = {
        key: np.full(patch_paths.shape[1], np.nan, dtype=np.float32)
        for key in get_local_gap_summary_keys(window_size=window_size, metric_name=metric_name)
    }

    for step in range(patch_paths.shape[1]):
        valid = patch_paths[:, step]
        valid = valid[np.isfinite(valid)]
        if valid.size == 0:
            continue

        summary[f"gap_local_monotone{window_size}_{metric_name}_mean"][step] = float(np.mean(valid))
        summary[f"gap_local_monotone{window_size}_{metric_name}_var"][step] = float(np.var(valid))
        summary[f"gap_local_monotone{window_size}_{metric_name}_q75"][step] = float(np.quantile(valid, 0.75))
        summary[f"gap_local_monotone{window_size}_{metric_name}_q90"][step] = float(np.quantile(valid, 0.90))

    return summary


def compute_local_gap_summary_features(
    stack: np.ndarray,
    theta_grid: np.ndarray,
    patch_size: int = DEFAULT_LOCAL_GAP_PATCH_SIZE,
    window_size: int = DEFAULT_LOCAL_GAP_WINDOW_SIZE,
    normalize: str = "none",
    metric_name: str = "l1",
) -> dict[str, np.ndarray]:
    if metric_name != "l1":
        raise ValueError(f"Unsupported local gap metric: {metric_name}")

    patchwise_l1, _ = compute_patchwise_pairwise_distances(stack, patch_size=patch_size)
    local_gap_paths = []
    for patch_pairwise in patchwise_l1:
        gap_features = compute_gap_features(
            patch_pairwise,
            theta_grid,
            window_size=window_size,
            normalize=normalize,
        )
        local_gap_paths.append(gap_features["gap_monotone"])

    return _summarize_patch_paths(
        np.stack(local_gap_paths, axis=0).astype(np.float32),
        window_size=window_size,
        metric_name=metric_name,
    )


def compute_oracle_indices(loss_matrix: np.ndarray, c_value: float) -> np.ndarray:
    num_images, num_steps = loss_matrix.shape
    oracle_idx = np.full(num_images, num_steps - 1, dtype=np.int32)
    for image_idx in range(num_images):
        hits = np.flatnonzero(loss_matrix[image_idx] <= c_value)
        if hits.size > 0:
            oracle_idx[image_idx] = int(hits[0])
    return oracle_idx


def compute_gap_features(
    pairwise: np.ndarray,
    theta_grid: np.ndarray,
    window_size: int = 3,
    normalize: str = "none",
) -> dict[str, np.ndarray]:
    if window_size < 1:
        raise ValueError(f"window_size must be positive, got {window_size}.")

    num_steps = pairwise.shape[0]
    prev = np.full(num_steps, np.nan, dtype=np.float32)
    lag2 = np.full(num_steps, np.nan, dtype=np.float32)
    lag3 = np.full(num_steps, np.nan, dtype=np.float32)
    window = np.full(num_steps, np.nan, dtype=np.float32)

    for step in range(num_steps):
        if step >= 1:
            prev[step] = _normalize_gap(pairwise[step, step - 1], theta_grid, step, step - 1, normalize)
        if step >= 2:
            lag2[step] = _normalize_gap(pairwise[step, step - 2], theta_grid, step, step - 2, normalize)
        if step >= 3:
            lag3[step] = _normalize_gap(pairwise[step, step - 3], theta_grid, step, step - 3, normalize)
        if step >= window_size:
            window[step] = np.mean(
                [
                    _normalize_gap(pairwise[step, step - lag], theta_grid, step, step - lag, normalize)
                    for lag in range(1, window_size + 1)
                ],
                dtype=np.float32,
            )

    monotone = np.minimum.accumulate(np.where(np.isnan(window), np.inf, window))
    monotone[np.isinf(monotone)] = np.nan

    return {
        "gap_prev": prev,
        "gap_lag2": lag2,
        "gap_lag3": lag3,
        "gap_window": window,
        "gap_monotone": monotone.astype(np.float32),
    }


def _normalize_gap(value: float, theta_grid: np.ndarray, current_idx: int, past_idx: int, normalize: str) -> float:
    if normalize == "none":
        return float(value)
    if normalize == "linear":
        delta_theta = float(abs(theta_grid[current_idx] - theta_grid[past_idx]))
        if delta_theta <= 1e-8:
            return float(value)
        return float(value / delta_theta)
    raise ValueError(f"Unknown normalize mode: {normalize}")


def compute_loss_auc(loss_row: np.ndarray, theta_grid: np.ndarray) -> float:
    return float(np.trapz(loss_row, theta_grid))


def count_monotonicity_violations(loss_row: np.ndarray, tolerance: float = 1e-6) -> int:
    return int(np.sum(np.diff(loss_row) > tolerance))


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    sorter = np.argsort(values, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(values.size)
    sorted_vals = values[sorter]
    unique_starts = np.r_[0, np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1]
    unique_ends = np.r_[unique_starts[1:], values.size]
    ranks_sorted = np.empty(values.size, dtype=np.float64)
    for start, end in zip(unique_starts, unique_ends):
        ranks_sorted[start:end] = 0.5 * (start + end - 1) + 1.0
    return ranks_sorted[inv]


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 3:
        return float("nan")
    x_valid = x[valid]
    y_valid = y[valid]
    if np.allclose(x_valid, x_valid[0]) or np.allclose(y_valid, y_valid[0]):
        return float("nan")
    x_rank = rankdata(x_valid)
    y_rank = rankdata(y_valid)
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def top_k_indices(values: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.where(np.isfinite(values), np.abs(values), -np.inf)
    order = np.argsort(finite)[::-1]
    return order[: min(k, len(order))]


def write_rankings_csv(
    path: Path,
    feature_names: list[str],
    feature_matrix: np.ndarray,
    target: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for idx, feature_name in enumerate(feature_names):
        score = spearman_corr(feature_matrix[:, idx], target)
        rows.append(
            {
                "feature": feature_name,
                "spearman": score,
                "abs_spearman": abs(score) if math.isfinite(score) else float("nan"),
            }
        )

    rows.sort(key=lambda item: item["abs_spearman"] if math.isfinite(item["abs_spearman"]) else -1.0, reverse=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["feature", "spearman", "abs_spearman"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows

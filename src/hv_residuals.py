from __future__ import annotations

import numpy as np


def compute_keep_counts(theta_grid: np.ndarray, *, width: int, minimum: int = 1) -> np.ndarray:
    theta = np.asarray(theta_grid, dtype=np.float64)
    if theta.ndim != 1:
        raise ValueError(f"theta_grid must be 1D, got shape {theta.shape}.")
    if width < 1:
        raise ValueError(f"width must be positive, got {width}.")
    if minimum < 0:
        raise ValueError(f"minimum must be nonnegative, got {minimum}.")

    keep = np.rint(float(width) * theta).astype(np.int32)
    keep = np.clip(keep, int(minimum), int(width))
    if np.any(np.diff(keep) < 0):
        raise ValueError(f"theta_grid produces decreasing keep counts: {keep.tolist()}.")
    return keep


def compute_mri_next_band_residuals(
    clean_image: np.ndarray,
    recon_stack: np.ndarray,
    trajectory: np.ndarray,
    theta_grid: np.ndarray,
) -> np.ndarray:
    clean = np.asarray(clean_image, dtype=np.float64)
    recon = np.asarray(recon_stack, dtype=np.float64)
    trajectory = np.asarray(trajectory, dtype=np.int64)

    if clean.ndim != 2:
        raise ValueError(f"clean_image must have shape (H, W), got {clean.shape}.")
    if recon.ndim != 3:
        raise ValueError(f"recon_stack must have shape (T, H, W), got {recon.shape}.")
    if recon.shape[1:] != clean.shape:
        raise ValueError(f"recon_stack image shape {recon.shape[1:]} does not match clean_image {clean.shape}.")

    num_steps, height, width = recon.shape
    if trajectory.ndim != 1 or trajectory.shape[0] < width:
        raise ValueError(f"trajectory must be 1D with at least {width} entries, got {trajectory.shape}.")
    if np.any(trajectory[:width] < 0) or np.any(trajectory[:width] >= width):
        raise ValueError("trajectory contains column indices outside the image width.")

    keep_counts = compute_keep_counts(theta_grid, width=width, minimum=1)
    if keep_counts.shape[0] != num_steps:
        raise ValueError(f"theta_grid length {keep_counts.shape[0]} does not match recon steps {num_steps}.")

    residuals = np.zeros(num_steps, dtype=np.float64)
    normalizer = float(height * width)
    for step in range(1, num_steps):
        prev_keep = int(keep_counts[step - 1])
        cur_keep = int(keep_counts[step])
        if cur_keep <= prev_keep:
            continue
        new_columns = trajectory[prev_keep:cur_keep]
        image_residual = clean - recon[step - 1]
        k_residual = np.fft.fftshift(np.fft.fft2(image_residual, norm="ortho"))
        residuals[step] = float(np.sum(np.abs(k_residual[:, new_columns]) ** 2) / normalizer)
    return residuals.astype(np.float32)

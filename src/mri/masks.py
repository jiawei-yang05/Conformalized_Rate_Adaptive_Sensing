from __future__ import annotations

import numpy as np


def active_phase_column_mask(
    kspace: np.ndarray,
    *,
    relative_threshold: float = 1e-8,
    absolute_threshold: float = 1e-12,
) -> np.ndarray:
    """Detect phase-encoding columns with non-negligible k-space energy."""
    values = np.asarray(kspace)
    if values.ndim != 3:
        raise ValueError(f"kspace must have shape (coils, height, width), got {values.shape}.")
    line_energy = np.sqrt(np.sum(np.abs(values) ** 2, axis=(0, 1)))
    threshold = max(float(absolute_threshold), float(relative_threshold) * float(np.max(line_energy)))
    active = line_energy > threshold
    if not np.any(active):
        raise ValueError("No active phase-encoding columns detected in kspace.")
    return active.astype(bool)


def active_phase_column_bounds(
    kspace: np.ndarray,
    *,
    relative_threshold: float = 1e-8,
    absolute_threshold: float = 1e-12,
) -> tuple[int, int, int]:
    """Return inclusive start/end bounds and count for active phase columns."""
    active = active_phase_column_mask(
        kspace,
        relative_threshold=relative_threshold,
        absolute_threshold=absolute_threshold,
    )
    indices = np.flatnonzero(active)
    return int(indices[0]), int(indices[-1]), int(indices.size)


def _num_low_frequency_columns(num_cols: int, center_fraction: float) -> int:
    if not 0.0 <= center_fraction <= 1.0:
        raise ValueError(f"center_fraction must lie in [0, 1], got {center_fraction}.")
    return min(num_cols, max(1, int(round(num_cols * center_fraction))))


def build_nested_cartesian_order(
    num_cols: int,
    *,
    center_fraction: float = 0.08,
    seed: int = 0,
    order_mode: str = "random_outer",
) -> np.ndarray:
    """
    Build a nested phase-encoding order for Cartesian masks.

    `random_outer` keeps the legacy behavior: a low-frequency center band comes
    first, then outer columns are added in a seeded random order. `low_to_high`
    uses one deterministic center-out order, so each prefix is the lowest-frequency
    set of phase columns for that width.
    """
    if num_cols < 1:
        raise ValueError(f"num_cols must be positive, got {num_cols}.")
    if order_mode == "low_to_high":
        center = num_cols // 2
        columns = sorted(
            range(num_cols),
            key=lambda col: (abs(col - center), 0 if col < center else 1),
        )
        return np.asarray(columns, dtype=np.int64)
    if order_mode != "random_outer":
        raise ValueError(f"Unknown order_mode {order_mode!r}; expected 'random_outer' or 'low_to_high'.")

    num_low_freqs = _num_low_frequency_columns(num_cols, center_fraction)
    pad = (num_cols - num_low_freqs + 1) // 2
    center_cols = np.arange(pad, pad + num_low_freqs, dtype=np.int64)
    outer_cols = np.concatenate(
        [
            np.arange(0, pad, dtype=np.int64),
            np.arange(pad + num_low_freqs, num_cols, dtype=np.int64),
        ]
    )
    rng = np.random.default_rng(seed)
    outer_cols = rng.permutation(outer_cols)
    return np.concatenate([center_cols, outer_cols]).astype(np.int64)


def build_cartesian_mask(
    num_cols: int,
    theta: float,
    *,
    center_fraction: float = 0.08,
    seed: int = 0,
    minimum: int = 1,
    order_mode: str = "random_outer",
) -> np.ndarray:
    """Return a 1D nested Cartesian mask over phase-encoding columns."""
    if not 0.0 < float(theta) <= 1.0:
        raise ValueError(f"theta must lie in (0, 1], got {theta}.")
    order = build_nested_cartesian_order(
        num_cols,
        center_fraction=center_fraction,
        seed=seed,
        order_mode=order_mode,
    )
    num_keep = int(round(num_cols * float(theta)))
    num_keep = min(num_cols, max(int(minimum), num_keep))
    mask = np.zeros(num_cols, dtype=np.float32)
    mask[order[:num_keep]] = 1.0
    return mask


def build_active_support_cartesian_mask(
    kspace: np.ndarray,
    theta: float,
    *,
    center_fraction: float = 0.08,
    seed: int = 0,
    minimum: int = 1,
    relative_threshold: float = 1e-8,
    absolute_threshold: float = 1e-12,
    order_mode: str = "random_outer",
) -> np.ndarray:
    """Return a nested Cartesian mask over detected active phase columns only."""
    active = active_phase_column_mask(
        kspace,
        relative_threshold=relative_threshold,
        absolute_threshold=absolute_threshold,
    )
    active_indices = np.flatnonzero(active)
    support_width = int(active_indices.size)
    support_order = build_nested_cartesian_order(
        support_width,
        center_fraction=center_fraction,
        seed=seed,
        order_mode=order_mode,
    )
    num_keep = int(round(support_width * float(theta)))
    num_keep = min(support_width, max(int(minimum), num_keep))
    selected = active_indices[support_order[:num_keep]]
    mask = np.zeros(active.shape[0], dtype=np.float32)
    mask[selected] = 1.0
    return mask

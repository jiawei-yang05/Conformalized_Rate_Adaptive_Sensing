"""Small exact weighted-quantile helpers for the Vertical comparison study."""

from __future__ import annotations

import numpy as np


def weighted_quantile_rows(
    sorted_values: np.ndarray,
    sorted_weights: np.ndarray,
    quantile: float,
) -> np.ndarray:
    """Return the first value whose row-wise cumulative weight reaches quantile."""
    values = np.asarray(sorted_values, dtype=np.float64)
    weights = np.asarray(sorted_weights, dtype=np.float64)
    if values.ndim != 1 or weights.ndim != 2 or weights.shape[1] != values.size:
        raise ValueError("sorted_values and sorted_weights have incompatible shapes.")
    if not (0.0 < float(quantile) <= 1.0):
        raise ValueError("quantile must lie in (0, 1].")
    cumulative = np.cumsum(weights, axis=1)
    indices = np.argmax(cumulative >= float(quantile), axis=1)
    indices = np.where(cumulative[:, -1] >= float(quantile), indices, values.size - 1)
    # 等权时直接使用顺序统计量，避免 0.1 累加九次后小于 0.9。
    uniform = np.all(weights == weights[:, :1], axis=1)
    indices[uniform] = int(np.ceil(quantile * values.size)) - 1
    return values[indices]


def augmented_weighted_quantile_rows(
    sorted_values: np.ndarray,
    cumulative_calibration_weights: np.ndarray,
    base_quantile_indices: np.ndarray,
    query_residuals: np.ndarray,
    query_masses: np.ndarray,
    quantile: float,
) -> np.ndarray:
    """Quantiles after adding one query atom to every calibration row.

    ``cumulative_calibration_weights[j]`` is the leave-one-out calibration
    CDF for row ``j`` on the common sorted residual support.  The query atom
    has residual ``query_residuals[i]`` and row-specific mass
    ``query_masses[i, j]``.  The result has shape ``(i, j)``.
    """
    values = np.asarray(sorted_values, dtype=np.float64)
    cumulative = np.asarray(cumulative_calibration_weights, dtype=np.float64)
    base_indices = np.asarray(base_quantile_indices, dtype=np.int32)
    residuals = np.asarray(query_residuals, dtype=np.float64)
    masses = np.asarray(query_masses, dtype=np.float64)
    if values.ndim != 1 or cumulative.ndim != 2 or cumulative.shape[1] != values.size:
        raise ValueError("sorted_values and cumulative_calibration_weights have incompatible shapes.")
    if base_indices.shape != (cumulative.shape[0],):
        raise ValueError("base_quantile_indices must have one entry per calibration row.")
    if residuals.ndim != 1 or masses.shape != (residuals.size, cumulative.shape[0]):
        raise ValueError("query_residuals and query_masses have incompatible shapes.")
    if not (0.0 < float(quantile) <= 1.0):
        raise ValueError("quantile must lie in (0, 1].")
    if np.any(masses < 0.0) or np.any(masses > 1.0):
        raise ValueError("query_masses must lie in [0, 1].")

    num_queries, num_rows = masses.shape
    row_indices = np.broadcast_to(np.arange(num_rows, dtype=np.int32), (num_queries, num_rows))
    insertion = np.searchsorted(values, residuals, side="right")
    cdf_before = np.zeros((num_queries, num_rows), dtype=np.float64)
    has_before = insertion > 0
    if np.any(has_before):
        cdf_before[:, :] = np.where(
            has_before[:, None],
            cumulative[row_indices, np.maximum(insertion - 1, 0)[:, None]],
            0.0,
        )
    row_grid = row_indices

    def lower_bound(targets: np.ndarray, upper_bound: np.ndarray) -> np.ndarray:
        lower = np.zeros((num_queries, num_rows), dtype=np.int32)
        upper = np.broadcast_to(upper_bound, (num_queries, num_rows)).copy()
        while np.any(lower < upper):
            middle = (lower + upper) // 2
            middle_cdf = cumulative[row_grid, middle]
            go_left = middle_cdf >= targets
            upper = np.where(go_left, middle, upper)
            lower = np.where(go_left, lower, middle + 1)
        return np.minimum(lower, values.size - 1)

    # If the query atom is above the desired calibration quantile, the
    # required calibration mass is q/(1-pi); if it is below, it is
    # (q-pi)/(1-pi).  Both bounds are found by vectorized binary search.
    # A logistic query mass can round to exactly one when all calibration
    # kernels underflow.  Its augmented distribution is then the query atom,
    # which is also the continuous pi -> 1 limit below.
    full_query_mass = masses == 1.0
    safe_masses = np.minimum(masses, np.nextafter(1.0, 0.0))
    target_before = (float(quantile) - safe_masses) / (1.0 - safe_masses)
    before_indices = lower_bound(target_before, base_indices)
    target_after = float(quantile) / (1.0 - safe_masses)
    after_valid = target_after <= 1.0
    after_indices = lower_bound(np.minimum(target_after, 1.0), np.full(num_rows, values.size - 1, dtype=np.int32))
    before_values = values[before_indices]
    after_values = values[after_indices]
    broadcast_residuals = np.broadcast_to(residuals[:, None], (num_queries, num_rows))
    result = before_values.copy()
    query_below_before = broadcast_residuals < before_values
    query_reaches = query_below_before & ((1.0 - masses) * cdf_before + masses >= float(quantile))
    result[query_below_before & ~query_reaches] = before_values[query_below_before & ~query_reaches]
    result[query_reaches] = broadcast_residuals[query_reaches]
    query_after_before = ~query_below_before
    use_after = query_after_before & after_valid & (after_values <= broadcast_residuals)
    result[use_after] = after_values[use_after]
    result[query_after_before & ~use_after] = broadcast_residuals[query_after_before & ~use_after]
    result[full_query_mass] = broadcast_residuals[full_query_mass]
    return result

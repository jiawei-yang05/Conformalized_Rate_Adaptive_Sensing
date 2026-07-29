from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np


@dataclass
class MonotonePolynomialFit:
    order: int
    coefficients: np.ndarray
    basis_scale: float
    objective: float
    success: bool
    message: str
    used_unconstrained: bool


@dataclass
class HorizontalFitResult:
    selected_order: int
    cv_loss: float
    fit: MonotonePolynomialFit
    log_fitted_path: np.ndarray
    residual_fitted_path: np.ndarray
    horizontal_idx: int
    fit_success: bool
    message: str


@dataclass
class HorizontalPredictionResult:
    observed_steps: np.ndarray
    log_history: np.ndarray
    selected_order: np.ndarray
    cv_loss: np.ndarray
    horizontal_idx: np.ndarray
    fit_success: np.ndarray
    fit_messages: list[str]
    log_fitted_paths: np.ndarray
    residual_fitted_paths: np.ndarray


@dataclass
class VerticalWeightConfig:
    mode: str = "scalar_softmax"
    temperature: float = 1.0
    temperature_vector: np.ndarray | None = None


@dataclass(frozen=True)
class HVVariantConfig:
    name: str
    horizontal_stop_min_step: int
    support_min_step: int
    target_floor: int
    physical_floor: int


@dataclass
class CoordinateTemperatureTuningResult:
    history_scaling: str
    temperature_vector: np.ndarray
    standardized_temperature_vector: np.ndarray
    bandwidth_vector: np.ndarray
    history_mean: np.ndarray
    history_std: np.ndarray
    a0: float
    a: float
    m: int
    lambda_value: float
    lambda_max: float
    lambda_grid_index: int
    mean_pinball_loss: float
    empirical_coverage: float
    understop_rate: float
    avg_upper_prediction: float
    median_ess: float
    min_ess: float
    median_max_weight: float
    max_max_weight: float
    loo_hv_prediction: np.ndarray
    loo_upper_prediction: np.ndarray
    candidate_rows: list[dict[str, Any]]


@dataclass
class ScalarTemperatureTuningResult:
    temperature: float
    mean_squared_error: float
    horizontal_mean_squared_error: float
    median_ess: float
    min_ess: float
    median_max_weight: float
    max_max_weight: float
    loo_hv_prediction: np.ndarray
    candidate_temperatures: np.ndarray
    candidate_mean_squared_errors: np.ndarray
    candidate_rows: list[dict[str, Any]]
    grid_stop_reason: str


@dataclass
class VerticalTemperatureTuningResult:
    temperature_vector: np.ndarray
    mean_squared_error: float
    horizontal_mean_squared_error: float
    median_ess: float
    min_ess: float
    median_max_weight: float
    max_max_weight: float
    loo_hv_prediction: np.ndarray
    candidate_temperature_vectors: np.ndarray
    candidate_mean_squared_errors: np.ndarray
    candidate_rows: list[dict[str, Any]]


@dataclass
class HVConformalResult:
    predicted_idx: int
    support: np.ndarray
    p_values: np.ndarray
    accepted_mask: np.ndarray
    set_size: int
    min_p_value: float
    max_p_value: float
    selected_bandwidth_idx: np.ndarray | None = None
    selected_temperature_vector: np.ndarray | None = None


@dataclass
class CandidateSpecificBandwidthPrecomputation:
    calibration_history: np.ndarray
    calibration_target_star: np.ndarray
    calibration_residual: np.ndarray
    candidate_temperature_vectors: np.ndarray
    calibration_log_denominator: np.ndarray
    calibration_neighbor_mean: np.ndarray
    target_floor: int


def _validate_query_atom_mode(query_atom_mode: str) -> str:
    mode = str(query_atom_mode).lower()
    if mode not in {"candidate", "one"}:
        raise ValueError(f"query_atom_mode must be 'candidate' or 'one', got {query_atom_mode!r}.")
    return mode


def _validate_p_value_mode(p_value_mode: str) -> str:
    mode = str(p_value_mode).lower()
    if mode not in {"global", "binwise", "target_binwise"}:
        raise ValueError(f"p_value_mode must be 'global', 'binwise', or 'target_binwise', got {p_value_mode!r}.")
    return mode


def _validate_target_bin_count(target_bin_count: int | None) -> int | None:
    if target_bin_count is None:
        return None
    count = int(target_bin_count)
    if count <= 0:
        raise ValueError(f"target_bin_count must be positive when provided, got {target_bin_count}.")
    return count


def _bin_start_stop(num_points: int, bin_size: int, rank: int) -> tuple[int, int]:
    full_bins, remainder = divmod(int(num_points), int(bin_size))
    if remainder and remainder < (0.5 * float(bin_size)) and full_bins > 0:
        merged_start = (full_bins - 1) * int(bin_size)
        if int(rank) >= merged_start:
            return merged_start, int(num_points)
    start = (int(rank) // int(bin_size)) * int(bin_size)
    return start, min(start + int(bin_size), int(num_points))


def _pilot_order(pilots: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return np.lexsort((np.asarray(scores, dtype=np.float64), np.asarray(pilots, dtype=np.float64)))


def _p_value_from_scores_and_pilots(scores: np.ndarray, pilots: np.ndarray, *, p_value_mode: str) -> float:
    mode = _validate_p_value_mode(p_value_mode)
    scores = np.asarray(scores, dtype=np.float64)
    pilots = np.asarray(pilots, dtype=np.float64)
    if scores.shape != pilots.shape or scores.ndim != 1:
        raise ValueError("scores and pilots must be aligned 1D arrays.")
    if mode == "global":
        return float(np.mean(scores >= scores[-1]))

    num_points = scores.shape[0]
    bin_size = min(int(np.ceil(0.1 * float(num_points))), 200)
    order = _pilot_order(pilots, scores)
    query_rank = int(np.flatnonzero(order == num_points - 1)[0])
    start, stop = _bin_start_stop(num_points, bin_size, query_rank)
    group = order[start:stop]
    return float(np.mean(scores[group] >= scores[-1]))


def _target_bin_group(
    scores: np.ndarray,
    targets: np.ndarray,
    *,
    target_floor: int,
    target_bin_count: int | None = None,
) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if scores.shape != targets.shape or scores.ndim != 1:
        raise ValueError("scores and targets must be aligned 1D arrays.")
    quantile_bin_count = _validate_target_bin_count(target_bin_count)

    floor = float(target_floor)
    if targets[-1] == floor:
        return np.flatnonzero(targets == floor)

    above_floor = np.flatnonzero(targets > floor)
    order = above_floor[np.lexsort((scores[above_floor], targets[above_floor]))]
    query_rank = int(np.flatnonzero(order == targets.shape[0] - 1)[0])
    if quantile_bin_count is not None:
        bin_count = min(quantile_bin_count, order.shape[0])
        for group in np.array_split(order, bin_count):
            if np.any(group == targets.shape[0] - 1):
                return group
        raise RuntimeError("Target-binwise quantile split lost the query point.")
    bin_size = min(int(np.ceil(0.1 * float(targets.shape[0]))), 200)
    start, stop = _bin_start_stop(order.shape[0], bin_size, query_rank)
    return order[start:stop]


def _validate_optional_rank_values(
    rank_values: np.ndarray | None,
    *,
    expected_shape: tuple[int, ...],
    name: str,
) -> np.ndarray | None:
    if rank_values is None:
        return None
    values = np.asarray(rank_values, dtype=np.float64)
    if values.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite values.")
    return values


@dataclass
class HorizontalCacheDataset:
    theta_grid: np.ndarray
    loss_matrix: np.ndarray
    oracle_idx: np.ndarray
    one_step_residuals: np.ndarray
    calibration_idx: np.ndarray
    test_idx: np.ndarray
    manifest_rows: list[dict[str, str]]
    residual_source: str
    oracle_loss: str


def resolve_hv_variant(variant: str, *, t0: int) -> HVVariantConfig:
    name = str(variant).lower().replace("-", "_")
    t0 = int(t0)
    if t0 < 1:
        raise ValueError(f"t0 must be at least 1 for HV variants, got {t0}.")
    if name == "floor":
        return HVVariantConfig(
            name="floor",
            horizontal_stop_min_step=t0,
            support_min_step=t0,
            target_floor=t0,
            physical_floor=t0,
        )
    if name in {"no_floor", "nofloor"}:
        return HVVariantConfig(
            name="no_floor",
            horizontal_stop_min_step=1,
            support_min_step=1,
            target_floor=1,
            physical_floor=t0,
        )
    raise ValueError(f"Unknown HV variant={variant!r}; expected 'floor' or 'no_floor'.")


def _compute_oracle_indices(loss_matrix: np.ndarray, c_value: float) -> np.ndarray:
    losses = np.asarray(loss_matrix, dtype=np.float64)
    if losses.ndim != 2:
        raise ValueError(f"loss_matrix must be 2D, got shape {losses.shape}.")
    if c_value < 0.0:
        raise ValueError(f"c_value must be nonnegative, got {c_value}.")

    oracle_idx = np.full(losses.shape[0], losses.shape[1] - 1, dtype=np.int32)
    for image_idx in range(losses.shape[0]):
        hits = np.flatnonzero(losses[image_idx] <= float(c_value))
        if hits.size > 0:
            oracle_idx[image_idx] = int(hits[0])
    return oracle_idx


def _split_indices_from_manifest(manifest_rows: list[dict[str, str]], num_rows: int) -> tuple[np.ndarray, np.ndarray]:
    if not manifest_rows:
        all_idx = np.arange(num_rows, dtype=np.int32)
        return all_idx, all_idx
    if len(manifest_rows) != num_rows:
        raise ValueError(f"manifest_rows length {len(manifest_rows)} does not match residual rows {num_rows}.")

    calibration = [idx for idx, row in enumerate(manifest_rows) if row.get("split_role") == "calibration"]
    test = [idx for idx, row in enumerate(manifest_rows) if row.get("split_role") == "test"]
    return np.asarray(calibration, dtype=np.int32), np.asarray(test, dtype=np.int32)


def build_horizontal_cache_dataset(
    arrays: dict[str, Any],
    *,
    c_value: float,
    oracle_loss: str = "mse",
    residual_source: str = "horizontal_one_step_residual",
) -> HorizontalCacheDataset:
    if "theta_grid" not in arrays:
        raise KeyError("Missing theta_grid in cache arrays.")
    theta_grid = np.asarray(arrays["theta_grid"], dtype=np.float64)
    if theta_grid.ndim != 1:
        raise ValueError(f"theta_grid must be 1D, got shape {theta_grid.shape}.")

    loss_key = f"loss_{oracle_loss}"
    if loss_key not in arrays:
        raise KeyError(f"Missing {loss_key} in cache arrays.")
    loss_matrix = np.asarray(arrays[loss_key], dtype=np.float64)
    if loss_matrix.ndim != 2:
        raise ValueError(f"{loss_key} must be 2D, got shape {loss_matrix.shape}.")
    if loss_matrix.shape[1] != theta_grid.shape[0]:
        raise ValueError(
            f"{loss_key} step axis must match theta_grid, got {loss_matrix.shape[1]} and {theta_grid.shape[0]}."
        )

    if residual_source not in arrays:
        raise KeyError(f"Missing residual_source={residual_source!r} in cache arrays.")
    one_step_residuals = np.asarray(arrays[residual_source], dtype=np.float64)
    if one_step_residuals.shape != loss_matrix.shape:
        raise ValueError(
            f"residual_source={residual_source!r} must have shape {loss_matrix.shape}, "
            f"got {one_step_residuals.shape}."
        )
    if not np.all(np.isfinite(one_step_residuals)):
        raise ValueError(f"residual_source={residual_source!r} contains non-finite values.")
    if np.any(one_step_residuals < 0.0):
        raise ValueError(f"residual_source={residual_source!r} must be nonnegative.")

    manifest_rows = list(arrays.get("manifest_rows", []))
    calibration_idx, test_idx = _split_indices_from_manifest(manifest_rows, loss_matrix.shape[0])
    oracle_idx = _compute_oracle_indices(loss_matrix, c_value)

    return HorizontalCacheDataset(
        theta_grid=theta_grid.astype(np.float64),
        loss_matrix=loss_matrix.astype(np.float64),
        oracle_idx=oracle_idx.astype(np.int32),
        one_step_residuals=one_step_residuals.astype(np.float64),
        calibration_idx=calibration_idx,
        test_idx=test_idx,
        manifest_rows=manifest_rows,
        residual_source=residual_source,
        oracle_loss=oracle_loss,
    )


def fit_horizontal_predictions_from_cache(
    arrays: dict[str, Any],
    *,
    c_value: float,
    t0: int,
    stop_min_step: int | None = None,
    oracle_loss: str = "mse",
    residual_source: str = "horizontal_one_step_residual",
    subset_indices: np.ndarray | None = None,
    qmax: int = 5,
    num_folds: int = 5,
    eps: float = 1e-8,
) -> tuple[HorizontalCacheDataset, HorizontalPredictionResult]:
    dataset = build_horizontal_cache_dataset(
        arrays,
        c_value=c_value,
        oracle_loss=oracle_loss,
        residual_source=residual_source,
    )
    residuals = dataset.one_step_residuals
    if subset_indices is not None:
        indices = np.asarray(subset_indices, dtype=np.int32)
        residuals = residuals[indices]

    predictions = fit_horizontal_predictions(
        residuals,
        c_value=c_value,
        t0=t0,
        num_steps_total=dataset.theta_grid.shape[0],
        stop_min_step=stop_min_step,
        qmax=qmax,
        num_folds=num_folds,
        eps=eps,
    )
    return dataset, predictions


def _validate_num_steps(num_steps: int) -> int:
    num_steps = int(num_steps)
    if num_steps < 2:
        raise ValueError(f"num_steps must be at least 2, got {num_steps}.")
    return num_steps


def _validate_t0(t0: int, num_steps: int) -> int:
    t0 = int(t0)
    num_steps = _validate_num_steps(num_steps)
    if t0 < 1 or t0 >= num_steps:
        raise ValueError(f"t0 must lie in [1, {num_steps - 1}], got {t0}.")
    return t0


def polynomial_design(steps: np.ndarray, *, t0: int, order: int, basis_scale: float) -> np.ndarray:
    steps = np.asarray(steps, dtype=np.float64)
    order = int(order)
    if order < 0:
        raise ValueError(f"order must be nonnegative, got {order}.")
    basis_scale = float(basis_scale)
    if basis_scale <= 0.0:
        raise ValueError(f"basis_scale must be positive, got {basis_scale}.")

    x = (steps - float(t0)) / basis_scale
    return np.vstack([np.power(x, power) for power in range(order + 1)]).T


def default_basis_scale(num_steps: int, t0: int, first_step: int = 1) -> float:
    num_steps = _validate_num_steps(num_steps)
    t0 = _validate_t0(t0, num_steps)
    all_steps = np.arange(int(first_step), num_steps, dtype=np.float64)
    return float(max(1.0, np.max(np.abs(all_steps - float(t0)))))


def monotone_constraint_matrix(
    *,
    num_steps: int,
    t0: int,
    order: int,
    basis_scale: float,
    first_step: int = 1,
) -> np.ndarray:
    num_steps = _validate_num_steps(num_steps)
    t0 = _validate_t0(t0, num_steps)
    if first_step < 0 or first_step >= num_steps - 1:
        raise ValueError(f"first_step must lie in [0, {num_steps - 2}], got {first_step}.")

    left_steps = np.arange(int(first_step), num_steps - 1, dtype=np.float64)
    right_steps = left_steps + 1.0
    left = polynomial_design(left_steps, t0=t0, order=order, basis_scale=basis_scale)
    right = polynomial_design(right_steps, t0=t0, order=order, basis_scale=basis_scale)
    return left - right


def _unconstrained_lstsq(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return np.asarray(coefficients, dtype=np.float64)


def _objective_and_grad(design: np.ndarray, values: np.ndarray):
    def objective(coefficients: np.ndarray) -> float:
        residual = design @ coefficients - values
        return float(0.5 * np.dot(residual, residual))

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        residual = design @ coefficients - values
        return design.T @ residual

    return objective, gradient


def fit_monotone_polynomial(
    observed_steps: np.ndarray,
    observed_values: np.ndarray,
    *,
    t0: int,
    num_steps: int,
    order: int,
    basis_scale: float | None = None,
    first_monotone_step: int = 1,
    tolerance: float = 1e-9,
    maxiter: int = 200,
) -> MonotonePolynomialFit:
    observed_steps = np.asarray(observed_steps, dtype=np.float64)
    observed_values = np.asarray(observed_values, dtype=np.float64)
    num_steps = _validate_num_steps(num_steps)
    t0 = _validate_t0(t0, num_steps)
    order = int(order)
    if order < 0:
        raise ValueError(f"order must be nonnegative, got {order}.")
    if observed_steps.ndim != 1 or observed_values.ndim != 1:
        raise ValueError("observed_steps and observed_values must be 1D arrays.")
    if observed_steps.shape[0] != observed_values.shape[0]:
        raise ValueError(
            f"observed_steps and observed_values must have equal length, got "
            f"{observed_steps.shape[0]} and {observed_values.shape[0]}."
        )
    if observed_steps.size < 1:
        raise ValueError("At least one observed step is required.")
    if not np.all(np.isfinite(observed_values)):
        raise ValueError("observed_values must be finite.")

    scale = default_basis_scale(num_steps, t0, first_step=first_monotone_step) if basis_scale is None else float(basis_scale)
    design = polynomial_design(observed_steps, t0=t0, order=order, basis_scale=scale)
    constraint_matrix = monotone_constraint_matrix(
        num_steps=num_steps,
        t0=t0,
        order=order,
        basis_scale=scale,
        first_step=first_monotone_step,
    )
    unconstrained = _unconstrained_lstsq(design, observed_values)
    objective, gradient = _objective_and_grad(design, observed_values)

    if np.all(constraint_matrix @ unconstrained >= -tolerance):
        return MonotonePolynomialFit(
            order=order,
            coefficients=unconstrained,
            basis_scale=scale,
            objective=objective(unconstrained),
            success=True,
            message="unconstrained fit satisfies monotonicity",
            used_unconstrained=True,
        )

    try:
        from scipy.optimize import LinearConstraint, minimize
    except Exception as exc:  # pragma: no cover - exercised only when scipy is absent.
        raise RuntimeError("scipy.optimize is required for constrained monotone polynomial fitting.") from exc

    linear_constraint = LinearConstraint(
        constraint_matrix,
        lb=np.zeros(constraint_matrix.shape[0], dtype=np.float64),
        ub=np.full(constraint_matrix.shape[0], np.inf, dtype=np.float64),
    )
    result = minimize(
        objective,
        unconstrained,
        jac=gradient,
        constraints=[linear_constraint],
        method="SLSQP",
        options={"ftol": tolerance, "maxiter": int(maxiter), "disp": False},
    )

    coefficients = np.asarray(result.x, dtype=np.float64)
    constraints_ok = bool(np.all(constraint_matrix @ coefficients >= -1e-7))
    success = bool(result.success and constraints_ok)
    message = str(result.message)
    if result.success and not constraints_ok:
        message = "optimizer reported success but monotone constraints were violated"

    return MonotonePolynomialFit(
        order=order,
        coefficients=coefficients,
        basis_scale=scale,
        objective=objective(coefficients),
        success=success,
        message=message,
        used_unconstrained=False,
    )


def predict_log_path(fit: MonotonePolynomialFit, *, num_steps: int, t0: int, first_step: int = 1) -> np.ndarray:
    num_steps = _validate_num_steps(num_steps)
    t0 = _validate_t0(t0, num_steps)
    steps = np.arange(int(first_step), num_steps, dtype=np.float64)
    design = polynomial_design(steps, t0=t0, order=fit.order, basis_scale=fit.basis_scale)
    return np.asarray(design @ fit.coefficients, dtype=np.float64)


def _fold_indices(num_points: int, num_folds: int) -> list[np.ndarray]:
    num_points = int(num_points)
    if num_points < 2:
        raise ValueError("At least two observed points are required for cross-validation.")
    num_folds = max(2, min(int(num_folds), num_points))
    indices = np.arange(num_points, dtype=np.int32)
    return [indices[fold::num_folds] for fold in range(num_folds) if indices[fold::num_folds].size > 0]


def select_monotone_polynomial_order(
    observed_steps: np.ndarray,
    observed_values: np.ndarray,
    *,
    t0: int,
    num_steps: int,
    qmax: int = 5,
    num_folds: int = 5,
    basis_scale: float | None = None,
    first_monotone_step: int = 1,
) -> tuple[int, float, list[dict[str, Any]]]:
    observed_steps = np.asarray(observed_steps, dtype=np.float64)
    observed_values = np.asarray(observed_values, dtype=np.float64)
    if observed_steps.size < 2:
        raise ValueError("At least two observed points are required for order selection.")
    max_order = min(int(qmax), int(observed_steps.size) - 1)
    if max_order < 1:
        raise ValueError(f"qmax leaves no candidate order, got qmax={qmax}.")

    folds = _fold_indices(observed_steps.size, num_folds)
    candidate_rows: list[dict[str, Any]] = []
    best_key: tuple[float, int] | None = None
    best_order: int | None = None

    for order in range(1, max_order + 1):
        fold_losses: list[float] = []
        fold_success = True
        messages: list[str] = []
        for validation_idx in folds:
            train_mask = np.ones(observed_steps.size, dtype=bool)
            train_mask[validation_idx] = False
            if np.sum(train_mask) < 1:
                fold_success = False
                messages.append("fold has no training points")
                continue
            try:
                fit = fit_monotone_polynomial(
                    observed_steps[train_mask],
                    observed_values[train_mask],
                    t0=t0,
                    num_steps=num_steps,
                    order=order,
                    basis_scale=basis_scale,
                    first_monotone_step=first_monotone_step,
                )
                if not fit.success:
                    fold_success = False
                validation_design = polynomial_design(
                    observed_steps[validation_idx],
                    t0=t0,
                    order=order,
                    basis_scale=fit.basis_scale,
                )
                residual = validation_design @ fit.coefficients - observed_values[validation_idx]
                fold_losses.append(float(np.mean(np.square(residual))))
                messages.append(fit.message)
            except Exception as exc:
                fold_success = False
                messages.append(repr(exc))

        cv_loss = float(np.mean(fold_losses)) if fold_losses else float("inf")
        candidate_rows.append(
            {
                "order": order,
                "cv_loss": cv_loss,
                "success": fold_success,
                "message": "; ".join(messages),
            }
        )
        key = (cv_loss, order)
        if np.isfinite(cv_loss) and (best_key is None or key < best_key):
            best_key = key
            best_order = order

    if best_order is None or best_key is None:
        raise RuntimeError("No monotone polynomial order candidate could be fit.")
    return best_order, float(best_key[0]), candidate_rows


def fit_horizontal_for_image(
    one_step_residuals: np.ndarray,
    *,
    c_value: float,
    t0: int,
    num_steps_total: int | None = None,
    stop_min_step: int | None = None,
    qmax: int = 5,
    num_folds: int = 5,
    eps: float = 1e-8,
    first_monotone_step: int = 1,
) -> HorizontalFitResult:
    residuals = np.asarray(one_step_residuals, dtype=np.float64)
    if residuals.ndim != 1:
        raise ValueError(f"one_step_residuals must be 1D, got shape {residuals.shape}.")
    observed_num_steps = _validate_num_steps(residuals.shape[0])
    num_steps = observed_num_steps if num_steps_total is None else _validate_num_steps(num_steps_total)
    if num_steps < observed_num_steps:
        raise ValueError(
            f"num_steps_total must be at least the residual prefix length, got {num_steps} and {observed_num_steps}."
        )
    t0 = _validate_t0(t0, num_steps)
    if observed_num_steps <= t0:
        raise ValueError(
            f"one_step_residuals must include steps 0..t0; got length {observed_num_steps} for t0={t0}."
        )
    min_step = t0 if stop_min_step is None else int(stop_min_step)
    if min_step < 0 or min_step >= num_steps:
        raise ValueError(f"stop_min_step must lie in [0, {num_steps - 1}], got {min_step}.")
    if c_value < 0.0:
        raise ValueError(f"c_value must be nonnegative, got {c_value}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    observed_steps = np.arange(int(first_monotone_step), t0 + 1, dtype=np.int32)
    observed_values = np.log(np.maximum(residuals[observed_steps], 0.0) + float(eps))
    basis_scale = default_basis_scale(num_steps, t0, first_step=first_monotone_step)

    order, cv_loss, _ = select_monotone_polynomial_order(
        observed_steps,
        observed_values,
        t0=t0,
        num_steps=num_steps,
        qmax=qmax,
        num_folds=num_folds,
        basis_scale=basis_scale,
        first_monotone_step=first_monotone_step,
    )

    fit = fit_monotone_polynomial(
        observed_steps,
        observed_values,
        t0=t0,
        num_steps=num_steps,
        order=order,
        basis_scale=basis_scale,
        first_monotone_step=first_monotone_step,
    )
    message = fit.message
    fit_success = bool(fit.success)
    if not fit_success:
        fallback_order = 1
        fallback = fit_monotone_polynomial(
            observed_steps,
            observed_values,
            t0=t0,
            num_steps=num_steps,
            order=fallback_order,
            basis_scale=basis_scale,
            first_monotone_step=first_monotone_step,
        )
        fit = fallback
        order = fallback_order
        fit_success = bool(fallback.success)
        message = f"fallback_order_1_after: {message}; fallback: {fallback.message}"

    log_path = predict_log_path(fit, num_steps=num_steps, t0=t0, first_step=first_monotone_step)
    residual_path_without_step0 = np.maximum(np.exp(log_path) - float(eps), 0.0)
    residual_path = np.zeros(num_steps, dtype=np.float64)
    residual_path[first_monotone_step:] = residual_path_without_step0

    tail_after = np.zeros(num_steps, dtype=np.float64)
    running = 0.0
    for step in range(num_steps - 1, -1, -1):
        tail_after[step] = running
        running += residual_path[step]

    candidates = np.arange(min_step, num_steps, dtype=np.int32)
    hits = candidates[tail_after[candidates] <= float(c_value)]
    horizontal_idx = int(hits[0]) if hits.size > 0 else num_steps - 1

    return HorizontalFitResult(
        selected_order=int(order),
        cv_loss=float(cv_loss),
        fit=fit,
        log_fitted_path=log_path,
        residual_fitted_path=residual_path,
        horizontal_idx=horizontal_idx,
        fit_success=fit_success,
        message=message,
    )


def fit_horizontal_predictions(
    one_step_residual_matrix: np.ndarray,
    *,
    c_value: float,
    t0: int,
    num_steps_total: int | None = None,
    stop_min_step: int | None = None,
    qmax: int = 5,
    num_folds: int = 5,
    eps: float = 1e-8,
    first_monotone_step: int = 1,
) -> HorizontalPredictionResult:
    residual_matrix = np.asarray(one_step_residual_matrix, dtype=np.float64)
    if residual_matrix.ndim != 2:
        raise ValueError(f"one_step_residual_matrix must be 2D, got shape {residual_matrix.shape}.")
    num_images, observed_num_steps = residual_matrix.shape
    num_steps = observed_num_steps if num_steps_total is None else _validate_num_steps(num_steps_total)
    if num_steps < observed_num_steps:
        raise ValueError(
            f"num_steps_total must be at least the residual prefix length, got {num_steps} and {observed_num_steps}."
        )
    t0 = _validate_t0(t0, num_steps)
    if observed_num_steps <= t0:
        raise ValueError(
            f"one_step_residual_matrix must include steps 0..t0; got width {observed_num_steps} for t0={t0}."
        )
    min_step = t0 if stop_min_step is None else int(stop_min_step)
    if min_step < 0 or min_step >= num_steps:
        raise ValueError(f"stop_min_step must lie in [0, {num_steps - 1}], got {min_step}.")
    observed_steps = np.arange(int(first_monotone_step), t0 + 1, dtype=np.int32)
    log_history = np.log(np.maximum(residual_matrix[:, observed_steps], 0.0) + float(eps))

    selected_order = np.zeros(num_images, dtype=np.int32)
    cv_loss = np.full(num_images, np.nan, dtype=np.float64)
    horizontal_idx = np.zeros(num_images, dtype=np.int32)
    fit_success = np.zeros(num_images, dtype=bool)
    fit_messages: list[str] = []
    log_fitted_paths = np.zeros((num_images, num_steps - int(first_monotone_step)), dtype=np.float64)
    residual_fitted_paths = np.zeros((num_images, num_steps), dtype=np.float64)

    for image_idx in range(num_images):
        result = fit_horizontal_for_image(
            residual_matrix[image_idx],
            c_value=c_value,
            t0=t0,
            num_steps_total=num_steps,
            stop_min_step=min_step,
            qmax=qmax,
            num_folds=num_folds,
            eps=eps,
            first_monotone_step=first_monotone_step,
        )
        selected_order[image_idx] = int(result.selected_order)
        cv_loss[image_idx] = float(result.cv_loss)
        horizontal_idx[image_idx] = int(result.horizontal_idx)
        fit_success[image_idx] = bool(result.fit_success)
        fit_messages.append(result.message)
        log_fitted_paths[image_idx] = result.log_fitted_path
        residual_fitted_paths[image_idx] = result.residual_fitted_path

    return HorizontalPredictionResult(
        observed_steps=observed_steps,
        log_history=log_history,
        selected_order=selected_order,
        cv_loss=cv_loss,
        horizontal_idx=horizontal_idx,
        fit_success=fit_success,
        fit_messages=fit_messages,
        log_fitted_paths=log_fitted_paths,
        residual_fitted_paths=residual_fitted_paths,
    )


def standardize_vertical_history(
    history_matrix: np.ndarray,
    *,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    histories = np.asarray(history_matrix, dtype=np.float64)
    if histories.ndim == 1:
        histories = histories[None, :]
    if histories.ndim != 2:
        raise ValueError(f"history_matrix must be 2D, got shape {histories.shape}.")
    if not np.all(np.isfinite(histories)):
        raise ValueError("history_matrix must contain finite values.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    if mean is None and std is None:
        resolved_mean = np.mean(histories, axis=0)
        resolved_std = np.std(histories, axis=0)
    elif mean is None or std is None:
        raise ValueError("mean and std must either both be provided or both be omitted.")
    else:
        resolved_mean = np.asarray(mean, dtype=np.float64)
        resolved_std = np.asarray(std, dtype=np.float64)

    expected_shape = (histories.shape[1],)
    if resolved_mean.shape != expected_shape or resolved_std.shape != expected_shape:
        raise ValueError(
            f"mean and std must have shape {expected_shape}, got {resolved_mean.shape} and {resolved_std.shape}."
        )
    safe_std = resolved_std.copy()
    safe_std[safe_std < float(eps)] = 1.0
    standardized = (histories - resolved_mean[None, :]) / safe_std[None, :]
    return standardized, resolved_mean.astype(np.float64), safe_std.astype(np.float64)


def median_nearest_neighbor_history_distance(history_matrix: np.ndarray, eps: float = 1e-12) -> float:
    histories = np.asarray(history_matrix, dtype=np.float64)
    if histories.ndim != 2:
        raise ValueError(f"history_matrix must be 2D, got shape {histories.shape}.")
    if histories.shape[0] < 2:
        raise ValueError("At least two histories are required to compute nearest-neighbor distance.")

    diffs = histories[:, None, :] - histories[None, :, :]
    distances = np.sqrt(np.sum(np.square(diffs), axis=2))
    np.fill_diagonal(distances, np.inf)
    nearest = np.min(distances, axis=1)
    finite_nearest = nearest[np.isfinite(nearest) & (nearest > float(eps))]
    if finite_nearest.size > 0:
        return float(np.median(finite_nearest))
    finite_pairwise = distances[np.isfinite(distances) & (distances > float(eps))]
    if finite_pairwise.size > 0:
        return float(np.median(finite_pairwise))
    return 1.0


def build_recency_coordinate_bandwidth(
    num_coordinates: int,
    *,
    a: float,
    lambda_value: float,
) -> np.ndarray:
    num_coordinates = int(num_coordinates)
    if num_coordinates < 1:
        raise ValueError(f"num_coordinates must be positive, got {num_coordinates}.")
    if a <= 0.0:
        raise ValueError(f"a must be positive, got {a}.")
    if lambda_value < 0.0:
        raise ValueError(f"lambda_value must be nonnegative, got {lambda_value}.")
    offsets = np.arange(num_coordinates, dtype=np.float64)
    return float(a) * np.exp(-float(lambda_value) * offsets)


def coordinate_temperature_from_bandwidth(
    bandwidth_vector: np.ndarray,
    *,
    coordinate_scale: np.ndarray | None = None,
) -> np.ndarray:
    bandwidth = np.asarray(bandwidth_vector, dtype=np.float64)
    if bandwidth.ndim != 1 or bandwidth.size == 0:
        raise ValueError(f"bandwidth_vector must be a non-empty 1D array, got shape {bandwidth.shape}.")
    if np.any(bandwidth <= 0.0):
        raise ValueError("All bandwidth coordinates must be positive.")

    if coordinate_scale is None:
        scale = np.ones_like(bandwidth)
    else:
        scale = np.asarray(coordinate_scale, dtype=np.float64)
        if scale.shape != bandwidth.shape:
            raise ValueError(f"coordinate_scale must have shape {bandwidth.shape}, got {scale.shape}.")
        if np.any(scale <= 0.0):
            raise ValueError("All coordinate scales must be positive.")
    return 2.0 * np.square(scale * bandwidth)


def _leave_one_out_higher_quantile(values: np.ndarray, quantile: float) -> np.ndarray:
    observed = np.asarray(values, dtype=np.float64)
    if observed.ndim != 1 or observed.size < 3:
        raise ValueError("Leave-one-out quantiles require a 1D array with at least three values.")
    if not (0.0 < float(quantile) < 1.0):
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}.")

    order = np.argsort(observed, kind="stable")
    ranks = np.empty(observed.size, dtype=np.int32)
    ranks[order] = np.arange(observed.size, dtype=np.int32)
    sorted_values = observed[order]
    reduced_size = observed.size - 1
    quantile_rank = int(np.ceil(float(quantile) * float(reduced_size - 1)))
    selected = np.full(observed.size, sorted_values[quantile_rank], dtype=np.float64)
    removed_at_or_before = ranks <= quantile_rank
    selected[removed_at_or_before] = sorted_values[quantile_rank + 1]
    return selected


def _upper_pinball_loss(predicted_upper: np.ndarray, targets: np.ndarray, alpha: float) -> np.ndarray:
    predicted = np.asarray(predicted_upper, dtype=np.float64)
    observed = np.asarray(targets, dtype=np.float64)
    if predicted.shape != observed.shape:
        raise ValueError(f"predicted_upper and targets must share shape, got {predicted.shape} and {observed.shape}.")
    residual = observed - predicted
    return residual * ((1.0 - float(alpha)) - (residual < 0.0).astype(np.float64))


def _loo_gaussian_weight_matrix(
    standardized_history: np.ndarray,
    bandwidth_vector: np.ndarray,
) -> np.ndarray:
    histories = np.asarray(standardized_history, dtype=np.float64)
    bandwidth = np.asarray(bandwidth_vector, dtype=np.float64)
    if histories.ndim != 2:
        raise ValueError(f"standardized_history must be 2D, got shape {histories.shape}.")
    if bandwidth.shape != (histories.shape[1],):
        raise ValueError(f"bandwidth_vector must have shape {(histories.shape[1],)}, got {bandwidth.shape}.")
    if np.any(bandwidth <= 0.0):
        raise ValueError("All bandwidth coordinates must be positive.")

    scaled = histories / bandwidth[None, :]
    squared_norm = np.sum(np.square(scaled), axis=1)
    squared_distance = squared_norm[:, None] + squared_norm[None, :] - 2.0 * (scaled @ scaled.T)
    np.maximum(squared_distance, 0.0, out=squared_distance)
    log_weights = -0.5 * squared_distance
    np.fill_diagonal(log_weights, -np.inf)
    row_max = np.max(log_weights, axis=1, keepdims=True)
    if not np.all(np.isfinite(row_max)):
        raise ValueError("LOO coordinate weights became degenerate after removing self weights.")
    weights = np.exp(log_weights - row_max)
    row_sums = np.sum(weights, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("LOO coordinate weights have nonpositive or nonfinite row sums.")
    return weights / row_sums


def select_softmax_temperature_candidates_by_loo_mse(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    target_floor: int,
    candidate_temperature_vectors: np.ndarray,
    candidate_metadata: list[dict[str, Any]] | None = None,
    candidate_priorities: list[tuple[Any, ...]] | None = None,
    row_batch_size: int = 256,
) -> VerticalTemperatureTuningResult:
    """Score arbitrary softmax temperature vectors by one shared calibration LOO-MSE rule."""
    histories = np.asarray(calibration_history, dtype=np.float64)
    targets = np.asarray(calibration_targets, dtype=np.int32)
    horizontal = np.asarray(calibration_horizontal_idx, dtype=np.float64)
    temperatures = np.asarray(candidate_temperature_vectors, dtype=np.float64)
    target_floor = int(target_floor)
    if histories.ndim != 2 or histories.shape[0] < 2:
        raise ValueError(
            f"calibration_history must be 2D with at least two rows, got shape {histories.shape}."
        )
    if not np.all(np.isfinite(histories)):
        raise ValueError("calibration_history must contain finite values.")
    if targets.shape != (histories.shape[0],):
        raise ValueError(f"calibration_targets must have shape {(histories.shape[0],)}, got {targets.shape}.")
    if horizontal.shape != targets.shape or not np.all(np.isfinite(horizontal)):
        raise ValueError(
            f"calibration_horizontal_idx must be finite with shape {targets.shape}, got {horizontal.shape}."
        )
    if temperatures.ndim != 2 or temperatures.shape[1] != histories.shape[1] or temperatures.shape[0] < 1:
        raise ValueError(
            "candidate_temperature_vectors must have shape "
            f"(num_candidates, {histories.shape[1]}), got {temperatures.shape}."
        )
    if not np.all(np.isfinite(temperatures)) or np.any(temperatures <= 0.0):
        raise ValueError("All candidate temperature coordinates must be positive and finite.")
    if target_floor < 0:
        raise ValueError(f"target_floor must be nonnegative, got {target_floor}.")
    if row_batch_size <= 0:
        raise ValueError(f"row_batch_size must be positive, got {row_batch_size}.")
    metadata = candidate_metadata or [{} for _ in range(temperatures.shape[0])]
    priorities = candidate_priorities or [tuple() for _ in range(temperatures.shape[0])]
    if len(metadata) != temperatures.shape[0] or len(priorities) != temperatures.shape[0]:
        raise ValueError("candidate metadata/priorities must match the number of temperature vectors.")

    floored_targets = np.maximum(targets, target_floor).astype(np.float64)
    horizontal_residual = floored_targets - horizontal
    horizontal_mse = float(np.mean(np.square(horizontal_residual)))
    payloads: list[dict[str, Any]] = []
    for candidate_index, temperature_vector in enumerate(temperatures):
        scaled = histories / np.sqrt(temperature_vector)[None, :]
        squared_norm = np.sum(np.square(scaled), axis=1)
        loo_prediction = np.empty(histories.shape[0], dtype=np.float64)
        ess = np.empty(histories.shape[0], dtype=np.float64)
        max_weight = np.empty(histories.shape[0], dtype=np.float64)
        self_weight_max = 0.0
        for start in range(0, histories.shape[0], int(row_batch_size)):
            stop = min(start + int(row_batch_size), histories.shape[0])
            squared_distance = (
                squared_norm[start:stop, None]
                + squared_norm[None, :]
                - 2.0 * (scaled[start:stop] @ scaled.T)
            )
            np.maximum(squared_distance, 0.0, out=squared_distance)
            log_weights = -squared_distance
            local_rows = np.arange(stop - start)
            global_rows = np.arange(start, stop)
            log_weights[local_rows, global_rows] = -np.inf
            row_max = np.max(log_weights, axis=1, keepdims=True)
            if not np.all(np.isfinite(row_max)):
                raise ValueError("LOO softmax weights became degenerate after removing self weights.")
            weights = np.exp(log_weights - row_max)
            row_sums = np.sum(weights, axis=1, keepdims=True)
            if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
                raise ValueError("LOO softmax weights have nonpositive or nonfinite row sums.")
            weights /= row_sums
            self_weight_max = max(self_weight_max, float(np.max(weights[local_rows, global_rows])))
            loo_prediction[start:stop] = horizontal[start:stop] + weights @ horizontal_residual
            ess[start:stop] = 1.0 / np.sum(np.square(weights), axis=1)
            max_weight[start:stop] = np.max(weights, axis=1)

        mse = float(np.mean(np.square(floored_targets - loo_prediction)))
        row = {
            **metadata[candidate_index],
            "candidate_index": int(candidate_index),
            "calibration_loo_prediction_mse": mse,
            "horizontal_prediction_mse": horizontal_mse,
            "mse_change_vs_horizontal": mse - horizontal_mse,
            "mse_relative_change_vs_horizontal": (
                mse / horizontal_mse - 1.0 if horizontal_mse > 0.0 else float("nan")
            ),
            "median_ess": float(np.median(ess)),
            "min_ess": float(np.min(ess)),
            "median_max_weight": float(np.median(max_weight)),
            "max_max_weight": float(np.max(max_weight)),
            "max_self_weight": float(self_weight_max),
            "selection_objective": "calibration_loo_stopping_index_prediction_mse",
            "kernel": "exp(-sum_r(squared_coordinate_difference/tau_r))",
        }
        payloads.append(
            {
                "row": row,
                "temperature_vector": temperature_vector,
                "loo_prediction": loo_prediction,
                "priority": tuple(priorities[candidate_index]),
            }
        )

    ranked = sorted(
        payloads,
        key=lambda payload: (
            float(payload["row"]["calibration_loo_prediction_mse"]),
            *payload["priority"],
            int(payload["row"]["candidate_index"]),
        ),
    )
    selected = ranked[0]
    for rank, payload in enumerate(ranked, start=1):
        payload["row"]["rank_by_calibration_loo_prediction_mse"] = int(rank)
        payload["row"]["is_selected"] = int(payload is selected)
    return VerticalTemperatureTuningResult(
        temperature_vector=np.asarray(selected["temperature_vector"], dtype=np.float64),
        mean_squared_error=float(selected["row"]["calibration_loo_prediction_mse"]),
        horizontal_mean_squared_error=horizontal_mse,
        median_ess=float(selected["row"]["median_ess"]),
        min_ess=float(selected["row"]["min_ess"]),
        median_max_weight=float(selected["row"]["median_max_weight"]),
        max_max_weight=float(selected["row"]["max_max_weight"]),
        loo_hv_prediction=np.asarray(selected["loo_prediction"], dtype=np.float64),
        candidate_temperature_vectors=temperatures,
        candidate_mean_squared_errors=np.asarray(
            [payload["row"]["calibration_loo_prediction_mse"] for payload in payloads],
            dtype=np.float64,
        ),
        candidate_rows=[payload["row"] for payload in payloads],
    )


def select_scalar_softmax_temperature_by_loo_mse(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    target_floor: int,
    tau_ref: float = 0.2,
    exponent_min: int = -6,
    exponent_max: int = 6,
    row_batch_size: int = 256,
    max_grid_expansions: int = 60,
    boundary_improvement_rtol: float = 1e-12,
) -> ScalarTemperatureTuningResult:
    """Build the scalar grid, then delegate all candidate scoring to the shared LOO-MSE selector."""
    histories = np.asarray(calibration_history, dtype=np.float64)
    tau_ref = float(tau_ref)
    exponent_min = int(exponent_min)
    exponent_max = int(exponent_max)
    if histories.ndim != 2 or histories.shape[1] < 1:
        raise ValueError(f"calibration_history must be a non-empty 2D matrix, got {histories.shape}.")
    if not np.isfinite(tau_ref) or tau_ref <= 0.0:
        raise ValueError(f"tau_ref must be positive and finite, got {tau_ref}.")
    if exponent_min > exponent_max:
        raise ValueError("exponent_min must not exceed exponent_max.")
    if max_grid_expansions < 0 or boundary_improvement_rtol < 0.0:
        raise ValueError("max_grid_expansions and boundary_improvement_rtol must be nonnegative.")

    exponents = set(range(exponent_min, exponent_max + 1))
    stop_reason = "selected_interior"
    tuning: VerticalTemperatureTuningResult | None = None
    for _ in range(int(max_grid_expansions) + 1):
        ordered_exponents = sorted(exponents)
        taus = np.asarray([tau_ref * (2.0 ** exponent) for exponent in ordered_exponents], dtype=np.float64)
        if not np.all(np.isfinite(taus)) or np.any(taus <= np.finfo(np.float64).tiny):
            stop_reason = "numerical_temperature_limit"
            break
        priority_order = {
            exponent: rank
            for rank, exponent in enumerate(sorted(ordered_exponents, key=lambda value: (abs(value), value)))
        }
        tuning = select_softmax_temperature_candidates_by_loo_mse(
            calibration_history=histories,
            calibration_targets=calibration_targets,
            calibration_horizontal_idx=calibration_horizontal_idx,
            target_floor=target_floor,
            candidate_temperature_vectors=np.repeat(taus[:, None], histories.shape[1], axis=1),
            candidate_metadata=[
                {
                    "exponent": int(exponent),
                    "tau": float(tau),
                    "grid_stage": (
                        "initial" if exponent_min <= exponent <= exponent_max else "expanded"
                    ),
                }
                for exponent, tau in zip(ordered_exponents, taus, strict=True)
            ],
            candidate_priorities=[(priority_order[exponent],) for exponent in ordered_exponents],
            row_batch_size=row_batch_size,
        )
        selected_row = next(row for row in tuning.candidate_rows if int(row["is_selected"]) == 1)
        selected_exponent = int(selected_row["exponent"])
        if selected_exponent not in {ordered_exponents[0], ordered_exponents[-1]}:
            break
        if len(ordered_exponents) == 1:
            remaining = int(max_grid_expansions) - (len(exponents) - (exponent_max - exponent_min + 1))
            if remaining <= 0:
                stop_reason = "maximum_grid_expansions_reached"
                break
            exponents.add(selected_exponent - 1)
            if remaining > 1:
                exponents.add(selected_exponent + 1)
            continue
        direction = -1 if selected_exponent == ordered_exponents[0] else 1
        neighbor_exponent = selected_exponent - direction
        neighbor_row = next(row for row in tuning.candidate_rows if int(row["exponent"]) == neighbor_exponent)
        improvement = (
            float(neighbor_row["calibration_loo_prediction_mse"])
            - float(selected_row["calibration_loo_prediction_mse"])
        )
        scale = max(1.0, abs(float(selected_row["calibration_loo_prediction_mse"])))
        if improvement <= float(boundary_improvement_rtol) * scale:
            stop_reason = "boundary_improvement_below_tolerance"
            break
        if len(exponents) >= (exponent_max - exponent_min + 1 + int(max_grid_expansions)):
            stop_reason = "maximum_grid_expansions_reached"
            break
        exponents.add(selected_exponent + direction)
    if tuning is None:
        raise RuntimeError("Scalar temperature grid contains no numerically usable candidates.")

    candidate_rows = sorted(tuning.candidate_rows, key=lambda row: int(row["exponent"]))
    selected_row = next(row for row in candidate_rows if int(row["is_selected"]) == 1)
    return ScalarTemperatureTuningResult(
        temperature=float(selected_row["tau"]),
        mean_squared_error=tuning.mean_squared_error,
        horizontal_mean_squared_error=tuning.horizontal_mean_squared_error,
        median_ess=tuning.median_ess,
        min_ess=tuning.min_ess,
        median_max_weight=tuning.median_max_weight,
        max_max_weight=tuning.max_max_weight,
        loo_hv_prediction=tuning.loo_hv_prediction,
        candidate_temperatures=np.asarray([row["tau"] for row in candidate_rows], dtype=np.float64),
        candidate_mean_squared_errors=np.asarray(
            [row["calibration_loo_prediction_mse"] for row in candidate_rows], dtype=np.float64
        ),
        candidate_rows=candidate_rows,
        grid_stop_reason=stop_reason,
    )


def select_block_softmax_temperature_by_loo_mse(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    target_floor: int,
    residual_history_dimension: int,
    tau_ref: float = 0.2,
    history_temperature_exponents: tuple[int, ...] = tuple(range(-4, 5)),
    feature_temperature_exponents: tuple[int, ...] = tuple(range(-4, 5)),
    row_batch_size: int = 256,
    primary_block_name: str = "H",
    primary_block_scaling: str = "raw",
    appended_feature_name: str = "feature",
    appended_feature_scaling: str = "calibration_standardized",
) -> VerticalTemperatureTuningResult:
    """Select one shared temperature for a primary block and another for one appended feature."""
    histories = np.asarray(calibration_history, dtype=np.float64)
    residual_dimension = int(residual_history_dimension)
    if histories.ndim != 2 or residual_dimension < 1:
        raise ValueError("Block bandwidth selection requires a non-empty 2D feature matrix and primary block.")
    if histories.shape[1] != residual_dimension + 1:
        raise ValueError("Block bandwidth selection expects a primary block followed by one appended feature.")
    tau_ref = float(tau_ref)
    if not np.isfinite(tau_ref) or tau_ref <= 0.0:
        raise ValueError(f"tau_ref must be positive and finite, got {tau_ref}.")
    history_exponents = tuple(int(value) for value in history_temperature_exponents)
    feature_exponents = tuple(int(value) for value in feature_temperature_exponents)
    if not history_exponents or not feature_exponents:
        raise ValueError("History and feature exponent grids must both be non-empty.")

    temperature_vectors: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    priorities: list[tuple[Any, ...]] = []
    for history_exponent, feature_exponent in product(history_exponents, feature_exponents):
        history_tau = tau_ref * (2.0 ** history_exponent)
        feature_tau = tau_ref * (2.0 ** feature_exponent)
        temperature_vectors.append(
            np.concatenate(
                [
                    np.full(residual_dimension, history_tau, dtype=np.float64),
                    np.asarray([feature_tau], dtype=np.float64),
                ]
            )
        )
        metadata.append(
            {
                "candidate_family": "shared_primary_block_plus_separate_feature",
                "primary_block_name": str(primary_block_name),
                "primary_block_scaling": str(primary_block_scaling),
                "appended_feature_name": str(appended_feature_name),
                "appended_feature_scaling": str(appended_feature_scaling),
                "residual_history_dimension": residual_dimension,
                "history_exponent": history_exponent,
                "history_tau": float(history_tau),
                "feature_exponent": feature_exponent,
                "feature_tau": float(feature_tau),
            }
        )
        priorities.append(
            (
                abs(history_exponent) + abs(feature_exponent),
                abs(history_exponent),
                abs(feature_exponent),
                history_exponent,
                feature_exponent,
            )
        )

    return select_softmax_temperature_candidates_by_loo_mse(
        calibration_history=histories,
        calibration_targets=calibration_targets,
        calibration_horizontal_idx=calibration_horizontal_idx,
        target_floor=target_floor,
        candidate_temperature_vectors=np.asarray(temperature_vectors, dtype=np.float64),
        candidate_metadata=metadata,
        candidate_priorities=priorities,
        row_batch_size=row_batch_size,
    )


def select_coordinate_softmax_temperature_by_loo_mse(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    target_floor: int,
    residual_history_dimension: int,
    tau_ref: float = 0.2,
    feature_temperature_exponents: tuple[int, ...] = (-1, 0, 1),
    a0: float | None = None,
    m_grid_radius: int = 5,
    lambda_grid_size: int = 5,
    lambda_max: float | None = None,
    exclude_zero_lambda: bool = False,
    row_batch_size: int = 256,
) -> VerticalTemperatureTuningResult:
    """Build recency-history plus independent feature candidates for the shared LOO-MSE selector."""
    histories = np.asarray(calibration_history, dtype=np.float64)
    residual_dimension = int(residual_history_dimension)
    if histories.ndim != 2 or histories.shape[1] < 1:
        raise ValueError(f"calibration_history must be a non-empty 2D matrix, got {histories.shape}.")
    if residual_dimension < 0 or residual_dimension > histories.shape[1]:
        raise ValueError(
            f"residual_history_dimension must lie in [0, {histories.shape[1]}], got {residual_dimension}."
        )
    tau_ref = float(tau_ref)
    if not np.isfinite(tau_ref) or tau_ref <= 0.0:
        raise ValueError(f"tau_ref must be positive and finite, got {tau_ref}.")
    feature_exponents = tuple(int(value) for value in feature_temperature_exponents)
    if not feature_exponents:
        raise ValueError("feature_temperature_exponents must contain at least one value.")
    if m_grid_radius < 0 or lambda_grid_size < 0:
        raise ValueError("m_grid_radius and lambda_grid_size must be nonnegative.")

    if residual_dimension > 0:
        resolved_a0 = (
            median_nearest_neighbor_history_distance(histories[:, :residual_dimension])
            if a0 is None
            else float(a0)
        )
        resolved_lambda_max = (
            float(np.log(4.0) / float(residual_dimension - 1))
            if lambda_max is None and residual_dimension > 1
            else (0.0 if lambda_max is None else float(lambda_max))
        )
        lambda_values = (
            [0.0]
            if lambda_grid_size == 0 or resolved_lambda_max == 0.0
            else np.linspace(0.0, resolved_lambda_max, num=lambda_grid_size + 1).tolist()
        )
        if exclude_zero_lambda:
            lambda_values = [value for value in lambda_values if value > 0.0]
            if not lambda_values:
                raise ValueError("exclude_zero_lambda=True leaves no recency candidates.")
        residual_candidates = []
        for m in range(-int(m_grid_radius), int(m_grid_radius) + 1):
            a = resolved_a0 * (2.0 ** int(m))
            for lambda_index, lambda_value in enumerate(lambda_values):
                bandwidth = build_recency_coordinate_bandwidth(
                    residual_dimension,
                    a=float(a),
                    lambda_value=float(lambda_value),
                )
                residual_candidates.append(
                    {
                        "temperature": coordinate_temperature_from_bandwidth(bandwidth),
                        "a0": float(resolved_a0),
                        "m": int(m),
                        "a": float(a),
                        "lambda_grid_index": int(lambda_index),
                        "lambda": float(lambda_value),
                        "lambda_max": float(resolved_lambda_max),
                        "bandwidth": bandwidth,
                    }
                )
    else:
        residual_candidates = [
            {
                "temperature": np.empty(0, dtype=np.float64),
                "a0": float("nan"),
                "m": 0,
                "a": float("nan"),
                "lambda_grid_index": 0,
                "lambda": 0.0,
                "lambda_max": 0.0,
                "bandwidth": np.empty(0, dtype=np.float64),
            }
        ]

    added_feature_count = histories.shape[1] - residual_dimension
    feature_combinations = list(product(feature_exponents, repeat=added_feature_count))
    temperature_vectors: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    priorities: list[tuple[Any, ...]] = []
    for residual_candidate in residual_candidates:
        for feature_combination in feature_combinations:
            feature_temperature = np.asarray(
                [tau_ref * (2.0 ** exponent) for exponent in feature_combination],
                dtype=np.float64,
            )
            temperature = np.concatenate([residual_candidate["temperature"], feature_temperature])
            row: dict[str, Any] = {
                "candidate_family": "recency_history_plus_independent_features",
                "history_scaling": "raw_H_plus_calibration_standardized_scalar_features",
                "residual_history_dimension": int(residual_dimension),
                "added_feature_count": int(added_feature_count),
                "a0": residual_candidate["a0"],
                "m": residual_candidate["m"],
                "a": residual_candidate["a"],
                "lambda_grid_index": residual_candidate["lambda_grid_index"],
                "lambda": residual_candidate["lambda"],
                "lambda_max": residual_candidate["lambda_max"],
            }
            for coordinate_index, value in enumerate(residual_candidate["bandwidth"], start=1):
                row[f"h{coordinate_index}"] = float(value)
            for feature_index, (exponent, value) in enumerate(
                zip(feature_combination, feature_temperature, strict=True),
                start=1,
            ):
                row[f"feature{feature_index}_exponent"] = int(exponent)
                row[f"feature{feature_index}_tau"] = float(value)
            for coordinate_index, value in enumerate(temperature, start=1):
                row[f"tau{coordinate_index}"] = float(value)
            temperature_vectors.append(temperature)
            metadata.append(row)
            priorities.append(
                (
                    abs(int(residual_candidate["m"])) + sum(abs(value) for value in feature_combination),
                    float(residual_candidate["lambda"]),
                    int(residual_candidate["m"]),
                    *feature_combination,
                )
            )

    return select_softmax_temperature_candidates_by_loo_mse(
        calibration_history=histories,
        calibration_targets=calibration_targets,
        calibration_horizontal_idx=calibration_horizontal_idx,
        target_floor=target_floor,
        candidate_temperature_vectors=np.asarray(temperature_vectors, dtype=np.float64),
        candidate_metadata=metadata,
        candidate_priorities=priorities,
        row_batch_size=row_batch_size,
    )


def select_coordinate_softmax_temperature(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    alpha: float,
    num_steps: int,
    support_min_step: int,
    target_floor: int,
    a0: float | None = None,
    m_grid_radius: int = 5,
    lambda_grid_size: int = 5,
    lambda_max: float | None = None,
    exclude_zero_lambda: bool = False,
    history_scaling: str = "raw",
    selection_mode: str = "pinball",
    ess_min_threshold: float = 100.0,
) -> CoordinateTemperatureTuningResult:
    histories = np.asarray(calibration_history, dtype=np.float64)
    targets = np.asarray(calibration_targets, dtype=np.int32)
    horizontal = np.asarray(calibration_horizontal_idx, dtype=np.float64)
    num_steps = _validate_num_steps(num_steps)
    support_min_step = int(support_min_step)
    target_floor = int(target_floor)
    if histories.ndim != 2:
        raise ValueError(f"calibration_history must be 2D, got shape {histories.shape}.")
    if histories.shape[0] < 3:
        raise ValueError("Coordinate-temperature selection requires at least three calibration histories.")
    if targets.shape != (histories.shape[0],):
        raise ValueError(f"calibration_targets must have shape {(histories.shape[0],)}, got {targets.shape}.")
    if horizontal.shape != targets.shape:
        raise ValueError(f"calibration_horizontal_idx must have shape {targets.shape}, got {horizontal.shape}.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if support_min_step < 0 or support_min_step >= num_steps:
        raise ValueError(f"support_min_step must lie in [0, {num_steps - 1}], got {support_min_step}.")
    if target_floor < 0 or target_floor >= num_steps:
        raise ValueError(f"target_floor must lie in [0, {num_steps - 1}], got {target_floor}.")
    if m_grid_radius < 0 or lambda_grid_size < 0:
        raise ValueError("m_grid_radius and lambda_grid_size must be nonnegative.")
    resolved_selection_mode = str(selection_mode).lower()
    if resolved_selection_mode not in {"pinball", "ess_min", "ess_median"}:
        raise ValueError(
            f"selection_mode must be 'pinball', 'ess_min', or 'ess_median', got {selection_mode!r}."
        )
    if ess_min_threshold <= 0.0:
        raise ValueError(f"ess_min_threshold must be positive, got {ess_min_threshold}.")

    scaling_mode = str(history_scaling).lower()
    if scaling_mode == "standardize":
        selection_history, history_mean, history_std = standardize_vertical_history(histories)
    elif scaling_mode == "raw":
        selection_history = histories
        history_mean = np.zeros(histories.shape[1], dtype=np.float64)
        history_std = np.ones(histories.shape[1], dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown history_scaling={history_scaling!r}; expected 'standardize' or 'raw'."
        )
    resolved_a0 = (
        median_nearest_neighbor_history_distance(selection_history) if a0 is None else float(a0)
    )
    if resolved_a0 <= 0.0:
        raise ValueError(f"a0 must be positive, got {resolved_a0}.")

    num_coordinates = histories.shape[1]
    if lambda_max is None:
        resolved_lambda_max = (
            float(np.log(4.0) / float(num_coordinates - 1)) if num_coordinates > 1 else 0.0
        )
    else:
        resolved_lambda_max = float(lambda_max)
    if resolved_lambda_max < 0.0:
        raise ValueError(f"lambda_max must be nonnegative, got {resolved_lambda_max}.")

    lambda_values = (
        [0.0]
        if lambda_grid_size == 0 or resolved_lambda_max == 0.0
        else np.linspace(0.0, resolved_lambda_max, num=lambda_grid_size + 1).tolist()
    )
    if exclude_zero_lambda:
        lambda_values = [value for value in lambda_values if value > 0.0]
        if not lambda_values:
            raise ValueError("exclude_zero_lambda=True leaves no coordinate-temperature candidates.")

    floored_targets = np.maximum(targets, target_floor).astype(np.float64)
    horizontal_residual = floored_targets - horizontal
    candidate_rows: list[dict[str, Any]] = []
    best_key: tuple[float, float, float, int, int] | None = None
    best_payload: dict[str, Any] | None = None
    candidate_payloads: list[dict[str, Any]] = []

    for m in range(-int(m_grid_radius), int(m_grid_radius) + 1):
        a = resolved_a0 * (2.0 ** int(m))
        for lambda_index, lambda_value in enumerate(lambda_values):
            bandwidth = build_recency_coordinate_bandwidth(
                num_coordinates,
                a=float(a),
                lambda_value=float(lambda_value),
            )
            standardized_temperature = coordinate_temperature_from_bandwidth(bandwidth)
            raw_temperature = coordinate_temperature_from_bandwidth(
                bandwidth,
                coordinate_scale=history_std,
            )
            weights = _loo_gaussian_weight_matrix(selection_history, bandwidth)
            loo_hv_prediction = horizontal + weights @ horizontal_residual
            hv_residual = floored_targets - loo_hv_prediction
            residual_quantile = _leave_one_out_higher_quantile(hv_residual, 1.0 - float(alpha))
            loo_upper = np.clip(
                loo_hv_prediction + residual_quantile,
                float(support_min_step),
                float(num_steps - 1),
            )
            losses = _upper_pinball_loss(loo_upper, floored_targets, alpha=float(alpha))
            ess = 1.0 / np.sum(np.square(weights), axis=1)
            max_weight = np.max(weights, axis=1)
            coverage = float(np.mean(floored_targets <= loo_upper))
            understop_rate = float(np.mean(loo_upper < floored_targets))
            avg_upper = float(np.mean(loo_upper))
            mean_loss = float(np.mean(losses))
            row: dict[str, Any] = {
                "history_scaling": scaling_mode,
                "a0": float(resolved_a0),
                "m": int(m),
                "a": float(a),
                "lambda_grid_index": int(lambda_index),
                "lambda": float(lambda_value),
                "lambda_max": float(resolved_lambda_max),
                "mean_pinball_loss": mean_loss,
                "empirical_coverage": coverage,
                "understop_rate": understop_rate,
                "avg_upper_prediction": avg_upper,
                "median_ess": float(np.median(ess)),
                "min_ess": float(np.min(ess)),
                "median_max_weight": float(np.median(max_weight)),
                "max_max_weight": float(np.max(max_weight)),
            }
            for coordinate_idx, value in enumerate(bandwidth.tolist(), start=1):
                row[f"h{coordinate_idx}"] = float(value)
            for coordinate_idx, value in enumerate(raw_temperature.tolist(), start=1):
                row[f"tau{coordinate_idx}"] = float(value)
            candidate_rows.append(row)

            key = (mean_loss, avg_upper, float(lambda_value), abs(int(m)), int(m))
            if best_key is None or key < best_key:
                best_key = key
                best_payload = {
                    "row": row,
                    "bandwidth": bandwidth,
                    "standardized_temperature": standardized_temperature,
                    "raw_temperature": raw_temperature,
                    "loo_hv_prediction": loo_hv_prediction,
                    "loo_upper": loo_upper,
                }
            candidate_payloads.append(
                {
                    "row": row,
                    "bandwidth": bandwidth,
                    "standardized_temperature": standardized_temperature,
                    "raw_temperature": raw_temperature,
                    "loo_hv_prediction": loo_hv_prediction,
                    "loo_upper": loo_upper,
                }
            )

    if best_payload is None:
        raise RuntimeError("No coordinate-temperature candidate was evaluated.")
    if resolved_selection_mode in {"ess_min", "ess_median"}:
        ess_column = "min_ess" if resolved_selection_mode == "ess_min" else "median_ess"
        eligible_payloads = [
            payload for payload in candidate_payloads
            if float(payload["row"][ess_column]) >= float(ess_min_threshold)
        ]
        if not eligible_payloads:
            raise RuntimeError(
                "No coordinate-temperature candidate satisfies "
                f"{ess_column} >= {float(ess_min_threshold):g}."
            )
        best_payload = min(
            eligible_payloads,
            key=lambda payload: (
                float(np.sum(np.log(payload["bandwidth"]))),
                float(payload["row"]["avg_upper_prediction"]),
                float(payload["row"]["mean_pinball_loss"]),
                float(payload["row"]["lambda"]),
                abs(int(payload["row"]["m"])),
                int(payload["row"]["m"]),
            ),
        )

    selected_row = best_payload["row"]
    ranked_rows = sorted(
        candidate_rows,
        key=lambda row: (
            float(row["mean_pinball_loss"]),
            float(row["avg_upper_prediction"]),
            float(row["lambda"]),
            abs(int(row["m"])),
            int(row["m"]),
        ),
    )
    for rank, row in enumerate(ranked_rows, start=1):
        row["rank_by_pinball_loss"] = int(rank)
        row["is_selected"] = int(row is selected_row)
    return CoordinateTemperatureTuningResult(
        history_scaling=scaling_mode,
        temperature_vector=np.asarray(best_payload["raw_temperature"], dtype=np.float64),
        standardized_temperature_vector=np.asarray(
            best_payload["standardized_temperature"],
            dtype=np.float64,
        ),
        bandwidth_vector=np.asarray(best_payload["bandwidth"], dtype=np.float64),
        history_mean=history_mean,
        history_std=history_std,
        a0=float(resolved_a0),
        a=float(selected_row["a"]),
        m=int(selected_row["m"]),
        lambda_value=float(selected_row["lambda"]),
        lambda_max=float(resolved_lambda_max),
        lambda_grid_index=int(selected_row["lambda_grid_index"]),
        mean_pinball_loss=float(selected_row["mean_pinball_loss"]),
        empirical_coverage=float(selected_row["empirical_coverage"]),
        understop_rate=float(selected_row["understop_rate"]),
        avg_upper_prediction=float(selected_row["avg_upper_prediction"]),
        median_ess=float(selected_row["median_ess"]),
        min_ess=float(selected_row["min_ess"]),
        median_max_weight=float(selected_row["median_max_weight"]),
        max_max_weight=float(selected_row["max_max_weight"]),
        loo_hv_prediction=np.asarray(best_payload["loo_hv_prediction"], dtype=np.float64),
        loo_upper_prediction=np.asarray(best_payload["loo_upper"], dtype=np.float64),
        candidate_rows=candidate_rows,
    )


def vertical_log_weight_matrix(
    history_matrix: np.ndarray,
    *,
    config: VerticalWeightConfig | None = None,
) -> np.ndarray:
    histories = np.asarray(history_matrix, dtype=np.float64)
    if histories.ndim != 2:
        raise ValueError(f"history_matrix must be 2D, got shape {histories.shape}.")
    if histories.shape[0] < 2:
        raise ValueError("At least two histories are required for leave-one-out vertical weights.")
    if not np.all(np.isfinite(histories)):
        raise ValueError("history_matrix must contain finite values.")

    config = config or VerticalWeightConfig()
    mode = str(config.mode)
    diffs = histories[:, None, :] - histories[None, :, :]
    if mode == "scalar_softmax":
        temperature = float(config.temperature)
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        log_weights = -np.sum(np.square(diffs), axis=2) / temperature
    elif mode == "coordinate_softmax":
        if config.temperature_vector is None:
            raise ValueError("coordinate_softmax requires temperature_vector.")
        temperature_vector = np.asarray(config.temperature_vector, dtype=np.float64)
        if temperature_vector.shape != (histories.shape[1],):
            raise ValueError(
                f"temperature_vector must have shape {(histories.shape[1],)}, got {temperature_vector.shape}."
            )
        if np.any(temperature_vector <= 0.0):
            raise ValueError("All coordinate temperatures must be positive.")
        log_weights = -np.sum(np.square(diffs) / temperature_vector[None, None, :], axis=2)
    else:
        raise ValueError(f"Unknown vertical weight mode={mode!r}.")

    np.fill_diagonal(log_weights, -np.inf)
    return log_weights


def vertical_weight_matrix(
    history_matrix: np.ndarray,
    *,
    config: VerticalWeightConfig | None = None,
) -> np.ndarray:
    log_weights = vertical_log_weight_matrix(history_matrix, config=config)
    row_max = np.max(log_weights, axis=1, keepdims=True)
    if not np.all(np.isfinite(row_max)):
        raise ValueError("Vertical weights became degenerate after removing self weights.")
    weights = np.exp(log_weights - row_max)
    row_sums = np.sum(weights, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("Vertical weights have nonpositive or nonfinite row sums.")
    return weights / row_sums


def hv_scores_for_candidate(
    *,
    candidate_idx: int,
    calibration_targets: np.ndarray,
    horizontal_idx: np.ndarray,
    weight_matrix: np.ndarray,
    target_floor: int,
    query_atom_mode: str = "candidate",
) -> np.ndarray:
    scores, _ = _hv_scores_and_pilots_for_candidate(
        candidate_idx=candidate_idx,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal_idx,
        weight_matrix=weight_matrix,
        target_floor=target_floor,
        query_atom_mode=query_atom_mode,
    )
    return scores


def _hv_scores_and_pilots_for_candidate(
    *,
    candidate_idx: int,
    calibration_targets: np.ndarray,
    horizontal_idx: np.ndarray,
    weight_matrix: np.ndarray,
    target_floor: int,
    query_atom_mode: str = "candidate",
) -> tuple[np.ndarray, np.ndarray]:
    atom_mode = _validate_query_atom_mode(query_atom_mode)
    targets = np.asarray(calibration_targets, dtype=np.int32)
    horizontal = np.asarray(horizontal_idx, dtype=np.float64)
    weights = np.asarray(weight_matrix, dtype=np.float64)
    if horizontal.shape != (targets.shape[0] + 1,):
        raise ValueError(
            f"horizontal_idx must have length n+1, got {horizontal.shape} for n={targets.shape[0]}."
        )
    if weights.shape != (horizontal.shape[0], horizontal.shape[0]):
        raise ValueError(f"weight_matrix shape {weights.shape} does not match augmented size {horizontal.shape[0]}.")

    score_targets = np.empty(horizontal.shape[0], dtype=np.float64)
    score_targets[:-1] = np.maximum(targets, int(target_floor))
    score_targets[-1] = int(candidate_idx)
    score_residual = score_targets - horizontal
    fit_residual = score_residual.copy()
    if atom_mode == "one":
        fit_residual[-1] = float(target_floor) - horizontal[-1]
    scores = score_residual - weights @ fit_residual
    return scores, score_targets - scores


def hv_p_value_for_candidate(
    *,
    candidate_idx: int,
    calibration_targets: np.ndarray,
    horizontal_idx: np.ndarray,
    weight_matrix: np.ndarray,
    target_floor: int,
    query_atom_mode: str = "candidate",
    p_value_mode: str = "global",
    p_value_rank_values: np.ndarray | None = None,
    target_bin_count: int | None = None,
) -> float:
    resolved_p_value_mode = _validate_p_value_mode(p_value_mode)
    resolved_target_bin_count = _validate_target_bin_count(target_bin_count)
    scores, pilots = _hv_scores_and_pilots_for_candidate(
        candidate_idx=candidate_idx,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal_idx,
        weight_matrix=weight_matrix,
        target_floor=target_floor,
        query_atom_mode=query_atom_mode,
    )
    if resolved_p_value_mode == "target_binwise":
        score_targets = np.empty(scores.shape[0], dtype=np.float64)
        score_targets[:-1] = np.maximum(np.asarray(calibration_targets, dtype=np.int32), int(target_floor))
        score_targets[-1] = max(int(candidate_idx), int(target_floor))
        group = _target_bin_group(
            scores,
            score_targets,
            target_floor=int(target_floor),
            target_bin_count=resolved_target_bin_count,
        )
        return float(np.mean(scores[group] >= scores[-1]))

    rank_values = _validate_optional_rank_values(
        p_value_rank_values,
        expected_shape=scores.shape,
        name="p_value_rank_values",
    )
    if rank_values is not None:
        pilots = rank_values
    return _p_value_from_scores_and_pilots(scores, pilots, p_value_mode=resolved_p_value_mode)


def full_conformal_hv_upper_bound(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    query_history: np.ndarray,
    query_horizontal_idx: int,
    alpha: float,
    num_steps: int,
    support_min_step: int,
    target_floor: int | None = None,
    weight_config: VerticalWeightConfig | None = None,
    candidate_temperature_vectors: np.ndarray | None = None,
    query_atom_mode: str = "candidate",
    p_value_mode: str = "global",
    calibration_p_value_rank: np.ndarray | None = None,
    query_p_value_rank: float | None = None,
    target_bin_count: int | None = None,
) -> HVConformalResult:
    atom_mode = _validate_query_atom_mode(query_atom_mode)
    resolved_p_value_mode = _validate_p_value_mode(p_value_mode)
    resolved_target_bin_count = _validate_target_bin_count(target_bin_count)
    calibration_history = np.asarray(calibration_history, dtype=np.float64)
    query_history = np.asarray(query_history, dtype=np.float64)
    calibration_targets = np.asarray(calibration_targets, dtype=np.int32)
    calibration_horizontal_idx = np.asarray(calibration_horizontal_idx, dtype=np.int32)
    num_steps = _validate_num_steps(num_steps)
    support_min_step = int(support_min_step)
    if support_min_step < 0 or support_min_step >= num_steps:
        raise ValueError(f"support_min_step must lie in [0, {num_steps - 1}], got {support_min_step}.")
    if target_floor is None:
        target_floor = support_min_step
    target_floor = int(target_floor)
    if target_floor < 0 or target_floor >= num_steps:
        raise ValueError(f"target_floor must lie in [0, {num_steps - 1}], got {target_floor}.")
    if candidate_temperature_vectors is not None and support_min_step < target_floor:
        raise ValueError("Exact candidate-specific bandwidth selection requires support_min_step >= target_floor.")
    if candidate_temperature_vectors is not None and weight_config is not None:
        raise ValueError("Provide either candidate_temperature_vectors (B.2) or weight_config (B.3), not both.")
    if candidate_temperature_vectors is not None and atom_mode != "candidate":
        raise ValueError("Exact candidate-specific bandwidth selection requires query_atom_mode='candidate'.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if calibration_history.ndim != 2:
        raise ValueError(f"calibration_history must be 2D, got shape {calibration_history.shape}.")
    if query_history.shape != (calibration_history.shape[1],):
        raise ValueError(
            f"query_history must have shape {(calibration_history.shape[1],)}, got {query_history.shape}."
        )
    if calibration_targets.shape != (calibration_history.shape[0],):
        raise ValueError(
            f"calibration_targets must have shape {(calibration_history.shape[0],)}, got {calibration_targets.shape}."
        )
    if calibration_horizontal_idx.shape != calibration_targets.shape:
        raise ValueError(
            f"calibration_horizontal_idx must have shape {calibration_targets.shape}, got {calibration_horizontal_idx.shape}."
        )
    calibration_rank = _validate_optional_rank_values(
        calibration_p_value_rank,
        expected_shape=calibration_targets.shape,
        name="calibration_p_value_rank",
    )
    augmented_rank = None
    if calibration_rank is not None:
        if query_p_value_rank is None or not np.isfinite(float(query_p_value_rank)):
            raise ValueError("query_p_value_rank must be finite when calibration_p_value_rank is provided.")
        augmented_rank = np.concatenate([calibration_rank, np.asarray([float(query_p_value_rank)], dtype=np.float64)])

    augmented_history = np.vstack([calibration_history, query_history[None, :]])
    augmented_horizontal = np.concatenate(
        [calibration_horizontal_idx.astype(np.int32), np.asarray([int(query_horizontal_idx)], dtype=np.int32)]
    )
    support = np.arange(support_min_step, num_steps, dtype=np.int32)
    p_values = np.zeros(support.shape[0], dtype=np.float64)
    accepted_mask = np.zeros(support.shape[0], dtype=bool)
    selected_bandwidth_idx = None
    selected_temperature_vector = None
    if candidate_temperature_vectors is not None:
        temperatures = _validate_candidate_temperature_vectors(
            candidate_temperature_vectors,
            feature_dimension=calibration_history.shape[1],
        )
        candidate_weights = [
            vertical_weight_matrix(
                augmented_history,
                config=VerticalWeightConfig(
                    mode="coordinate_softmax",
                    temperature_vector=temperature,
                ),
            )
            for temperature in temperatures
        ]
        selected_bandwidth_idx = np.empty(support.shape[0], dtype=np.int32)
        selected_temperature_vector = np.empty(
            (support.shape[0], calibration_history.shape[1]),
            dtype=np.float64,
        )
        for support_pos, candidate_idx in enumerate(support):
            objectives = np.asarray(
                [
                    np.mean(
                        np.square(
                            hv_scores_for_candidate(
                                candidate_idx=int(candidate_idx),
                                calibration_targets=calibration_targets,
                                horizontal_idx=augmented_horizontal,
                                weight_matrix=weights,
                                target_floor=target_floor,
                            )
                        )
                    )
                    for weights in candidate_weights
                ],
                dtype=np.float64,
            )
            selected_idx = int(np.argmin(objectives))
            selected_bandwidth_idx[support_pos] = selected_idx
            selected_temperature_vector[support_pos] = temperatures[selected_idx]
            p_value = hv_p_value_for_candidate(
                candidate_idx=int(candidate_idx),
                calibration_targets=calibration_targets,
                horizontal_idx=augmented_horizontal,
                weight_matrix=candidate_weights[selected_idx],
                target_floor=target_floor,
                p_value_mode=resolved_p_value_mode,
                p_value_rank_values=augmented_rank,
                target_bin_count=resolved_target_bin_count,
            )
            p_values[support_pos] = p_value
            accepted_mask[support_pos] = p_value > float(alpha)
    else:
        weights = vertical_weight_matrix(augmented_history, config=weight_config)
        for support_pos, candidate_idx in enumerate(support):
            p_value = hv_p_value_for_candidate(
                candidate_idx=int(candidate_idx),
                calibration_targets=calibration_targets,
                horizontal_idx=augmented_horizontal,
                weight_matrix=weights,
                target_floor=target_floor,
                query_atom_mode=atom_mode,
                p_value_mode=resolved_p_value_mode,
                p_value_rank_values=augmented_rank,
                target_bin_count=resolved_target_bin_count,
            )
            p_values[support_pos] = p_value
            accepted_mask[support_pos] = p_value > float(alpha)

    if np.any(accepted_mask):
        predicted_idx = int(support[np.flatnonzero(accepted_mask)[-1]])
    else:
        predicted_idx = num_steps - 1
    return HVConformalResult(
        predicted_idx=predicted_idx,
        support=support,
        p_values=p_values,
        accepted_mask=accepted_mask,
        set_size=int(np.sum(accepted_mask)),
        min_p_value=float(np.min(p_values)) if p_values.size else float("nan"),
        max_p_value=float(np.max(p_values)) if p_values.size else float("nan"),
        selected_bandwidth_idx=selected_bandwidth_idx,
        selected_temperature_vector=selected_temperature_vector,
    )


def full_conformal_hv_predictions(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    query_history: np.ndarray,
    query_horizontal_idx: np.ndarray,
    alpha: float,
    num_steps: int,
    support_min_step: int,
    target_floor: int | None = None,
    weight_config: VerticalWeightConfig | None = None,
    candidate_temperature_vectors: np.ndarray | None = None,
    query_atom_mode: str = "candidate",
    p_value_mode: str = "global",
    calibration_p_value_rank: np.ndarray | None = None,
    query_p_value_rank: np.ndarray | None = None,
    target_bin_count: int | None = None,
) -> dict[str, np.ndarray]:
    atom_mode = _validate_query_atom_mode(query_atom_mode)
    resolved_p_value_mode = _validate_p_value_mode(p_value_mode)
    resolved_target_bin_count = _validate_target_bin_count(target_bin_count)
    calibration_targets_array = np.asarray(calibration_targets, dtype=np.int32)
    queries = np.asarray(query_history, dtype=np.float64)
    query_horizontal = np.asarray(query_horizontal_idx, dtype=np.int32)
    if queries.ndim != 2:
        raise ValueError(f"query_history must be 2D, got shape {queries.shape}.")
    if query_horizontal.shape != (queries.shape[0],):
        raise ValueError(f"query_horizontal_idx must have shape {(queries.shape[0],)}, got {query_horizontal.shape}.")
    calibration_rank = _validate_optional_rank_values(
        calibration_p_value_rank,
        expected_shape=(calibration_targets_array.shape[0],),
        name="calibration_p_value_rank",
    )
    query_rank = _validate_optional_rank_values(
        query_p_value_rank,
        expected_shape=(queries.shape[0],),
        name="query_p_value_rank",
    )
    if (calibration_rank is None) != (query_rank is None):
        raise ValueError("calibration_p_value_rank and query_p_value_rank must be provided together.")

    support = np.arange(int(support_min_step), int(num_steps), dtype=np.int32)
    predicted = np.zeros(queries.shape[0], dtype=np.int32)
    p_value_rows = np.zeros((queries.shape[0], support.shape[0]), dtype=np.float64)
    accepted_rows = np.zeros((queries.shape[0], support.shape[0]), dtype=bool)
    set_sizes = np.zeros(queries.shape[0], dtype=np.int32)
    selected_bandwidth_rows = None
    selected_temperature_rows = None
    if candidate_temperature_vectors is not None:
        temperatures = _validate_candidate_temperature_vectors(
            candidate_temperature_vectors,
            feature_dimension=queries.shape[1],
        )
        selected_bandwidth_rows = np.empty((queries.shape[0], support.shape[0]), dtype=np.int32)
        selected_temperature_rows = np.empty(
            (queries.shape[0], support.shape[0], queries.shape[1]),
            dtype=np.float64,
        )
    for query_idx in range(queries.shape[0]):
        result = full_conformal_hv_upper_bound(
            calibration_history=calibration_history,
            calibration_targets=calibration_targets_array,
            calibration_horizontal_idx=calibration_horizontal_idx,
            query_history=queries[query_idx],
            query_horizontal_idx=int(query_horizontal[query_idx]),
            alpha=alpha,
            num_steps=num_steps,
            support_min_step=support_min_step,
            target_floor=target_floor,
            weight_config=weight_config,
            candidate_temperature_vectors=candidate_temperature_vectors,
            query_atom_mode=atom_mode,
            p_value_mode=resolved_p_value_mode,
            calibration_p_value_rank=calibration_rank,
            query_p_value_rank=None if query_rank is None else float(query_rank[query_idx]),
            target_bin_count=resolved_target_bin_count,
        )
        predicted[query_idx] = int(result.predicted_idx)
        p_value_rows[query_idx] = result.p_values
        accepted_rows[query_idx] = result.accepted_mask
        set_sizes[query_idx] = int(result.set_size)
        if selected_bandwidth_rows is not None:
            selected_bandwidth_rows[query_idx] = result.selected_bandwidth_idx
            selected_temperature_rows[query_idx] = result.selected_temperature_vector

    outputs = {
        "predicted_idx": predicted,
        "support": support,
        "p_values": p_value_rows,
        "accepted_mask": accepted_rows,
        "set_size": set_sizes,
    }
    if selected_bandwidth_rows is not None:
        outputs["selected_bandwidth_idx"] = selected_bandwidth_rows
        outputs["selected_temperature_vector"] = selected_temperature_rows
        outputs["candidate_temperature_vectors"] = temperatures
    return outputs


def _scaled_vertical_history(
    history_matrix: np.ndarray,
    *,
    config: VerticalWeightConfig,
) -> np.ndarray:
    histories = np.asarray(history_matrix, dtype=np.float64)
    if histories.ndim != 2:
        raise ValueError(f"history_matrix must be 2D, got shape {histories.shape}.")
    if not np.all(np.isfinite(histories)):
        raise ValueError("history_matrix must contain finite values.")

    mode = str(config.mode)
    if mode == "scalar_softmax":
        temperature = float(config.temperature)
        if temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        return histories / np.sqrt(temperature)
    if mode == "coordinate_softmax":
        if config.temperature_vector is None:
            raise ValueError("coordinate_softmax requires temperature_vector.")
        temperature_vector = np.asarray(config.temperature_vector, dtype=np.float64)
        if temperature_vector.shape != (histories.shape[1],):
            raise ValueError(
                f"temperature_vector must have shape {(histories.shape[1],)}, "
                f"got {temperature_vector.shape}."
            )
        if np.any(temperature_vector <= 0.0):
            raise ValueError("All coordinate temperatures must be positive.")
        return histories / np.sqrt(temperature_vector)[None, :]
    raise ValueError(f"Unknown vertical weight mode={mode!r}.")


def _pairwise_negative_squared_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    squared_distance = np.zeros((left.shape[0], right.shape[0]), dtype=np.float64)
    for coordinate_idx in range(left.shape[1]):
        difference = (
            left[:, coordinate_idx, None]
            - right[None, :, coordinate_idx]
        )
        squared_distance += np.square(difference)
    return -squared_distance


def _validate_candidate_temperature_vectors(
    candidate_temperature_vectors: np.ndarray,
    *,
    feature_dimension: int,
) -> np.ndarray:
    temperatures = np.asarray(candidate_temperature_vectors, dtype=np.float64)
    if temperatures.ndim != 2 or temperatures.shape[0] < 1 or temperatures.shape[1] != feature_dimension:
        raise ValueError(
            "candidate_temperature_vectors must have shape "
            f"(num_candidates, {feature_dimension}), got {temperatures.shape}."
        )
    if not np.all(np.isfinite(temperatures)) or np.any(temperatures <= 0.0):
        raise ValueError("All candidate temperature coordinates must be positive and finite.")
    return temperatures


def prepare_candidate_specific_bandwidth_precomputation(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    target_floor: int,
    candidate_temperature_vectors: np.ndarray,
    row_batch_size: int = 256,
) -> CandidateSpecificBandwidthPrecomputation:
    """Precompute the calibration-only terms in Appendix B.2 for an ordered bandwidth grid."""
    calibration = np.asarray(calibration_history, dtype=np.float64)
    targets = np.asarray(calibration_targets, dtype=np.int32)
    horizontal = np.asarray(calibration_horizontal_idx, dtype=np.float64)
    if calibration.ndim != 2 or calibration.shape[0] < 2 or not np.all(np.isfinite(calibration)):
        raise ValueError("calibration_history must be a finite 2D matrix with at least two rows.")
    if targets.shape != (calibration.shape[0],):
        raise ValueError(f"calibration_targets must have shape {(calibration.shape[0],)}, got {targets.shape}.")
    if horizontal.shape != targets.shape or not np.all(np.isfinite(horizontal)):
        raise ValueError(f"calibration_horizontal_idx must be finite with shape {targets.shape}.")
    target_floor = int(target_floor)
    if target_floor < 0:
        raise ValueError(f"target_floor must be nonnegative, got {target_floor}.")
    if row_batch_size <= 0:
        raise ValueError(f"row_batch_size must be positive, got {row_batch_size}.")
    temperatures = _validate_candidate_temperature_vectors(
        candidate_temperature_vectors,
        feature_dimension=calibration.shape[1],
    )
    residual = np.maximum(targets, target_floor).astype(np.float64) - horizontal
    log_denominator = np.empty((temperatures.shape[0], calibration.shape[0]), dtype=np.float64)
    neighbor_mean = np.empty_like(log_denominator)

    for candidate_idx, temperature in enumerate(temperatures):
        scaled = calibration / np.sqrt(temperature)[None, :]
        squared_norm = np.sum(np.square(scaled), axis=1)
        for start in range(0, calibration.shape[0], int(row_batch_size)):
            stop = min(start + int(row_batch_size), calibration.shape[0])
            squared_distance = (
                squared_norm[start:stop, None]
                + squared_norm[None, :]
                - 2.0 * (scaled[start:stop] @ scaled.T)
            )
            np.maximum(squared_distance, 0.0, out=squared_distance)
            log_kernel = -squared_distance
            local_rows = np.arange(stop - start)
            global_rows = np.arange(start, stop)
            log_kernel[local_rows, global_rows] = -np.inf
            row_max = np.max(log_kernel, axis=1, keepdims=True)
            if not np.all(np.isfinite(row_max)):
                raise ValueError("Candidate-specific calibration weights became degenerate.")
            shifted_kernel = np.exp(log_kernel - row_max)
            row_sums = np.sum(shifted_kernel, axis=1)
            if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
                raise ValueError("Candidate-specific calibration weights have invalid row sums.")
            log_denominator[candidate_idx, start:stop] = row_max[:, 0] + np.log(row_sums)
            neighbor_mean[candidate_idx, start:stop] = (shifted_kernel @ residual) / row_sums

    return CandidateSpecificBandwidthPrecomputation(
        calibration_history=calibration,
        calibration_target_star=np.maximum(targets, target_floor).astype(np.float64),
        calibration_residual=residual,
        candidate_temperature_vectors=temperatures,
        calibration_log_denominator=log_denominator,
        calibration_neighbor_mean=neighbor_mean,
        target_floor=target_floor,
    )


def full_conformal_hv_predictions_candidate_specific(
    *,
    precomputation: CandidateSpecificBandwidthPrecomputation,
    query_history: np.ndarray,
    query_horizontal_idx: np.ndarray,
    alpha: float,
    num_steps: int,
    support_min_step: int,
    p_value_mode: str = "global",
    calibration_p_value_rank: np.ndarray | None = None,
    query_p_value_rank: np.ndarray | None = None,
    target_bin_count: int | None = None,
) -> dict[str, np.ndarray]:
    calibration = precomputation.calibration_history
    residual = precomputation.calibration_residual
    temperatures = precomputation.candidate_temperature_vectors
    queries = np.asarray(query_history, dtype=np.float64)
    query_horizontal = np.asarray(query_horizontal_idx, dtype=np.float64)
    num_steps = _validate_num_steps(num_steps)
    support_min_step = int(support_min_step)
    resolved_p_value_mode = _validate_p_value_mode(p_value_mode)
    resolved_target_bin_count = _validate_target_bin_count(target_bin_count)
    if queries.ndim != 2 or queries.shape[1] != calibration.shape[1] or not np.all(np.isfinite(queries)):
        raise ValueError(
            f"query_history must be finite with shape (q, {calibration.shape[1]}), got {queries.shape}."
        )
    if query_horizontal.shape != (queries.shape[0],) or not np.all(np.isfinite(query_horizontal)):
        raise ValueError(f"query_horizontal_idx must be finite with shape {(queries.shape[0],)}.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if support_min_step < precomputation.target_floor or support_min_step >= num_steps:
        raise ValueError(
            "support_min_step must lie between the precomputed target floor "
            f"{precomputation.target_floor} and {num_steps - 1}."
        )
    calibration_rank = _validate_optional_rank_values(
        calibration_p_value_rank,
        expected_shape=(calibration.shape[0],),
        name="calibration_p_value_rank",
    )
    query_rank = _validate_optional_rank_values(
        query_p_value_rank,
        expected_shape=(queries.shape[0],),
        name="query_p_value_rank",
    )
    if (calibration_rank is None) != (query_rank is None):
        raise ValueError("calibration_p_value_rank and query_p_value_rank must be provided together.")
    support = np.arange(int(support_min_step), int(num_steps), dtype=np.int32)
    num_queries = queries.shape[0]
    p_values = np.empty((num_queries, support.size), dtype=np.float64)
    selected_indices = np.empty((num_queries, support.size), dtype=np.int32)
    selected_objectives = np.empty((num_queries, support.size), dtype=np.float64)

    for query_idx, (query, horizontal) in enumerate(zip(queries, query_horizontal, strict=True)):
        log_kernel = -np.sum(
            np.square(calibration - query[None, :])[None, :, :]
            / temperatures[:, None, :],
            axis=2,
        )
        pi = _stable_logistic(
            log_kernel - precomputation.calibration_log_denominator
        )
        log_kernel_max = np.max(log_kernel, axis=1, keepdims=True)
        shifted_kernel = np.exp(log_kernel - log_kernel_max)
        kernel_sums = np.sum(shifted_kernel, axis=1)
        if np.any(kernel_sums <= 0.0) or not np.all(np.isfinite(kernel_sums)):
            raise ValueError("Candidate-specific query weights have invalid denominators.")
        test_neighbor_mean = (shifted_kernel @ residual) / kernel_sums
        base_score = (
            residual[None, :]
            - (1.0 - pi) * precomputation.calibration_neighbor_mean
        )
        coefficient_a = (
            1.0 + np.sum(np.square(pi), axis=1)
        ) / float(calibration.shape[0] + 1)
        coefficient_b = (
            test_neighbor_mean + np.sum(pi * base_score, axis=1)
        ) / float(calibration.shape[0] + 1)
        coefficient_c = (
            np.square(test_neighbor_mean) + np.sum(np.square(base_score), axis=1)
        ) / float(calibration.shape[0] + 1)

        candidate_residual = support.astype(np.float64) - horizontal
        objectives = (
            coefficient_a[:, None] * np.square(candidate_residual)[None, :]
            - 2.0 * coefficient_b[:, None] * candidate_residual[None, :]
            + coefficient_c[:, None]
        )
        selected_indices[query_idx] = np.argmin(objectives, axis=0).astype(np.int32)
        selected_objectives[query_idx] = objectives[
            selected_indices[query_idx],
            np.arange(support.size),
        ]

        for support_pos, (candidate_idx, query_residual) in enumerate(
            zip(support, candidate_residual, strict=True)
        ):
            bandwidth_idx = int(selected_indices[query_idx, support_pos])
            calibration_scores = (
                base_score[bandwidth_idx]
                - pi[bandwidth_idx] * query_residual
            )
            query_score = query_residual - test_neighbor_mean[bandwidth_idx]
            augmented_scores = np.concatenate(
                [calibration_scores, np.asarray([query_score], dtype=np.float64)]
            )
            if resolved_p_value_mode == "target_binwise":
                augmented_targets = np.concatenate(
                    [
                        precomputation.calibration_target_star,
                        np.asarray([float(candidate_idx)], dtype=np.float64),
                    ]
                )
                group = _target_bin_group(
                    augmented_scores,
                    augmented_targets,
                    target_floor=precomputation.target_floor,
                    target_bin_count=resolved_target_bin_count,
                )
                p_values[query_idx, support_pos] = float(
                    np.mean(augmented_scores[group] >= query_score)
                )
                continue

            if calibration_rank is None:
                augmented_pilots = np.concatenate(
                    [
                        precomputation.calibration_target_star - calibration_scores,
                        np.asarray([float(candidate_idx) - query_score], dtype=np.float64),
                    ]
                )
            else:
                augmented_pilots = np.concatenate(
                    [
                        calibration_rank,
                        np.asarray([query_rank[query_idx]], dtype=np.float64),
                    ]
                )
            p_values[query_idx, support_pos] = _p_value_from_scores_and_pilots(
                augmented_scores,
                augmented_pilots,
                p_value_mode=resolved_p_value_mode,
            )

    accepted = p_values > float(alpha)
    set_sizes = np.sum(accepted, axis=1).astype(np.int32)
    has_accepted = np.any(accepted, axis=1)
    last_positions = support.size - 1 - np.argmax(accepted[:, ::-1], axis=1)
    predicted = np.full(num_queries, int(num_steps) - 1, dtype=np.int32)
    predicted[has_accepted] = support[last_positions[has_accepted]]
    return {
        "predicted_idx": predicted,
        "support": support,
        "p_values": p_values,
        "accepted_mask": accepted,
        "set_size": set_sizes,
        "selected_bandwidth_idx": selected_indices,
        "selected_temperature_vector": temperatures[selected_indices],
        "selected_bandwidth_objective": selected_objectives,
        "candidate_temperature_vectors": temperatures,
        "bandwidth_selection_mode": np.asarray("exact_candidate_specific"),
    }


def _stable_logistic(values: np.ndarray) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float64)
    nonnegative = values >= 0.0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exp_values = np.exp(values[~nonnegative])
    result[~nonnegative] = exp_values / (1.0 + exp_values)
    return result


def full_conformal_hv_predictions_vectorized(
    *,
    calibration_history: np.ndarray,
    calibration_targets: np.ndarray,
    calibration_horizontal_idx: np.ndarray,
    query_history: np.ndarray,
    query_horizontal_idx: np.ndarray,
    alpha: float,
    num_steps: int,
    support_min_step: int,
    target_floor: int | None = None,
    weight_config: VerticalWeightConfig | None = None,
    candidate_temperature_vectors: np.ndarray | None = None,
    query_batch_size: int = 256,
    query_atom_mode: str = "candidate",
    p_value_mode: str = "global",
    calibration_p_value_rank: np.ndarray | None = None,
    query_p_value_rank: np.ndarray | None = None,
    target_bin_count: int | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate full conformal with fixed B.3 weights or exact candidate-specific B.2 bandwidths."""
    atom_mode = _validate_query_atom_mode(query_atom_mode)
    resolved_p_value_mode = _validate_p_value_mode(p_value_mode)
    resolved_target_bin_count = _validate_target_bin_count(target_bin_count)
    calibration = np.asarray(calibration_history, dtype=np.float64)
    targets = np.asarray(calibration_targets, dtype=np.int32)
    calibration_horizontal = np.asarray(calibration_horizontal_idx, dtype=np.int32)
    queries = np.asarray(query_history, dtype=np.float64)
    query_horizontal = np.asarray(query_horizontal_idx, dtype=np.int32)
    num_steps = _validate_num_steps(num_steps)
    support_min_step = int(support_min_step)
    if support_min_step < 0 or support_min_step >= num_steps:
        raise ValueError(f"support_min_step must lie in [0, {num_steps - 1}], got {support_min_step}.")
    if target_floor is None:
        target_floor = support_min_step
    target_floor = int(target_floor)
    if target_floor < 0 or target_floor >= num_steps:
        raise ValueError(f"target_floor must lie in [0, {num_steps - 1}], got {target_floor}.")
    if candidate_temperature_vectors is not None and support_min_step < target_floor:
        raise ValueError("Exact candidate-specific bandwidth selection requires support_min_step >= target_floor.")
    if candidate_temperature_vectors is not None and weight_config is not None:
        raise ValueError("Provide either candidate_temperature_vectors (B.2) or weight_config (B.3), not both.")
    if candidate_temperature_vectors is not None and atom_mode != "candidate":
        raise ValueError("Exact candidate-specific bandwidth selection requires query_atom_mode='candidate'.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if query_batch_size <= 0:
        raise ValueError(f"query_batch_size must be positive, got {query_batch_size}.")
    if calibration.ndim != 2 or calibration.shape[0] < 2:
        raise ValueError(
            f"calibration_history must be 2D with at least two rows, got shape {calibration.shape}."
        )
    if queries.ndim != 2 or queries.shape[1] != calibration.shape[1]:
        raise ValueError(
            f"query_history must have shape (q, {calibration.shape[1]}), got {queries.shape}."
        )
    if targets.shape != (calibration.shape[0],):
        raise ValueError(f"calibration_targets must have shape {(calibration.shape[0],)}, got {targets.shape}.")
    if calibration_horizontal.shape != targets.shape:
        raise ValueError(
            f"calibration_horizontal_idx must have shape {targets.shape}, got {calibration_horizontal.shape}."
        )
    if query_horizontal.shape != (queries.shape[0],):
        raise ValueError(f"query_horizontal_idx must have shape {(queries.shape[0],)}, got {query_horizontal.shape}.")
    calibration_rank = _validate_optional_rank_values(
        calibration_p_value_rank,
        expected_shape=(calibration.shape[0],),
        name="calibration_p_value_rank",
    )
    query_rank = _validate_optional_rank_values(
        query_p_value_rank,
        expected_shape=(queries.shape[0],),
        name="query_p_value_rank",
    )
    if (calibration_rank is None) != (query_rank is None):
        raise ValueError("calibration_p_value_rank and query_p_value_rank must be provided together.")

    if candidate_temperature_vectors is not None:
        precomputation = prepare_candidate_specific_bandwidth_precomputation(
            calibration_history=calibration,
            calibration_targets=targets,
            calibration_horizontal_idx=calibration_horizontal,
            target_floor=target_floor,
            candidate_temperature_vectors=candidate_temperature_vectors,
            row_batch_size=query_batch_size,
        )
        return full_conformal_hv_predictions_candidate_specific(
            precomputation=precomputation,
            query_history=queries,
            query_horizontal_idx=query_horizontal,
            alpha=float(alpha),
            num_steps=num_steps,
            support_min_step=support_min_step,
            p_value_mode=resolved_p_value_mode,
            calibration_p_value_rank=calibration_rank,
            query_p_value_rank=query_rank,
            target_bin_count=resolved_target_bin_count,
        )

    config = weight_config or VerticalWeightConfig()
    scaled_calibration = _scaled_vertical_history(calibration, config=config)
    scaled_queries = _scaled_vertical_history(queries, config=config)
    calibration_log_kernel = _pairwise_negative_squared_distance(
        scaled_calibration,
        scaled_calibration,
    )
    np.fill_diagonal(calibration_log_kernel, -np.inf)
    row_max = np.max(calibration_log_kernel, axis=1)
    if not np.all(np.isfinite(row_max)):
        raise ValueError("Vertical weights became degenerate after removing self weights.")
    shifted_kernel = np.exp(calibration_log_kernel - row_max[:, None])
    row_sums = np.sum(shifted_kernel, axis=1)
    if np.any(row_sums <= 0.0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("Vertical weights have nonpositive or nonfinite row sums.")
    calibration_weights = shifted_kernel / row_sums[:, None]
    calibration_log_sums = row_max + np.log(row_sums)

    calibration_residual = (
        np.maximum(targets, target_floor).astype(np.float64)
        - calibration_horizontal.astype(np.float64)
    )
    calibration_neighbor_mean = calibration_weights @ calibration_residual

    support = np.arange(support_min_step, num_steps, dtype=np.int32)
    predicted = np.zeros(queries.shape[0], dtype=np.int32)
    p_value_rows = np.zeros((queries.shape[0], support.shape[0]), dtype=np.float64)
    accepted_rows = np.zeros((queries.shape[0], support.shape[0]), dtype=bool)
    set_sizes = np.zeros(queries.shape[0], dtype=np.int32)

    for batch_start in range(0, queries.shape[0], int(query_batch_size)):
        batch_stop = min(batch_start + int(query_batch_size), queries.shape[0])
        query_log_kernel = _pairwise_negative_squared_distance(
            scaled_calibration,
            scaled_queries[batch_start:batch_stop],
        )
        query_column_max = np.max(query_log_kernel, axis=0)
        query_shifted = np.exp(query_log_kernel - query_column_max[None, :])
        query_column_sums = np.sum(query_shifted, axis=0)
        if np.any(query_column_sums <= 0.0) or not np.all(np.isfinite(query_column_sums)):
            raise ValueError("Query vertical weights have nonpositive or nonfinite column sums.")
        query_weights = query_shifted / query_column_sums[None, :]
        query_neighbor_mean = query_weights.T @ calibration_residual

        query_mix = _stable_logistic(
            query_log_kernel - calibration_log_sums[:, None]
        )
        batch_horizontal = query_horizontal[batch_start:batch_stop].astype(np.float64)
        batch_p_values = p_value_rows[batch_start:batch_stop]
        for support_pos, candidate_idx in enumerate(support):
            query_residual = float(candidate_idx) - batch_horizontal
            calibration_query_residual = query_residual
            if atom_mode == "one":
                calibration_query_residual = float(target_floor) - batch_horizontal
            calibration_scores = (
                calibration_residual[:, None]
                - (1.0 - query_mix) * calibration_neighbor_mean[:, None]
                - query_mix * calibration_query_residual[None, :]
            )
            query_scores = query_residual - query_neighbor_mean
            if resolved_p_value_mode == "global":
                calibration_counts = np.sum(
                    calibration_scores >= query_scores[None, :],
                    axis=0,
                )
                batch_p_values[:, support_pos] = (
                    calibration_counts.astype(np.float64) + 1.0
                ) / float(calibration.shape[0] + 1)
            elif resolved_p_value_mode == "binwise":
                if calibration_rank is None:
                    calibration_pilots = (
                        np.maximum(targets, target_floor).astype(np.float64)[:, None]
                        - calibration_scores
                    )
                    query_pilots = float(candidate_idx) - query_scores
                else:
                    calibration_pilots = np.broadcast_to(
                        calibration_rank[:, None],
                        calibration_scores.shape,
                    )
                    query_pilots = query_rank[batch_start:batch_stop]
                augmented_pilots = np.vstack([calibration_pilots, query_pilots[None, :]])
                augmented_scores = np.vstack([calibration_scores, query_scores[None, :]])
                bin_size = min(int(np.ceil(0.1 * float(calibration.shape[0] + 1))), 200)
                for batch_column in range(batch_stop - batch_start):
                    sorted_indices = _pilot_order(
                        augmented_pilots[:, batch_column],
                        augmented_scores[:, batch_column],
                    )
                    query_order_rank = int(np.flatnonzero(sorted_indices == calibration.shape[0])[0])
                    start, stop = _bin_start_stop(
                        calibration.shape[0] + 1,
                        bin_size,
                        query_order_rank,
                    )
                    group = sorted_indices[start:stop]
                    batch_p_values[batch_column, support_pos] = float(
                        np.mean(augmented_scores[group, batch_column] >= query_scores[batch_column])
                    )
            else:
                augmented_scores = np.vstack([calibration_scores, query_scores[None, :]])
                augmented_targets = np.concatenate(
                    [
                        np.maximum(targets, target_floor).astype(np.float64),
                        np.asarray([float(max(int(candidate_idx), int(target_floor)))], dtype=np.float64),
                    ]
                )
                for batch_column in range(batch_stop - batch_start):
                    group = _target_bin_group(
                        augmented_scores[:, batch_column],
                        augmented_targets,
                        target_floor=target_floor,
                        target_bin_count=resolved_target_bin_count,
                    )
                    batch_p_values[batch_column, support_pos] = float(
                        np.mean(augmented_scores[group, batch_column] >= query_scores[batch_column])
                    )

        batch_accepted = batch_p_values > float(alpha)
        accepted_rows[batch_start:batch_stop] = batch_accepted
        set_sizes[batch_start:batch_stop] = np.sum(batch_accepted, axis=1)
        has_accepted = np.any(batch_accepted, axis=1)
        last_positions = support.shape[0] - 1 - np.argmax(batch_accepted[:, ::-1], axis=1)
        batch_predicted = np.full(batch_stop - batch_start, num_steps - 1, dtype=np.int32)
        batch_predicted[has_accepted] = support[last_positions[has_accepted]]
        predicted[batch_start:batch_stop] = batch_predicted

    return {
        "predicted_idx": predicted,
        "support": support,
        "p_values": p_value_rows,
        "accepted_mask": accepted_rows,
        "set_size": set_sizes,
    }

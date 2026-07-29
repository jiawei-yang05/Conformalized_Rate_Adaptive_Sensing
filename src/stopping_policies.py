from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from trajectory_features import compute_gap_features, compute_oracle_indices


@dataclass
class PolicyDataset:
    theta_grid: np.ndarray
    loss_matrix: np.ndarray
    oracle_idx: np.ndarray
    oracle_theta: np.ndarray
    gap_matrix: np.ndarray
    gap_star: np.ndarray
    manifest_rows: list[dict[str, str]]
    calibration_all_idx: np.ndarray
    calibration_fit_idx: np.ndarray
    calibration_conf_idx: np.ndarray
    test_idx: np.ndarray


@dataclass
class RidgeModel:
    feature_names: list[str]
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    beta: np.ndarray


def make_policy_study_dir(study_dir: Path, tag: str) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = study_dir / "policy_studies" / f"{timestamp}_{tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def select_loss_matrix(arrays: dict[str, Any], oracle_loss: str) -> np.ndarray:
    key = f"loss_{oracle_loss}"
    if key not in arrays:
        raise KeyError(f"Unknown oracle loss: {oracle_loss}")
    return arrays[key]


def select_pairwise_matrix(arrays: dict[str, Any], gap_loss: str) -> np.ndarray:
    key = f"pairwise_recon_{gap_loss}"
    if key not in arrays:
        raise KeyError(f"Unknown gap loss: {gap_loss}")
    return arrays[key]


def build_split_indices(manifest_rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    calibration_all = [idx for idx, row in enumerate(manifest_rows) if row["split_role"] == "calibration"]
    calibration_fit = [
        idx for idx in calibration_all if int(manifest_rows[idx]["dataset_pos"]) % 2 == 0
    ]
    calibration_conf = [
        idx for idx in calibration_all if int(manifest_rows[idx]["dataset_pos"]) % 2 == 1
    ]
    test_idx = [idx for idx, row in enumerate(manifest_rows) if row["split_role"] == "test"]
    return (
        np.asarray(calibration_all, dtype=np.int32),
        np.asarray(calibration_fit, dtype=np.int32),
        np.asarray(calibration_conf, dtype=np.int32),
        np.asarray(test_idx, dtype=np.int32),
    )


def build_policy_dataset(
    arrays: dict[str, Any],
    c_value: float,
    oracle_loss: str,
    gap_loss: str,
    window_size: int,
    normalize_gap: str,
    gap_scale: float,
) -> PolicyDataset:
    theta_grid = arrays["theta_grid"]
    loss_matrix = select_loss_matrix(arrays, oracle_loss)
    oracle_idx = compute_oracle_indices(loss_matrix, c_value)
    pairwise_matrix = select_pairwise_matrix(arrays, gap_loss)

    gap_rows = []
    gap_star = []
    for image_idx in range(pairwise_matrix.shape[0]):
        gap_features = compute_gap_features(
            pairwise_matrix[image_idx],
            theta_grid,
            window_size=window_size,
            normalize=normalize_gap,
        )
        gap_path = gap_features["gap_monotone"] * gap_scale
        gap_rows.append(gap_path.astype(np.float32))

        effective_idx = max(int(oracle_idx[image_idx]), window_size)
        effective_idx = min(effective_idx, len(theta_grid) - 1)
        gap_star.append(float(gap_path[effective_idx]))

    calibration_all_idx, calibration_fit_idx, calibration_conf_idx, test_idx = build_split_indices(
        arrays["manifest_rows"]
    )
    return PolicyDataset(
        theta_grid=theta_grid.astype(np.float32),
        loss_matrix=loss_matrix.astype(np.float32),
        oracle_idx=oracle_idx.astype(np.int32),
        oracle_theta=theta_grid[oracle_idx].astype(np.float32),
        gap_matrix=np.stack(gap_rows, axis=0).astype(np.float32),
        gap_star=np.asarray(gap_star, dtype=np.float32),
        manifest_rows=arrays["manifest_rows"],
        calibration_all_idx=calibration_all_idx,
        calibration_fit_idx=calibration_fit_idx,
        calibration_conf_idx=calibration_conf_idx,
        test_idx=test_idx,
    )


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_top_feature_matrix(
    table_dir: Path,
    manifest_rows: list[dict[str, str]],
    t0: int,
    top_k: int,
    feature_mode: str = "all",
) -> tuple[list[str], np.ndarray, float]:
    ranking_path = table_dir / f"online_rankings__t0_{t0:02d}.csv"
    table_path = table_dir / f"online_table__t0_{t0:02d}.csv"
    ranking_rows = load_csv_rows(ranking_path)
    online_rows = load_csv_rows(table_path)

    filtered_rankings = filter_ranking_rows_by_feature_mode(ranking_rows, feature_mode=feature_mode)

    feature_names = [row["feature"] for row in filtered_rankings[:top_k]]
    if not feature_names:
        raise ValueError(f"No features left after applying feature_mode={feature_mode!r} at t0={t0}.")

    image_id_to_index = {int(row["image_id"]): idx for idx, row in enumerate(manifest_rows)}
    matrix = np.full((len(manifest_rows), len(feature_names)), np.nan, dtype=np.float64)
    theta_value = float(online_rows[0]["theta"])

    for row in online_rows:
        image_idx = image_id_to_index[int(row["image_id"])]
        matrix[image_idx] = np.asarray([float(row[name]) for name in feature_names], dtype=np.float64)

    if np.any(~np.isfinite(matrix)):
        column_means = np.nanmean(matrix, axis=0)
        inds = np.where(~np.isfinite(matrix))
        matrix[inds] = np.take(column_means, inds[1])

    return feature_names, matrix, theta_value


def load_image_summary_feature_matrix(
    table_dir: Path,
    manifest_rows: list[dict[str, str]],
    feature_prefixes: tuple[str, ...] = ("target_",),
) -> tuple[list[str], np.ndarray]:
    summary_path = table_dir / "image_summary.csv"
    summary_rows = load_csv_rows(summary_path)
    image_id_to_index = {int(row["image_id"]): idx for idx, row in enumerate(manifest_rows)}

    if not summary_rows:
        raise ValueError(f"Image summary table is empty: {summary_path}")

    excluded = {
        "image_id",
        "dataset_name",
        "split_role",
        "dataset_pos",
        "source_split",
        "source_index",
        "label",
        "label_name",
        "oracle_idx",
        "oracle_theta",
        "c_value",
        "final_success_l1",
    }
    feature_names = [
        name
        for name in summary_rows[0].keys()
        if name not in excluded and any(name.startswith(prefix) for prefix in feature_prefixes)
    ]
    if not feature_names:
        raise ValueError(
            "No image-summary features matched the requested prefixes "
            f"{feature_prefixes!r} in {summary_path}."
        )

    matrix = np.full((len(manifest_rows), len(feature_names)), np.nan, dtype=np.float64)
    for row in summary_rows:
        image_idx = image_id_to_index[int(row["image_id"])]
        matrix[image_idx] = np.asarray([float(row[name]) for name in feature_names], dtype=np.float64)

    if np.any(~np.isfinite(matrix)):
        column_means = np.nanmean(matrix, axis=0)
        inds = np.where(~np.isfinite(matrix))
        matrix[inds] = np.take(column_means, inds[1])

    return feature_names, matrix


def _is_image_side_feature(feature_name: str) -> bool:
    if feature_name.startswith("recon_gap_"):
        return False
    if feature_name.startswith("input_recon_"):
        return False
    return feature_name.startswith("input_") or feature_name.startswith("recon_")


def _is_recon_side_feature(feature_name: str) -> bool:
    if feature_name.startswith("recon_gap_"):
        return False
    return feature_name.startswith("recon_")


def _is_input_side_feature(feature_name: str) -> bool:
    return feature_name.startswith("input_")


def _is_gap_feature(feature_name: str) -> bool:
    return feature_name.startswith("recon_gap_")


def _is_local_gap_feature(feature_name: str) -> bool:
    return feature_name.startswith("recon_gap_local_")


def _is_global_gap_feature(feature_name: str) -> bool:
    return feature_name.startswith("recon_gap_") and not feature_name.startswith("recon_gap_local_")


def filter_ranking_rows_by_feature_mode(
    ranking_rows: list[dict[str, str]],
    feature_mode: str,
) -> list[dict[str, str]]:
    if feature_mode == "all":
        return ranking_rows
    if feature_mode == "image_only":
        return [row for row in ranking_rows if _is_image_side_feature(row["feature"])]
    if feature_mode == "recon_only":
        return [row for row in ranking_rows if _is_recon_side_feature(row["feature"])]
    if feature_mode == "input_only":
        return [row for row in ranking_rows if _is_input_side_feature(row["feature"])]
    if feature_mode == "gap_only":
        return [row for row in ranking_rows if _is_gap_feature(row["feature"])]
    if feature_mode == "local_gap_only":
        return [row for row in ranking_rows if _is_local_gap_feature(row["feature"])]
    if feature_mode == "global_gap_only":
        return [row for row in ranking_rows if _is_global_gap_feature(row["feature"])]
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def fit_ridge_regression(x_train: np.ndarray, y_train: np.ndarray, ridge_lambda: float) -> RidgeModel:
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    y_mean = float(np.mean(y_train))

    x_scaled = (x_train - x_mean) / x_std
    xtx = x_scaled.T @ x_scaled
    regularizer = ridge_lambda * np.eye(x_scaled.shape[1], dtype=np.float64)
    beta = np.linalg.solve(xtx + regularizer, x_scaled.T @ (y_train - y_mean))
    return RidgeModel(
        feature_names=[],
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        beta=beta,
    )


def predict_ridge(model: RidgeModel, x: np.ndarray) -> np.ndarray:
    x_scaled = (x - model.x_mean) / model.x_std
    return x_scaled @ model.beta + model.y_mean


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or weights.ndim != 1 or values.size != weights.size:
        raise ValueError(
            "values and weights must be 1D arrays with the same length, "
            f"got {values.shape} and {weights.shape}."
        )
    if values.size == 0:
        raise ValueError("weighted_quantile requires at least one atom.")
    total_weight = float(np.sum(weights))
    if not np.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError(f"weights must sum to a positive finite value, got {total_weight}.")

    normalized = weights / total_weight
    sorter = np.argsort(values, kind="stable")
    sorted_values = values[sorter]
    sorted_weights = normalized[sorter]
    cdf = np.cumsum(sorted_weights)
    target = min(max(float(quantile), 0.0), 1.0)
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), sorted_values.size - 1)
    return float(sorted_values[idx])


def compute_weighted_quantile_oracle_indices(
    dataset: PolicyDataset,
    feature_matrix: np.ndarray,
    alpha: float,
    kernel_lambda: float,
    metric: str = "l2",
) -> dict[str, Any]:
    if kernel_lambda < 0.0:
        raise ValueError(f"kernel_lambda must be nonnegative, got {kernel_lambda}.")
    if metric != "l2":
        raise ValueError(f"Unknown metric: {metric}")

    reference_idx = dataset.calibration_fit_idx
    if reference_idx.size == 0:
        raise ValueError("Weighted-quantile predictor requires a non-empty calibration_fit split.")

    x_ref = np.asarray(feature_matrix[reference_idx], dtype=np.float64)
    x_all = np.asarray(feature_matrix, dtype=np.float64)
    y_ref = dataset.oracle_idx[reference_idx].astype(np.float64)

    x_mean = x_ref.mean(axis=0)
    x_std = x_ref.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    x_ref_scaled = (x_ref - x_mean) / x_std
    x_all_scaled = (x_all - x_mean) / x_std

    augmented_values = np.concatenate(
        [y_ref, np.array([len(dataset.theta_grid) - 1], dtype=np.float64)],
        axis=0,
    )
    predictions = np.empty(x_all.shape[0], dtype=np.float64)
    self_weights = np.empty(x_all.shape[0], dtype=np.float64)
    effective_sample_sizes = np.empty(x_all.shape[0], dtype=np.float64)

    for image_idx, x_query in enumerate(x_all_scaled):
        distances = np.linalg.norm(x_ref_scaled - x_query[None, :], axis=1)
        log_weights = np.concatenate(
            [-kernel_lambda * distances, np.array([0.0], dtype=np.float64)],
            axis=0,
        )
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights)
        weights /= np.sum(weights)

        predictions[image_idx] = weighted_quantile(augmented_values, weights, 1.0 - alpha)
        self_weights[image_idx] = float(weights[-1])
        effective_sample_sizes[image_idx] = float(1.0 / np.sum(weights**2))

    return {
        "predicted_idx": predictions,
        "self_weight": self_weights,
        "effective_sample_size": effective_sample_sizes,
        "x_mean": x_mean,
        "x_std": x_std,
        "reference_size": int(reference_idx.size),
        "metric": metric,
        "kernel_lambda": float(kernel_lambda),
    }


def conformal_upper_quantile(values: np.ndarray, alpha: float) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.size == 0:
        raise ValueError("Conformal quantile requires at least one value.")
    rank = int(math.ceil((values.size + 1) * (1.0 - alpha))) - 1
    rank = min(max(rank, 0), values.size - 1)
    return float(values[rank])


def conformal_lower_quantile(values: np.ndarray, alpha: float) -> float:
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.size == 0:
        raise ValueError("Conformal quantile requires at least one value.")
    rank = int(math.floor((values.size + 1) * alpha)) - 1
    if rank < 0:
        return float("-inf")
    rank = min(rank, values.size - 1)
    return float(values[rank])


def transform_gap_threshold_target(
    values: np.ndarray,
    target_transform: str,
    log_scale: float = 1.0,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if target_transform == "raw":
        return values.copy()
    if target_transform == "log1p":
        if log_scale <= 0.0:
            raise ValueError(f"log_scale must be positive for log1p transform, got {log_scale}.")
        return np.log1p(np.maximum(values, 0.0) / log_scale)
    raise ValueError(f"Unknown gap target transform: {target_transform}")


def inverse_gap_threshold_target(
    values: np.ndarray,
    target_transform: str,
    log_scale: float = 1.0,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if target_transform == "raw":
        return values.copy()
    if target_transform == "log1p":
        if log_scale <= 0.0:
            raise ValueError(f"log_scale must be positive for log1p transform, got {log_scale}.")
        return log_scale * np.expm1(values)
    raise ValueError(f"Unknown gap target transform: {target_transform}")


def clip_gap_thresholds(
    thresholds_raw: np.ndarray,
    current_gap: np.ndarray,
    threshold_clip: str,
    eps: float = 1e-12,
) -> dict[str, Any]:
    thresholds_raw = np.asarray(thresholds_raw, dtype=np.float64)
    current_gap = np.asarray(current_gap, dtype=np.float64)
    if thresholds_raw.shape != current_gap.shape:
        raise ValueError(
            "thresholds_raw and current_gap must have the same shape, "
            f"got {thresholds_raw.shape} vs {current_gap.shape}."
        )

    thresholds = thresholds_raw.copy()
    negative_preclip = thresholds_raw < 0.0
    upper_preclip = thresholds_raw > current_gap

    if threshold_clip == "none":
        pass
    elif threshold_clip == "nonnegative":
        thresholds = np.maximum(thresholds, 0.0)
    elif threshold_clip == "feasible":
        thresholds = np.minimum(current_gap, np.maximum(thresholds, 0.0))
    else:
        raise ValueError(f"Unknown gap threshold clip mode: {threshold_clip}")

    return {
        "thresholds": thresholds,
        "negative_preclip_mask": negative_preclip,
        "upper_preclip_mask": upper_preclip,
        "zero_threshold_mask": thresholds <= eps,
    }


def compute_gap_feature_thresholds(
    dataset: PolicyDataset,
    feature_matrix: np.ndarray,
    t0: int,
    ridge_lambda: float,
    alpha: float,
    target_transform: str = "raw",
    target_log_scale: float = 1.0,
    threshold_clip: str = "none",
    eps: float = 1e-12,
) -> dict[str, Any]:
    x_fit = feature_matrix[dataset.calibration_fit_idx]
    x_conf = feature_matrix[dataset.calibration_conf_idx]
    x_all = feature_matrix
    current_gap = dataset.gap_matrix[:, t0].astype(np.float64)

    if target_transform == "threshold_ratio":
        transformed_gap_star = np.clip(
            dataset.gap_star.astype(np.float64) / np.maximum(current_gap, eps),
            0.0,
            1.0,
        )
    else:
        transformed_gap_star = transform_gap_threshold_target(
            dataset.gap_star,
            target_transform=target_transform,
            log_scale=target_log_scale,
        )
    model = fit_ridge_regression(
        x_fit,
        transformed_gap_star[dataset.calibration_fit_idx],
        ridge_lambda,
    )
    pred_conf = predict_ridge(model, x_conf)
    correction = conformal_lower_quantile(
        transformed_gap_star[dataset.calibration_conf_idx] - pred_conf,
        alpha,
    )
    pred_all = predict_ridge(model, x_all)
    if target_transform == "threshold_ratio":
        thresholds_raw = current_gap * (pred_all + correction)
    else:
        thresholds_raw = inverse_gap_threshold_target(
            pred_all + correction,
            target_transform=target_transform,
            log_scale=target_log_scale,
        )
    clip_outputs = clip_gap_thresholds(
        thresholds_raw=thresholds_raw,
        current_gap=current_gap,
        threshold_clip=threshold_clip,
    )
    thresholds = clip_outputs["thresholds"]

    return {
        "model": model,
        "transformed_gap_star": transformed_gap_star,
        "pred_conf": pred_conf,
        "pred_all": pred_all,
        "correction": float(correction),
        "thresholds_raw": thresholds_raw,
        "thresholds": thresholds,
        "negative_preclip_mask": clip_outputs["negative_preclip_mask"],
        "upper_preclip_mask": clip_outputs["upper_preclip_mask"],
        "zero_threshold_mask": clip_outputs["zero_threshold_mask"],
        "safe_threshold_mask": thresholds <= dataset.gap_star + 1e-12,
        "current_gap": current_gap,
    }


def compute_constant_gap_thresholds(
    dataset: PolicyDataset,
    feature_matrix: np.ndarray,
    ridge_lambda: float,
    alpha: float,
    eps: float = 1e-12,
) -> dict[str, Any]:
    x_fit = feature_matrix[dataset.calibration_fit_idx]
    x_conf = feature_matrix[dataset.calibration_conf_idx]
    x_all = feature_matrix
    gap_star = dataset.gap_star.astype(np.float64)

    model = fit_ridge_regression(
        x_fit,
        gap_star[dataset.calibration_fit_idx],
        ridge_lambda,
    )
    pred_conf = predict_ridge(model, x_conf)
    correction = conformal_lower_quantile(
        gap_star[dataset.calibration_conf_idx] - pred_conf,
        alpha,
    )
    pred_all = predict_ridge(model, x_all)
    thresholds = pred_all + correction

    return {
        "model": model,
        "pred_conf": pred_conf,
        "pred_all": pred_all,
        "correction": float(correction),
        "thresholds": thresholds,
        "negative_threshold_mask": thresholds < 0.0,
        "zero_threshold_mask": thresholds <= eps,
        "safe_threshold_mask": thresholds <= gap_star + eps,
    }


def build_piecewise_threshold_matrix(
    num_images: int,
    num_steps: int,
    decision_thresholds: dict[int, np.ndarray],
    start_idx: int,
) -> np.ndarray:
    if start_idx < 0 or start_idx >= num_steps:
        raise ValueError(f"start_idx must lie in [0, {num_steps - 1}], got {start_idx}.")
    if not decision_thresholds:
        raise ValueError("decision_thresholds must contain at least one decision step.")

    threshold_matrix = np.full((num_images, num_steps), np.nan, dtype=np.float64)
    current_thresholds: np.ndarray | None = None

    for step in sorted(decision_thresholds):
        if step < start_idx or step >= num_steps:
            raise ValueError(
                f"Decision step {step} is outside the active range [{start_idx}, {num_steps - 1}]."
            )
        thresholds = np.asarray(decision_thresholds[step], dtype=np.float64)
        if thresholds.shape != (num_images,):
            raise ValueError(
                "Each decision-threshold vector must have shape "
                f"({num_images},), got {thresholds.shape} at step {step}."
            )

    for step in range(start_idx, num_steps):
        if step in decision_thresholds:
            current_thresholds = np.asarray(decision_thresholds[step], dtype=np.float64)
        if current_thresholds is not None:
            threshold_matrix[:, step] = current_thresholds

    return threshold_matrix


def baseline_gap_threshold(gap_star: np.ndarray, alpha: float) -> float:
    augmented = np.concatenate([np.asarray(gap_star, dtype=np.float64), np.array([0.0], dtype=np.float64)])
    return float(np.quantile(augmented, alpha, method="lower"))


def baseline_static_index(oracle_idx: np.ndarray, num_steps: int, alpha: float) -> int:
    augmented = np.concatenate([oracle_idx.astype(np.int64), np.array([num_steps - 1], dtype=np.int64)])
    idx_threshold = int(np.quantile(augmented, 1.0 - alpha, method="higher"))
    return min(idx_threshold, num_steps - 1)


def first_crossing_indices(
    score_matrix: np.ndarray,
    thresholds: np.ndarray,
    start_idx: int,
) -> np.ndarray:
    stop_idx = np.full(score_matrix.shape[0], score_matrix.shape[1] - 1, dtype=np.int32)
    for image_idx in range(score_matrix.shape[0]):
        for step in range(start_idx, score_matrix.shape[1]):
            if score_matrix[image_idx, step] <= thresholds[image_idx]:
                stop_idx[image_idx] = step
                break
    return stop_idx


def first_crossing_indices_time_varying(
    score_matrix: np.ndarray,
    threshold_matrix: np.ndarray,
    start_idx: int,
) -> np.ndarray:
    if score_matrix.shape != threshold_matrix.shape:
        raise ValueError(
            "score_matrix and threshold_matrix must have the same shape, "
            f"got {score_matrix.shape} vs {threshold_matrix.shape}."
        )

    stop_idx = np.full(score_matrix.shape[0], score_matrix.shape[1] - 1, dtype=np.int32)
    for image_idx in range(score_matrix.shape[0]):
        for step in range(start_idx, score_matrix.shape[1]):
            threshold = threshold_matrix[image_idx, step]
            if not np.isfinite(threshold):
                continue
            if score_matrix[image_idx, step] <= threshold:
                stop_idx[image_idx] = step
                break
    return stop_idx


def evaluate_stop_indices(
    stop_idx: np.ndarray,
    dataset: PolicyDataset,
    c_value: float,
    subset_idx: np.ndarray,
) -> dict[str, float]:
    subset_idx = np.asarray(subset_idx, dtype=np.int32)
    chosen_stop = stop_idx[subset_idx]
    losses = dataset.loss_matrix[subset_idx, chosen_stop]
    success = losses <= c_value
    chosen_theta = dataset.theta_grid[chosen_stop]
    oracle_theta = dataset.oracle_theta[subset_idx]

    return {
        "num_images": float(subset_idx.size),
        "success_rate": float(np.mean(success)),
        "avg_cost": float(np.mean(chosen_theta)),
        "avg_excess_cost": float(np.mean(chosen_theta - oracle_theta)),
        "avg_stop_idx": float(np.mean(chosen_stop)),
        "avg_oracle_idx": float(np.mean(dataset.oracle_idx[subset_idx])),
        "understop_rate": float(np.mean(chosen_stop < dataset.oracle_idx[subset_idx])),
    }


def evaluate_threshold_policy(
    dataset: PolicyDataset,
    thresholds: np.ndarray,
    start_idx: int,
    c_value: float,
    subset_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    stop_idx = first_crossing_indices(dataset.gap_matrix, thresholds, start_idx=start_idx)
    metrics = evaluate_stop_indices(stop_idx, dataset, c_value=c_value, subset_idx=subset_idx)
    return stop_idx, metrics


def evaluate_time_varying_threshold_policy(
    dataset: PolicyDataset,
    threshold_matrix: np.ndarray,
    start_idx: int,
    c_value: float,
    subset_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    stop_idx = first_crossing_indices_time_varying(
        dataset.gap_matrix,
        threshold_matrix,
        start_idx=start_idx,
    )
    metrics = evaluate_stop_indices(stop_idx, dataset, c_value=c_value, subset_idx=subset_idx)
    return stop_idx, metrics


def evaluate_index_policy(
    dataset: PolicyDataset,
    predicted_idx: np.ndarray,
    c_value: float,
    subset_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    # Direct upper-bound policies must round upward to preserve one-sided validity.
    clipped = np.clip(np.ceil(predicted_idx), 0, len(dataset.theta_grid) - 1).astype(np.int32)
    metrics = evaluate_stop_indices(clipped, dataset, c_value=c_value, subset_idx=subset_idx)
    return clipped, metrics


def policy_row(
    method: str,
    calibration_mode: str,
    metrics: dict[str, float],
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "method": method,
        "calibration_mode": calibration_mode,
    }
    row.update(metrics)
    row.update(extra)
    return row

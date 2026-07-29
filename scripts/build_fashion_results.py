from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from trajectory_cache import (
    read_json,
    read_manifest_rows,
    resolve_fashion_evaluation_split,
    write_json,
)  # noqa: E402
from trajectory_features import compute_oracle_indices  # noqa: E402
from stopping_policies import baseline_static_index  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final Fashion-MNIST CoRAS tables.")
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--adaptive_run_dir", type=Path, required=True)
    parser.add_argument("--adaptive_prediction_file", default="coras_predictions.npz")
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--c_mse", type=float, default=0.003)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--t0", type=int, default=5)
    parser.add_argument("--chunk_size", type=int, default=120)
    return parser.parse_args()


def validate_adaptive_run(
    config: dict, *, c_mse: float, alpha: float, t0: int, prediction_file: str
) -> None:
    expected = {
        "c_mse": float(c_mse),
        "alpha": float(alpha),
        "t0": int(t0),
        "hv_p_value_mode": "global",
    }
    if prediction_file == "scalar_softmax__floor.npz":
        expected.update({"variants": "floor", "history_feature_names": "recon_entropy_16bin"})
    elif prediction_file in {
        "full_conformal__h_entropy.npz",
        "full_conformal__entropy_horizontal_prediction.npz",
    }:
        expected.update({
            "bandwidth_selection_objective": "calibration_loo_stopping_index_point_prediction_mse",
            "vertical_target_definition": "T_i_star=max(T_i,t0)",
        })
    elif prediction_file == "coras_predictions.npz":
        expected = {
            "c_mse": float(c_mse),
            "alpha": float(alpha),
            "t0": int(t0),
            "coras_method": "candidate-specific bandwidth selection for full conformal prediction (Appendix B.2)",
            "state_scaling": "prespecified physical scaling; no calibration/test moments",
            "bandwidth_grid_shape": [9, 9],
            "tie_breaking": "first minimum in increasing horizontal exponent then increasing entropy exponent",
        }
    else:
        raise ValueError(f"Unsupported adaptive prediction file: {prediction_file}")
    mismatches = {key: (config.get(key), value) for key, value in expected.items() if config.get(key) != value}
    if prediction_file == "full_conformal__entropy_horizontal_prediction.npz":
        feature_slugs = [item.get("feature_slug") for item in config.get("feature_configs", [])]
        final_method_expected = {
            "bandwidth_mode": "block",
            "block_bandwidth_structure": "one tau_horizontal_prediction plus one separate tau_entropy",
            "feature_slugs": ["entropy_horizontal_prediction"],
        }
        final_method_actual = {
            "bandwidth_mode": config.get("bandwidth_mode"),
            "block_bandwidth_structure": config.get("block_bandwidth_structure"),
            "feature_slugs": feature_slugs,
        }
        mismatches.update(
            {
                key: (final_method_actual[key], value)
                for key, value in final_method_expected.items()
                if final_method_actual[key] != value
            }
        )
    if mismatches:
        raise ValueError(f"Adaptive run does not match the frozen Fashion method: {mismatches}")


def method_frame(
    *,
    method_key: str,
    method_label: str,
    test_idx: np.ndarray,
    manifest_rows: list[dict[str, str]],
    true_entropy: np.ndarray,
    target_idx: np.ndarray,
    bound_idx: np.ndarray,
    loss_matrix: np.ndarray,
    theta_grid: np.ndarray,
    common_floored_target_idx: np.ndarray,
    target_mean_square: np.ndarray,
    c_mse: float,
    chunk_size: int,
) -> pd.DataFrame:
    local = np.arange(test_idx.size)
    selected_loss = loss_matrix[test_idx, bound_idx]
    common_floored_target_theta = theta_grid[common_floored_target_idx]
    return pd.DataFrame(
        {
            "method_key": method_key,
            "method": method_label,
            "test_row_index": test_idx,
            "image_id": [manifest_rows[int(idx)].get("image_id", "") for idx in test_idx],
            "label_name": [manifest_rows[int(idx)].get("label_name", "") for idx in test_idx],
            "run_index": local // int(chunk_size),
            "true_entropy": true_entropy,
            "target_idx": target_idx,
            "bound_idx": bound_idx,
            "target_theta": theta_grid[target_idx],
            "bound_theta": theta_grid[bound_idx],
            "excess_theta": theta_grid[bound_idx] - theta_grid[target_idx],
            "stopping_covered": (target_idx <= bound_idx).astype(np.int8),
            "loss_success": (selected_loss <= float(c_mse)).astype(np.int8),
            "selected_loss": selected_loss,
            "relative_loss_margin": (selected_loss - float(c_mse)) / float(c_mse),
            "normalized_squared_error": selected_loss / target_mean_square,
            "common_floored_target_idx": common_floored_target_idx,
            "common_floored_target_theta": common_floored_target_theta,
            "excess_sampling_rate": theta_grid[bound_idx] - common_floored_target_theta,
        }
    )


def load_target_mean_square(
    project_root: Path,
    manifest_rows: list[dict[str, str]],
    image_indices: np.ndarray,
) -> np.ndarray:
    values = np.empty(image_indices.size, dtype=np.float64)
    for local_index, image_index in enumerate(image_indices):
        with Image.open(project_root / manifest_rows[int(image_index)]["target_relpath"]) as image:
            target = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
        values[local_index] = float(np.mean(np.square(target)))
    if np.any(values <= 0.0) or not np.all(np.isfinite(values)):
        raise ValueError("Normalized squared error requires positive finite target-image energy.")
    return values


def main() -> None:
    args = parse_args()
    cache_dir = args.cache_dir.expanduser().resolve()
    adaptive_run_dir = args.adaptive_run_dir.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    theta_grid = np.load(cache_dir / "theta_grid.npy")
    model_loss = np.load(cache_dir / "loss_mse.npy")
    raw_loss = np.load(cache_dir / "loss_raw_mse.npy")
    manifest_rows = read_manifest_rows(cache_dir / "manifest.csv")
    calibration_idx, test_idx = resolve_fashion_evaluation_split(manifest_rows)
    if model_loss.shape != raw_loss.shape or model_loss.shape != (len(manifest_rows), theta_grid.size):
        raise ValueError("Cache loss arrays, manifest, and theta grid are not aligned.")
    if test_idx.size % int(args.chunk_size) != 0:
        raise ValueError("Test size must divide evenly into fixed evaluation chunks.")

    feature_names = read_json(cache_dir / "feature_names.json")["feature_names"]
    entropy_idx = feature_names.index("entropy_16bin")
    target_features = np.load(cache_dir / "target_features.npy")
    true_entropy = target_features[test_idx, entropy_idx]
    target_mean_square = load_target_mean_square(data_root, manifest_rows, test_idx)

    raw_target_all = compute_oracle_indices(raw_loss, float(args.c_mse))
    model_target_all = compute_oracle_indices(model_loss, float(args.c_mse))
    raw_bound = baseline_static_index(raw_target_all[calibration_idx], theta_grid.size, float(args.alpha))
    model_bound = baseline_static_index(model_target_all[calibration_idx], theta_grid.size, float(args.alpha))

    adaptive_config = read_json(adaptive_run_dir / "run_config.json")
    validate_adaptive_run(
        adaptive_config,
        c_mse=float(args.c_mse),
        alpha=float(args.alpha),
        t0=int(args.t0),
        prediction_file=str(args.adaptive_prediction_file),
    )
    adaptive_output = np.load(adaptive_run_dir / str(args.adaptive_prediction_file))
    adaptive_bound = adaptive_output["predicted_idx"].astype(np.int32)
    if str(args.adaptive_prediction_file) == "coras_predictions.npz":
        if not np.array_equal(adaptive_output["calibration_indices"], calibration_idx):
            raise ValueError("CoRAS calibration indices do not match the comparison split.")
        if not np.array_equal(adaptive_output["test_indices"], test_idx):
            raise ValueError("CoRAS test indices do not match the comparison split.")
    if str(args.adaptive_prediction_file) in {
        "full_conformal__h_entropy.npz",
        "full_conformal__entropy_horizontal_prediction.npz",
    }:
        if adaptive_config.get("bandwidth_mode") == "block":
            selected_temperature = np.asarray(adaptive_output["selected_temperature_vector"], dtype=np.float64)
            expected_shape = (
                (2,)
                if str(args.adaptive_prediction_file) == "full_conformal__entropy_horizontal_prediction.npz"
                else (int(args.t0) + 1,)
            )
            if selected_temperature.shape != expected_shape:
                raise ValueError(f"Unexpected selected block temperature shape {selected_temperature.shape}.")
            if expected_shape != (2,) and not np.allclose(
                selected_temperature[: int(args.t0)], selected_temperature[0]
            ):
                raise ValueError("Expected one shared H temperature followed by one entropy temperature.")
        else:
            selected_tau = float(adaptive_output["selected_scalar_bandwidth_temperature"])
            if not np.isclose(selected_tau, 0.1):
                raise ValueError(f"Expected the selected H+entropy scalar bandwidth 0.1, got {selected_tau}.")
    if adaptive_bound.shape != (test_idx.size,) or np.any((adaptive_bound < 0) | (adaptive_bound >= theta_grid.size)):
        raise ValueError("Adaptive predictions are missing or outside the theta grid.")

    common_floored_target_idx = np.maximum(model_target_all[test_idx], int(args.t0)).astype(np.int32)
    frames = [
        method_frame(
            method_key="raw_fixed",
            method_label="Raw fixed-rate",
            test_idx=test_idx,
            manifest_rows=manifest_rows,
            true_entropy=true_entropy,
            target_idx=raw_target_all[test_idx],
            bound_idx=np.full(test_idx.size, raw_bound, dtype=np.int32),
            loss_matrix=raw_loss,
            theta_grid=theta_grid,
            common_floored_target_idx=common_floored_target_idx,
            target_mean_square=target_mean_square,
            c_mse=float(args.c_mse),
            chunk_size=int(args.chunk_size),
        ),
        method_frame(
            method_key="model_fixed",
            method_label="Model fixed-rate",
            test_idx=test_idx,
            manifest_rows=manifest_rows,
            true_entropy=true_entropy,
            target_idx=model_target_all[test_idx],
            bound_idx=np.full(test_idx.size, model_bound, dtype=np.int32),
            loss_matrix=model_loss,
            theta_grid=theta_grid,
            common_floored_target_idx=common_floored_target_idx,
            target_mean_square=target_mean_square,
            c_mse=float(args.c_mse),
            chunk_size=int(args.chunk_size),
        ),
        method_frame(
            method_key="adaptive",
            method_label="Adaptive",
            test_idx=test_idx,
            manifest_rows=manifest_rows,
            true_entropy=true_entropy,
            target_idx=model_target_all[test_idx],
            bound_idx=adaptive_bound,
            loss_matrix=model_loss,
            theta_grid=theta_grid,
            common_floored_target_idx=common_floored_target_idx,
            target_mean_square=target_mean_square,
            c_mse=float(args.c_mse),
            chunk_size=int(args.chunk_size),
        ),
    ]
    per_image = pd.concat(frames, ignore_index=True)
    per_image.to_csv(output_dir / "per_image_results.csv", index=False)

    summary = (
        per_image.groupby(["method_key", "method"], sort=False)
        .agg(
            query_n=("image_id", "size"),
            stopping_coverage=("stopping_covered", "mean"),
            loss_success=("loss_success", "mean"),
            mean_bound_theta=("bound_theta", "mean"),
            mean_target_theta=("target_theta", "mean"),
            mean_excess_theta=("excess_theta", "mean"),
            mean_excess_sampling_rate=("excess_sampling_rate", "mean"),
            mean_relative_loss_margin=("relative_loss_margin", "mean"),
            mean_normalized_squared_error=("normalized_squared_error", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "method_results.csv", index=False)
    chunks = (
        per_image.groupby(["method_key", "method", "run_index"], sort=False)
        .agg(
            query_n=("image_id", "size"),
            stopping_coverage=("stopping_covered", "mean"),
            loss_success=("loss_success", "mean"),
            mean_bound_theta=("bound_theta", "mean"),
            mean_target_theta=("target_theta", "mean"),
            mean_excess_theta=("excess_theta", "mean"),
            mean_excess_sampling_rate=("excess_sampling_rate", "mean"),
            mean_relative_loss_margin=("relative_loss_margin", "mean"),
            mean_normalized_squared_error=("normalized_squared_error", "mean"),
        )
        .reset_index()
    )
    chunks.to_csv(output_dir / "chunk_results.csv", index=False)

    quantiles = np.quantile(target_features[calibration_idx, entropy_idx], np.arange(0.1, 1.0, 0.1))
    edges = np.concatenate(([0.0], quantiles, [1.0]))
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("Calibration entropy quantile edges are not strictly increasing.")
    pd.DataFrame(
        {
            "bin_index": np.arange(10),
            "left": edges[:-1],
            "right": edges[1:],
            "interval": [
                f"[{left:.3f}, {right:.3f}{']' if idx == 9 else ')'}"
                for idx, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True))
            ],
        }
    ).to_csv(output_dir / "true_entropy_bin_edges.csv", index=False)

    write_json(
        output_dir / "run_config.json",
        {
            "cache_dir": str(cache_dir),
            "adaptive_run_dir": str(adaptive_run_dir),
            "adaptive_prediction_file": str(args.adaptive_prediction_file),
            "data_root": str(data_root),
            "adaptive_selected_scalar_bandwidth_temperature": float(
                adaptive_output["selected_scalar_bandwidth_temperature"]
            ) if "selected_scalar_bandwidth_temperature" in adaptive_output.files else None,
            "adaptive_selected_temperature_vector": (
                np.asarray(adaptive_output["selected_temperature_vector"], dtype=np.float64).tolist()
                if "selected_temperature_vector" in adaptive_output.files
                and str(args.adaptive_prediction_file) != "coras_predictions.npz"
                else None
            ),
            "adaptive_vertical_features": (
                "horizontal prediction + reconstruction entropy"
                if str(args.adaptive_prediction_file) in {
                    "full_conformal__entropy_horizontal_prediction.npz",
                    "coras_predictions.npz",
                }
                else "H + reconstruction entropy"
            ),
            "adaptive_bandwidth_selection": (
                "CoRAS candidate-specific full conformal"
                if str(args.adaptive_prediction_file) == "coras_predictions.npz"
                else "Calibration-only bandwidth selection"
            ),
            "relative_loss_margin_convention": "method_matched_loss: raw_fixed=loss_raw_mse; model_fixed/adaptive=loss_mse",
            "normalized_squared_error_convention": "method_matched_MSE divided by per-image mean(Y^2), equivalent to ||Y-prediction||_2^2/||Y||_2^2",
            "excess_sampling_reference": "shared_reconstruction_model_T_i_star=max(T_i,t0)",
            "c_mse": float(args.c_mse),
            "alpha": float(args.alpha),
            "t0": int(args.t0),
            "chunk_size": int(args.chunk_size),
            "calibration_n": int(calibration_idx.size),
            "test_n": int(test_idx.size),
            "test_run_count": int(test_idx.size // int(args.chunk_size)),
            "model_auto_coverage_at_t0": float(np.mean(model_target_all[test_idx] <= int(args.t0))),
        },
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from hv_conformal import (  # noqa: E402
    VerticalWeightConfig,
    full_conformal_hv_predictions_candidate_specific,
    full_conformal_hv_predictions_vectorized,
    prepare_candidate_specific_bandwidth_precomputation,
)
from trajectory_cache import load_cache_arrays, resolve_fashion_evaluation_split  # noqa: E402


EXPONENTS = tuple(range(-4, 5))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CoRAS on Fashion-MNIST and save a calibration-only bandwidth comparison."
    )
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--horizontal_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--calibration_n", type=int, default=6000)
    parser.add_argument("--test_n", type=int, default=6000)
    parser.add_argument("--c_mse", type=float, default=0.003)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--t0", type=int, default=5)
    parser.add_argument("--bandwidth_squared_ref", type=float, default=0.0125)
    parser.add_argument("--row_batch_size", type=int, default=256)
    parser.add_argument("--query_batch_size", type=int, default=256)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def oracle_indices(loss_matrix: np.ndarray, c_value: float) -> np.ndarray:
    below = np.asarray(loss_matrix) <= float(c_value)
    has_hit = np.any(below, axis=1)
    result = np.argmax(below, axis=1).astype(np.int32)
    result[~has_hit] = loss_matrix.shape[1] - 1
    return result


def fixed_physical_state(
    horizontal_floor: np.ndarray,
    reconstruction_entropy: np.ndarray,
    *,
    t0: int,
    num_steps: int,
) -> np.ndarray:
    denominator = int(num_steps) - 1 - int(t0)
    if denominator <= 0:
        raise ValueError("The fixed Horizontal scale requires t0 < num_steps - 1.")
    horizontal = (np.asarray(horizontal_floor, dtype=np.float64) - float(t0)) / float(denominator)
    entropy = np.asarray(reconstruction_entropy, dtype=np.float64)
    state = np.column_stack([horizontal, entropy])
    if not np.all(np.isfinite(state)):
        raise ValueError("The fixed physical state contains nonfinite values.")
    if np.any(horizontal < 0.0) or np.any(horizontal > 1.0):
        raise ValueError("Floored Horizontal predictions must map into [0, 1].")
    if np.any(entropy < 0.0) or np.any(entropy > 1.0):
        raise ValueError("Normalized reconstruction entropy must lie in [0, 1].")
    return state


def ordered_bandwidth_squared_grid(reference: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("bandwidth_squared_ref must be positive and finite.")
    rows: list[dict[str, Any]] = []
    bandwidths_squared: list[tuple[float, float]] = []
    for horizontal_exponent in EXPONENTS:
        for entropy_exponent in EXPONENTS:
            horizontal_bandwidth_squared = float(reference) * (2.0 ** horizontal_exponent)
            entropy_bandwidth_squared = float(reference) * (2.0 ** entropy_exponent)
            bandwidths_squared.append((horizontal_bandwidth_squared, entropy_bandwidth_squared))
            rows.append(
                {
                    "candidate_index": len(rows),
                    "horizontal_exponent": horizontal_exponent,
                    "entropy_exponent": entropy_exponent,
                    "horizontal_bandwidth_squared": horizontal_bandwidth_squared,
                    "entropy_bandwidth_squared": entropy_bandwidth_squared,
                }
            )
    return np.asarray(bandwidths_squared, dtype=np.float64), rows


def metrics(
    predicted: np.ndarray,
    *,
    target_star: np.ndarray,
    loss_matrix: np.ndarray,
    theta_grid: np.ndarray,
    c_mse: float,
) -> dict[str, float]:
    rows = np.arange(predicted.size)
    return {
        "stopping_coverage": float(np.mean(predicted >= target_star)),
        "actual_loss_success": float(np.mean(loss_matrix[rows, predicted] <= float(c_mse))),
        "mean_sampling_rate": float(np.mean(theta_grid[predicted])),
        "mean_excess_sampling_rate": float(
            np.mean(theta_grid[predicted] - theta_grid[target_star])
        ),
        "mean_predicted_idx": float(np.mean(predicted)),
    }


def run_coras_comparison(
    *,
    output: Path,
    command: str,
    config: dict[str, Any],
    calibration_indices: np.ndarray,
    test_indices: np.ndarray,
    calibration_state: np.ndarray,
    test_state: np.ndarray,
    calibration_target_star: np.ndarray,
    test_target_star: np.ndarray,
    calibration_horizontal: np.ndarray,
    test_horizontal: np.ndarray,
    test_loss: np.ndarray,
    theta: np.ndarray,
    c_mse: float,
    alpha: float,
    t0: int,
    bandwidths_squared: np.ndarray,
    candidate_rows: list[dict[str, Any]],
    row_batch_size: int,
    query_batch_size: int,
) -> dict[str, Any]:
    """Run CoRAS and its calibration-only bandwidth regression comparison."""
    write_json(output / "run_config.json", config)
    (output / "reproduce_command.txt").write_text(command + "\n", encoding="utf-8")

    precompute_started = time.perf_counter()
    precomputation = prepare_candidate_specific_bandwidth_precomputation(
        calibration_history=calibration_state,
        calibration_targets=calibration_target_star,
        calibration_horizontal_idx=calibration_horizontal,
        target_floor=int(t0),
        candidate_temperature_vectors=bandwidths_squared,
        row_batch_size=int(row_batch_size),
    )
    precompute_seconds = time.perf_counter() - precompute_started

    calibration_scores = (
        precomputation.calibration_residual[None, :]
        - precomputation.calibration_neighbor_mean
    )
    calibration_only_candidate_mse = np.mean(np.square(calibration_scores), axis=1)
    calibration_only_selected = int(np.argmin(calibration_only_candidate_mse))
    for candidate_index, row in enumerate(candidate_rows):
        row["calibration_loo_mse"] = float(calibration_only_candidate_mse[candidate_index])
        row["is_calibration_only_selected"] = int(candidate_index == calibration_only_selected)
    write_csv(output / "bandwidth_candidates.csv", candidate_rows)

    coras_started = time.perf_counter()
    coras = full_conformal_hv_predictions_candidate_specific(
        precomputation=precomputation,
        query_history=test_state,
        query_horizontal_idx=test_horizontal,
        alpha=float(alpha),
        num_steps=theta.size,
        support_min_step=int(t0),
    )
    coras_seconds = time.perf_counter() - coras_started

    calibration_only_started = time.perf_counter()
    calibration_only = full_conformal_hv_predictions_vectorized(
        calibration_history=calibration_state,
        calibration_targets=calibration_target_star,
        calibration_horizontal_idx=calibration_horizontal,
        query_history=test_state,
        query_horizontal_idx=test_horizontal,
        alpha=float(alpha),
        num_steps=theta.size,
        support_min_step=int(t0),
        target_floor=int(t0),
        weight_config=VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=bandwidths_squared[calibration_only_selected],
        ),
        query_batch_size=int(query_batch_size),
    )
    calibration_only_seconds = time.perf_counter() - calibration_only_started

    coras_output = dict(coras)
    coras_output["selected_bandwidth_squared"] = coras_output.pop("selected_temperature_vector")
    coras_output["candidate_bandwidths_squared"] = coras_output.pop("candidate_temperature_vectors")
    coras_output["bandwidth_selection_mode"] = np.asarray("candidate_specific_full_conformal")
    np.savez_compressed(
        output / "coras_predictions.npz",
        **coras_output,
        calibration_indices=calibration_indices,
        test_indices=test_indices,
        target_star_test=test_target_star,
    )
    np.savez_compressed(
        output / "calibration_only_predictions.npz",
        **calibration_only,
        calibration_indices=calibration_indices,
        test_indices=test_indices,
        target_star_test=test_target_star,
        selected_bandwidth_idx=np.asarray(calibration_only_selected, dtype=np.int32),
        selected_bandwidth_squared=bandwidths_squared[calibration_only_selected],
    )

    coras_predicted = np.asarray(coras["predicted_idx"], dtype=np.int32)
    calibration_only_predicted = np.asarray(calibration_only["predicted_idx"], dtype=np.int32)
    selected_indices = np.asarray(coras["selected_bandwidth_idx"], dtype=np.int32)
    counts = np.bincount(selected_indices.ravel(), minlength=bandwidths_squared.shape[0])
    frequency_rows = [
        {
            **candidate_rows[index],
            "coras_selection_count": int(count),
            "coras_selection_fraction": float(count / selected_indices.size),
        }
        for index, count in enumerate(counts)
        if count > 0
    ]
    write_csv(output / "coras_bandwidth_frequencies.csv", frequency_rows)

    summary = {
        "coras": metrics(
            coras_predicted,
            target_star=test_target_star,
            loss_matrix=test_loss,
            theta_grid=theta,
            c_mse=float(c_mse),
        ),
        "calibration_only": metrics(
            calibration_only_predicted,
            target_star=test_target_star,
            loss_matrix=test_loss,
            theta_grid=theta,
            c_mse=float(c_mse),
        ),
        "comparison": {
            "prediction_disagreement_rate": float(np.mean(coras_predicted != calibration_only_predicted)),
            "mean_coras_minus_calibration_only_idx": float(
                np.mean(coras_predicted - calibration_only_predicted)
            ),
            "coras_unique_bandwidth_pairs": int(np.unique(selected_indices).size),
            "test_rows_with_candidate_varying_bandwidth": float(
                np.mean(np.any(selected_indices != selected_indices[:, :1], axis=1))
            ),
            "coras_candidate_positions_different_from_calibration_only_bandwidth": float(
                np.mean(selected_indices != calibration_only_selected)
            ),
        },
        "calibration_only_selection": {
            "candidate_index": calibration_only_selected,
            "bandwidth_squared": bandwidths_squared[calibration_only_selected].tolist(),
            "calibration_loo_mse": float(
                calibration_only_candidate_mse[calibration_only_selected]
            ),
        },
        "timing_seconds": {
            "shared_calibration_precomputation": precompute_seconds,
            "coras_online_prediction": coras_seconds,
            "calibration_only_prediction": calibration_only_seconds,
            "total": precompute_seconds + coras_seconds + calibration_only_seconds,
        },
    }
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    if args.calibration_n <= 1 or args.test_n <= 0:
        raise ValueError("calibration_n must exceed one and test_n must be positive.")
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    cache = args.cache_dir.expanduser().resolve()
    horizontal_dir = args.horizontal_dir.expanduser().resolve()
    arrays = load_cache_arrays(cache)
    theta = np.asarray(arrays["theta_grid"], dtype=np.float64)
    loss = np.asarray(arrays["loss_mse"], dtype=np.float64)
    manifest = list(arrays["manifest_rows"])
    calibration_all, test_all = resolve_fashion_evaluation_split(manifest)
    if args.calibration_n > calibration_all.size or args.test_n > test_all.size:
        raise ValueError("Requested smoke sizes exceed the available split sizes.")
    calibration_idx = calibration_all[: int(args.calibration_n)]
    test_idx = test_all[: int(args.test_n)]

    horizontal_metadata = json.loads((horizontal_dir / "metadata.json").read_text(encoding="utf-8"))
    if int(horizontal_metadata["t0"]) != int(args.t0) or float(horizontal_metadata["c_mse"]) != float(args.c_mse):
        raise ValueError("Horizontal artifact t0/c_mse does not match the requested experiment.")
    source_manifest = read_csv(Path(horizontal_metadata["cache_dir"]).expanduser().resolve() / "manifest.csv")
    split_manifest = read_csv(cache / "manifest.csv")
    if len(source_manifest) != len(split_manifest):
        raise ValueError("Horizontal source and split manifests have different lengths.")
    for row_index, (source_row, split_row) in enumerate(zip(source_manifest, split_manifest, strict=True)):
        source_identity = {key: value for key, value in source_row.items() if key != "split_role"}
        split_identity = {key: value for key, value in split_row.items() if key != "split_role"}
        if source_identity != split_identity:
            raise ValueError(f"Horizontal/cache row alignment mismatch at row {row_index}.")

    horizontal_floor = np.load(horizontal_dir / "horizontal_idx_floor.npy").astype(np.int32)
    fit_success = np.load(horizontal_dir / "fit_success.npy").astype(bool)
    if horizontal_floor.shape != (len(manifest),) or fit_success.shape != horizontal_floor.shape:
        raise ValueError("Horizontal arrays do not align with the cache manifest.")
    if not np.all(fit_success[np.concatenate([calibration_idx, test_idx])]):
        raise ValueError("The selected smoke rows contain failed Horizontal fits.")
    feature_names = list(arrays["feature_names"])
    entropy_index = feature_names.index("entropy_16bin")
    reconstruction_entropy = np.asarray(
        arrays["recon_features"],
        dtype=np.float64,
    )[:, int(args.t0), entropy_index]
    state = fixed_physical_state(
        horizontal_floor,
        reconstruction_entropy,
        t0=int(args.t0),
        num_steps=theta.size,
    )
    target = oracle_indices(loss, float(args.c_mse))
    target_star = np.maximum(target, int(args.t0)).astype(np.int32)
    bandwidths_squared, candidate_rows = ordered_bandwidth_squared_grid(
        float(args.bandwidth_squared_ref)
    )

    command = shlex.join([sys.executable, *sys.argv])
    config = {
        "command": command,
        "cache_dir": str(cache),
        "horizontal_dir": str(horizontal_dir),
        "output_dir": str(output),
        "calibration_n": int(calibration_idx.size),
        "test_n": int(test_idx.size),
        "calibration_subset": "first calibration_n rows in the fixed split",
        "test_subset": "first test_n rows in the fixed split",
        "split_policy": (
            "calibration = Fashion-MNIST train[50000:52000] + test[0:4000]; "
            "test = Fashion-MNIST test[4000:10000]"
        ),
        "c_mse": float(args.c_mse),
        "alpha": float(args.alpha),
        "t0": int(args.t0),
        "num_steps": int(theta.size),
        "state": [
            "(horizontal_idx_floor - t0) / (num_steps - 1 - t0)",
            "normalized reconstruction entropy_16bin at t0",
        ],
        "state_scaling": "prespecified physical scaling; no calibration/test moments",
        "kernel": "exp(-sum squared_coordinate_difference / bandwidth_squared_coordinate)",
        "bandwidth_squared_ref": float(args.bandwidth_squared_ref),
        "bandwidth_exponents": list(EXPONENTS),
        "bandwidth_grid_shape": [len(EXPONENTS), len(EXPONENTS)],
        "bandwidth_pair_count": int(bandwidths_squared.shape[0]),
        "tie_breaking": "first minimum in increasing horizontal exponent then increasing entropy exponent",
        "row_batch_size": int(args.row_batch_size),
        "query_batch_size_for_calibration_only": int(args.query_batch_size),
        "coras_method": "candidate-specific bandwidth selection for full conformal prediction (Appendix B.2)",
        "comparison_method": "calibration-only bandwidth selection (Appendix B.3)",
    }
    summary = run_coras_comparison(
        output=output,
        command=command,
        config=config,
        calibration_indices=calibration_idx,
        test_indices=test_idx,
        calibration_state=state[calibration_idx],
        test_state=state[test_idx],
        calibration_target_star=target_star[calibration_idx],
        test_target_star=target_star[test_idx],
        calibration_horizontal=horizontal_floor[calibration_idx],
        test_horizontal=horizontal_floor[test_idx],
        test_loss=loss[test_idx],
        theta=theta,
        c_mse=float(args.c_mse),
        alpha=float(args.alpha),
        t0=int(args.t0),
        bandwidths_squared=bandwidths_squared,
        candidate_rows=candidate_rows,
        row_batch_size=int(args.row_batch_size),
        query_batch_size=int(args.query_batch_size),
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

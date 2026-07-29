from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for path in (SRC_ROOT, SCRIPTS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_fashion_coras import (  # noqa: E402
    fixed_physical_state,
    oracle_indices,
    ordered_bandwidth_squared_grid,
    run_coras_comparison,
)
from hv_conformal import fit_horizontal_predictions  # noqa: E402
from trajectory_cache import load_cache_arrays  # noqa: E402


EXPECTED_THETA_COUNTS = np.asarray(
    [
        16, 20, 24, 28, 32, 36, 40, 45, 50, 55, 60, 65, 70, 75, 80,
        85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145,
        150, 155, 160, 165, 170, 175, 180, 185, 190, 195,
    ],
    dtype=np.int32,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CoRAS on the fixed M4Raw T101 experiment and save a calibration-only comparison."
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calibration-n", type=int, default=540)
    parser.add_argument("--test-n", type=int, default=1008)
    parser.add_argument("--c-mse", type=float, default=0.0015)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--t0", type=int, default=8)
    parser.add_argument("--bandwidth-squared-ref", type=float, default=0.0125)
    parser.add_argument("--row-batch-size", type=int, default=256)
    parser.add_argument("--query-batch-size", type=int, default=128)
    parser.add_argument("--qmax", type=int, default=5)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--expected-seed", type=int, default=20260723)
    return parser.parse_args()


def _horizontal_indices(fitted_residual: np.ndarray, *, c_mse: float, t0: int) -> np.ndarray:
    tail_after = np.cumsum(fitted_residual[:, ::-1], axis=1)[:, ::-1] - fitted_residual
    hits = tail_after[:, int(t0):] <= float(c_mse)
    found = np.any(hits, axis=1)
    result = int(t0) + np.argmax(hits, axis=1).astype(np.int32)
    result[~found] = fitted_residual.shape[1] - 1
    return result


def main() -> None:
    args = parse_args()
    if args.calibration_n <= 1 or args.test_n <= 0:
        raise ValueError("calibration-n must exceed one and test-n must be positive.")
    cache = args.cache_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    arrays = load_cache_arrays(cache)
    manifest = list(arrays["manifest_rows"])
    metadata = dict(arrays["metadata"])
    theta = np.asarray(arrays["theta_grid"], dtype=np.float64)
    theta_counts = np.load(cache / "theta_counts.npy").astype(np.int32)
    if not np.array_equal(theta_counts, EXPECTED_THETA_COUNTS):
        raise ValueError("The cache is not the prespecified T101 m38 physical grid.")
    if int(metadata.get("sample_seed", -1)) != int(args.expected_seed):
        raise ValueError(f"Expected sample seed {args.expected_seed}, got {metadata.get('sample_seed')}.")
    checkpoint_config = dict(metadata.get("checkpoint_config", {}))
    expected_split_slug = f"s72_c30_t56_seed{int(args.expected_seed)}"
    if (
        int(checkpoint_config.get("max_train_slices", -1)) != 1296
        or expected_split_slug not in str(metadata.get("manifest_dir", ""))
    ):
        raise ValueError("The cache is not from the fixed 72/30/56 study split.")

    calibration_all = np.asarray(
        [index for index, row in enumerate(manifest) if row["split_role"] == "calibration"],
        dtype=np.int32,
    )
    test_all = np.asarray(
        [index for index, row in enumerate(manifest) if row["split_role"] == "test"],
        dtype=np.int32,
    )
    calibration_studies = Counter(manifest[index]["study_id"] for index in calibration_all)
    test_studies = Counter(manifest[index]["study_id"] for index in test_all)
    if (
        calibration_all.size != 540
        or test_all.size != 1008
        or len(calibration_studies) != 30
        or len(test_studies) != 56
        or set(calibration_studies.values()) != {18}
        or set(test_studies.values()) != {18}
        or set(calibration_studies) & set(test_studies)
    ):
        raise ValueError("Expected the seed-20260723 study-disjoint 30/56 calibration/test split.")
    if args.calibration_n > calibration_all.size or args.test_n > test_all.size:
        raise ValueError("Requested smoke sizes exceed the fixed split sizes.")
    calibration_idx = calibration_all[: int(args.calibration_n)]
    test_idx = test_all[: int(args.test_n)]

    loss = np.asarray(arrays["loss_mse"], dtype=np.float64)
    target = oracle_indices(loss, float(args.c_mse))
    target_star = np.maximum(target, int(args.t0)).astype(np.int32)
    residual = np.asarray(arrays["horizontal_one_step_residual"], dtype=np.float64)
    if residual.shape != (len(manifest), theta.size):
        raise ValueError("The Horizontal residual cache does not align with the fixed split and m38 grid.")

    fit_kwargs = {
        "c_value": float(args.c_mse),
        "t0": int(args.t0),
        "num_steps_total": int(theta.size),
        "stop_min_step": int(args.t0),
        "qmax": int(args.qmax),
        "num_folds": int(args.num_folds),
    }
    calibration_fit = fit_horizontal_predictions(residual[calibration_all], **fit_kwargs)
    test_fit = fit_horizontal_predictions(residual[test_all], **fit_kwargs)
    for split_name, fit, expected_size in (
        ("calibration", calibration_fit, calibration_all.size),
        ("test", test_fit, test_all.size),
    ):
        if fit.residual_fitted_paths.shape != (expected_size, theta.size):
            raise ValueError(f"The {split_name} Horizontal fit has an unexpected shape.")
        if fit.fit_success.shape != (expected_size,) or not np.all(fit.fit_success):
            raise ValueError(f"The {split_name} Horizontal fit contains failed fits.")

    calibration_horizontal_all = np.asarray(calibration_fit.horizontal_idx, dtype=np.int32)
    test_horizontal_all = np.asarray(test_fit.horizontal_idx, dtype=np.int32)
    np.testing.assert_array_equal(
        calibration_horizontal_all,
        _horizontal_indices(
            calibration_fit.residual_fitted_paths,
            c_mse=float(args.c_mse),
            t0=int(args.t0),
        ),
    )
    np.testing.assert_array_equal(
        test_horizontal_all,
        _horizontal_indices(
            test_fit.residual_fitted_paths,
            c_mse=float(args.c_mse),
            t0=int(args.t0),
        ),
    )
    feature_names = list(arrays["feature_names"])
    entropy_index = feature_names.index("entropy_16bin")
    entropy = np.asarray(arrays["recon_features"], dtype=np.float64)[:, int(args.t0), entropy_index]
    calibration_state = fixed_physical_state(
        calibration_horizontal_all[: int(args.calibration_n)],
        entropy[calibration_idx],
        t0=int(args.t0),
        num_steps=theta.size,
    )
    test_state = fixed_physical_state(
        test_horizontal_all[: int(args.test_n)],
        entropy[test_idx],
        t0=int(args.t0),
        num_steps=theta.size,
    )
    bandwidths_squared, candidate_rows = ordered_bandwidth_squared_grid(
        float(args.bandwidth_squared_ref)
    )

    command = shlex.join([sys.executable, *sys.argv])
    config = {
        "command": command,
        "dataset": "M4Raw T101",
        "cache_dir": str(cache),
        "output_dir": str(output),
        "split": "study-disjoint 72/30/56 train/calibration/test studies",
        "split_seed": int(args.expected_seed),
        "available_calibration_n": int(calibration_all.size),
        "available_test_n": int(test_all.size),
        "calibration_n": int(calibration_idx.size),
        "test_n": int(test_idx.size),
        "subset_policy": "first calibration-n/test-n rows in the fixed split; smoke-only when smaller than full",
        "c_mse": float(args.c_mse),
        "alpha": float(args.alpha),
        "t0": int(args.t0),
        "num_steps": int(theta.size),
        "theta_counts": theta_counts.tolist(),
        "state": [
            "(horizontal_idx_floor - t0) / (num_steps - 1 - t0)",
            "normalized reconstruction entropy_16bin at t0",
        ],
        "state_scaling": "prespecified physical scaling; no calibration/test moments",
        "kernel": "exp(-sum squared_coordinate_difference / bandwidth_squared_coordinate)",
        "bandwidth_squared_ref": float(args.bandwidth_squared_ref),
        "bandwidth_exponents": list(range(-4, 5)),
        "bandwidth_grid_shape": [9, 9],
        "bandwidth_pair_count": int(bandwidths_squared.shape[0]),
        "tie_breaking": "first minimum in increasing horizontal exponent then increasing entropy exponent",
        "row_batch_size": int(args.row_batch_size),
        "query_batch_size_for_calibration_only": int(args.query_batch_size),
        "horizontal_fit": "computed directly from horizontal_one_step_residual.npy",
        "horizontal_qmax": int(args.qmax),
        "horizontal_num_folds": int(args.num_folds),
        "coras_method": "candidate-specific bandwidth selection for full conformal prediction (Appendix B.2)",
        "comparison_method": "calibration-only bandwidth selection (Appendix B.3)",
    }
    summary = run_coras_comparison(
        output=output,
        command=command,
        config=config,
        calibration_indices=calibration_idx,
        test_indices=test_idx,
        calibration_state=calibration_state,
        test_state=test_state,
        calibration_target_star=target_star[calibration_idx],
        test_target_star=target_star[test_idx],
        calibration_horizontal=calibration_horizontal_all[: int(args.calibration_n)],
        test_horizontal=test_horizontal_all[: int(args.test_n)],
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

from pathlib import Path
import inspect
import sys
from tempfile import TemporaryDirectory

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from hv_conformal import (
    VerticalWeightConfig,
    build_recency_coordinate_bandwidth,
    build_horizontal_cache_dataset,
    coordinate_temperature_from_bandwidth,
    fit_horizontal_predictions,
    fit_horizontal_predictions_from_cache,
    fit_monotone_polynomial,
    full_conformal_hv_predictions,
    full_conformal_hv_predictions_vectorized,
    hv_p_value_for_candidate,
    hv_scores_for_candidate,
    predict_log_path,
    resolve_hv_variant,
    select_coordinate_softmax_temperature,
    select_coordinate_softmax_temperature_by_loo_mse,
    select_block_softmax_temperature_by_loo_mse,
    select_scalar_softmax_temperature_by_loo_mse,
    select_softmax_temperature_candidates_by_loo_mse,
    standardize_vertical_history,
    vertical_weight_matrix,
)
from trajectory_cache import load_cache_arrays


def test_monotone_polynomial_fit_enforces_nonincreasing_path() -> None:
    observed_steps = np.array([1, 2, 3], dtype=np.int32)
    observed_values = np.array([0.0, 1.0, 2.0], dtype=np.float64)

    fit = fit_monotone_polynomial(
        observed_steps,
        observed_values,
        t0=3,
        num_steps=7,
        order=1,
    )
    predicted = predict_log_path(fit, num_steps=7, t0=3)

    assert fit.success
    assert not fit.used_unconstrained
    assert np.all(np.diff(predicted) <= 1e-8)


def test_horizontal_prediction_uses_extrapolated_tail_for_stop() -> None:
    residual_matrix = np.array(
        [
            [0.0, 0.8, 0.4, 0.2, 0.1, 0.05, 0.025],
            [0.0, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125],
        ],
        dtype=np.float64,
    )

    result = fit_horizontal_predictions(
        residual_matrix,
        c_value=0.12,
        t0=3,
        qmax=1,
        num_folds=3,
        eps=1e-12,
    )

    np.testing.assert_array_equal(result.observed_steps, np.array([1, 2, 3], dtype=np.int32))
    np.testing.assert_array_equal(result.horizontal_idx, np.array([4, 3], dtype=np.int32))
    np.testing.assert_array_equal(result.selected_order, np.array([1, 1], dtype=np.int32))
    assert np.all(result.fit_success)
    assert result.log_history.shape == (2, 3)
    assert result.residual_fitted_paths.shape == residual_matrix.shape


def test_horizontal_prediction_can_disable_t0_floor_for_screening() -> None:
    residual_matrix = np.array(
        [
            [0.0, 0.8, 0.4, 0.2, 0.1, 0.05, 0.025],
            [0.0, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125],
        ],
        dtype=np.float64,
    )

    floored = fit_horizontal_predictions(
        residual_matrix,
        c_value=0.4,
        t0=3,
        qmax=1,
        num_folds=3,
        eps=1e-12,
    )
    no_floor = fit_horizontal_predictions(
        residual_matrix,
        c_value=0.4,
        t0=3,
        stop_min_step=1,
        qmax=1,
        num_folds=3,
        eps=1e-12,
    )

    np.testing.assert_array_equal(floored.horizontal_idx, np.array([3, 3], dtype=np.int32))
    np.testing.assert_array_equal(no_floor.horizontal_idx, np.array([2, 1], dtype=np.int32))


def test_horizontal_prediction_accepts_prefix_residuals_with_full_step_count() -> None:
    residual_prefix = np.array(
        [
            [0.0, 0.8, 0.4, 0.2],
            [0.0, 0.4, 0.2, 0.1],
        ],
        dtype=np.float64,
    )

    result = fit_horizontal_predictions(
        residual_prefix,
        c_value=0.12,
        t0=3,
        num_steps_total=7,
        qmax=1,
        num_folds=3,
        eps=1e-12,
    )

    np.testing.assert_array_equal(result.observed_steps, np.array([1, 2, 3], dtype=np.int32))
    np.testing.assert_array_equal(result.horizontal_idx, np.array([4, 3], dtype=np.int32))
    assert result.log_history.shape == (2, 3)
    assert result.residual_fitted_paths.shape == (2, 7)


def test_horizontal_cache_dataset_validates_synthetic_cache_arrays() -> None:
    arrays = _synthetic_horizontal_cache_arrays()

    dataset, predictions = fit_horizontal_predictions_from_cache(
        arrays,
        c_value=0.12,
        t0=3,
        qmax=1,
        num_folds=3,
        eps=1e-12,
    )

    np.testing.assert_array_equal(dataset.calibration_idx, np.array([0, 1], dtype=np.int32))
    np.testing.assert_array_equal(dataset.test_idx, np.array([2, 3], dtype=np.int32))
    np.testing.assert_array_equal(dataset.oracle_idx, np.array([4, 3, 4, 3], dtype=np.int32))
    np.testing.assert_array_equal(predictions.horizontal_idx, np.array([4, 3, 4, 3], dtype=np.int32))


def test_trajectory_cache_loads_horizontal_residual_arrays() -> None:
    arrays = _synthetic_horizontal_cache_arrays()

    with TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        np.save(cache_dir / "theta_grid.npy", arrays["theta_grid"])
        np.save(cache_dir / "loss_l1.npy", arrays["loss_l1"])
        np.save(cache_dir / "loss_mse.npy", arrays["loss_l1"])
        np.save(cache_dir / "loss_weighted.npy", arrays["loss_l1"])
        np.save(
            cache_dir / "horizontal_one_step_residual.npy",
            arrays["horizontal_one_step_residual"],
        )
        (cache_dir / "metadata.json").write_text("{}", encoding="utf-8")
        (cache_dir / "manifest.csv").write_text(
            "image_id,split_role\n"
            "0,calibration\n"
            "1,calibration\n"
            "2,test\n"
            "3,test\n",
            encoding="utf-8",
        )

        loaded = load_cache_arrays(cache_dir)

    assert "horizontal_one_step_residual" in loaded
    dataset = build_horizontal_cache_dataset(loaded, c_value=0.12)
    np.testing.assert_allclose(
        dataset.one_step_residuals,
        arrays["horizontal_one_step_residual"],
    )
    np.testing.assert_array_equal(dataset.test_idx, np.array([2, 3], dtype=np.int32))


def test_vertical_scalar_softmax_weights_are_leave_one_out() -> None:
    histories = np.array([[0.0], [1.0], [3.0]], dtype=np.float64)

    weights = vertical_weight_matrix(
        histories,
        config=VerticalWeightConfig(mode="scalar_softmax", temperature=2.0),
    )

    assert weights.shape == (3, 3)
    np.testing.assert_allclose(np.diag(weights), np.zeros(3))
    np.testing.assert_allclose(np.sum(weights, axis=1), np.ones(3))
    expected_row0 = np.exp(np.array([-np.inf, -0.5, -4.5]))
    expected_row0 = expected_row0 / np.sum(expected_row0)
    np.testing.assert_allclose(weights[0], expected_row0)


def test_scalar_loo_mse_selector_matches_brute_force_formula() -> None:
    histories = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
    targets = np.array([0, 2, 5, 6], dtype=np.int32)
    horizontal = np.array([1, 2, 3, 4], dtype=np.int32)
    target_floor = 2
    tau = 1.3

    result = select_scalar_softmax_temperature_by_loo_mse(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        target_floor=target_floor,
        tau_ref=tau,
        exponent_min=0,
        exponent_max=0,
        max_grid_expansions=0,
        row_batch_size=2,
    )

    floored_targets = np.maximum(targets, target_floor).astype(np.float64)
    residual = floored_targets - horizontal
    brute_prediction = np.empty(histories.shape[0], dtype=np.float64)
    for row in range(histories.shape[0]):
        squared_distance = np.sum(np.square(histories[row] - histories), axis=1)
        weights = np.exp(-squared_distance / tau)
        weights[row] = 0.0
        weights /= np.sum(weights)
        brute_prediction[row] = horizontal[row] + weights @ residual
    brute_mse = np.mean(np.square(floored_targets - brute_prediction))

    np.testing.assert_allclose(result.loo_hv_prediction, brute_prediction, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(result.mean_squared_error, brute_mse, rtol=1e-14, atol=1e-14)


def test_scalar_loo_mse_selector_removes_self_weight() -> None:
    result = select_scalar_softmax_temperature_by_loo_mse(
        calibration_history=np.array([[0.0], [10.0]], dtype=np.float64),
        calibration_targets=np.array([2, 8], dtype=np.int32),
        calibration_horizontal_idx=np.array([1, 4], dtype=np.int32),
        target_floor=1,
        tau_ref=0.5,
        exponent_min=0,
        exponent_max=0,
        max_grid_expansions=0,
        row_batch_size=1,
    )

    np.testing.assert_array_equal(result.loo_hv_prediction, np.array([5.0, 5.0]))
    assert result.candidate_rows[0]["max_self_weight"] == 0.0


def test_scalar_loo_mse_selector_floor_matches_prefloored_targets() -> None:
    rng = np.random.default_rng(20260718)
    histories = rng.normal(size=(8, 3))
    targets = np.array([1, 2, 3, 4, 5, 6, 2, 7], dtype=np.int32)
    horizontal = np.array([4, 4, 4, 4, 5, 5, 4, 6], dtype=np.int32)
    common = {
        "calibration_history": histories,
        "calibration_horizontal_idx": horizontal,
        "target_floor": 4,
        "tau_ref": 0.8,
        "exponent_min": -2,
        "exponent_max": 2,
        "max_grid_expansions": 2,
        "row_batch_size": 3,
    }
    raw = select_scalar_softmax_temperature_by_loo_mse(calibration_targets=targets, **common)
    floored = select_scalar_softmax_temperature_by_loo_mse(
        calibration_targets=np.maximum(targets, 4),
        **common,
    )

    assert raw.temperature == floored.temperature
    np.testing.assert_array_equal(raw.candidate_temperatures, floored.candidate_temperatures)
    np.testing.assert_array_equal(raw.candidate_mean_squared_errors, floored.candidate_mean_squared_errors)
    np.testing.assert_array_equal(raw.loo_hv_prediction, floored.loo_hv_prediction)


def test_scalar_loo_mse_selector_selects_candidate_mse_minimum() -> None:
    histories = np.array([[0.0], [0.1], [0.3], [2.0], [2.2], [3.0]], dtype=np.float64)
    targets = np.array([2, 2, 3, 6, 5, 7], dtype=np.int32)
    horizontal = np.array([2, 2, 2, 4, 5, 5], dtype=np.int32)
    result = select_scalar_softmax_temperature_by_loo_mse(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        target_floor=1,
        tau_ref=0.5,
        exponent_min=-3,
        exponent_max=3,
        max_grid_expansions=4,
        row_batch_size=2,
    )

    assert result.mean_squared_error == np.min(result.candidate_mean_squared_errors)
    assert result.temperature == result.candidate_temperatures[np.argmin(result.candidate_mean_squared_errors)]
    assert sum(int(row["is_selected"]) for row in result.candidate_rows) == 1


def test_scalar_loo_mse_selector_breaks_mse_ties_deterministically() -> None:
    result = select_scalar_softmax_temperature_by_loo_mse(
        calibration_history=np.zeros((4, 1), dtype=np.float64),
        calibration_targets=np.array([2, 3, 4, 5], dtype=np.int32),
        calibration_horizontal_idx=np.array([2, 2, 3, 4], dtype=np.int32),
        target_floor=1,
        tau_ref=0.75,
        exponent_min=-2,
        exponent_max=2,
        max_grid_expansions=3,
        row_batch_size=2,
    )

    assert result.temperature == 0.75
    assert result.grid_stop_reason == "selected_interior"


def test_scalar_loo_mse_selector_default_grid_is_point_two_times_powers_of_two() -> None:
    result = select_scalar_softmax_temperature_by_loo_mse(
        calibration_history=np.zeros((4, 1), dtype=np.float64),
        calibration_targets=np.array([2, 3, 4, 5], dtype=np.int32),
        calibration_horizontal_idx=np.array([2, 2, 3, 4], dtype=np.int32),
        target_floor=1,
        max_grid_expansions=0,
    )

    np.testing.assert_allclose(
        result.candidate_temperatures,
        0.2 * np.power(2.0, np.arange(-6, 7)),
    )
    assert result.temperature == 0.2


def test_scalar_loo_mse_selector_has_no_query_or_test_inputs() -> None:
    parameter_names = inspect.signature(select_scalar_softmax_temperature_by_loo_mse).parameters
    assert not any("query" in name or "test" in name for name in parameter_names)


def test_shared_loo_mse_selector_matches_coordinate_brute_force_formula() -> None:
    histories = np.array([[0.0, 0.0], [1.0, 0.5], [0.2, 2.0], [2.0, 2.5]])
    targets = np.array([1, 3, 5, 7], dtype=np.int32)
    horizontal = np.array([2, 2, 4, 5], dtype=np.int32)
    temperature = np.array([0.6, 1.8], dtype=np.float64)
    result = select_softmax_temperature_candidates_by_loo_mse(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        target_floor=2,
        candidate_temperature_vectors=temperature[None, :],
        row_batch_size=2,
    )

    floored_targets = np.maximum(targets, 2).astype(np.float64)
    residual = floored_targets - horizontal
    brute_prediction = np.empty(histories.shape[0], dtype=np.float64)
    for row in range(histories.shape[0]):
        log_weights = -np.sum(np.square(histories[row] - histories) / temperature, axis=1)
        log_weights[row] = -np.inf
        weights = np.exp(log_weights - np.max(log_weights))
        weights /= np.sum(weights)
        brute_prediction[row] = horizontal[row] + weights @ residual

    np.testing.assert_allclose(result.loo_hv_prediction, brute_prediction, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        result.mean_squared_error,
        np.mean(np.square(floored_targets - brute_prediction)),
        rtol=1e-14,
        atol=1e-14,
    )
    assert result.candidate_rows[0]["max_self_weight"] == 0.0


def test_coordinate_loo_mse_selector_builds_recency_plus_independent_feature_grid() -> None:
    histories = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.2, 0.1, -0.5],
            [0.5, 0.4, 0.0],
            [1.0, 0.8, 0.5],
            [1.4, 1.1, 1.0],
            [1.8, 1.5, 1.5],
        ],
        dtype=np.float64,
    )
    result = select_coordinate_softmax_temperature_by_loo_mse(
        calibration_history=histories,
        calibration_targets=np.array([2, 2, 3, 5, 6, 7], dtype=np.int32),
        calibration_horizontal_idx=np.array([2, 2, 2, 4, 5, 5], dtype=np.int32),
        target_floor=1,
        residual_history_dimension=2,
        tau_ref=0.2,
        feature_temperature_exponents=(-1, 0, 1),
        m_grid_radius=1,
        lambda_grid_size=1,
        row_batch_size=2,
    )

    assert result.candidate_temperature_vectors.shape == (18, 3)
    assert {float(row["feature1_tau"]) for row in result.candidate_rows} == {0.1, 0.2, 0.4}
    assert result.mean_squared_error == np.min(result.candidate_mean_squared_errors)
    assert sum(int(row["is_selected"]) for row in result.candidate_rows) == 1
    assert all(int(row["residual_history_dimension"]) == 2 for row in result.candidate_rows)


def test_block_loo_mse_selector_shares_H_temperature_and_separates_feature() -> None:
    histories = np.array(
        [
            [0.0, 0.1, -1.0],
            [0.2, 0.3, -0.5],
            [0.5, 0.6, 0.0],
            [0.9, 1.0, 0.5],
            [1.2, 1.4, 1.0],
        ],
        dtype=np.float64,
    )
    result = select_block_softmax_temperature_by_loo_mse(
        calibration_history=histories,
        calibration_targets=np.array([2, 3, 4, 5, 6], dtype=np.int32),
        calibration_horizontal_idx=np.array([2, 2, 3, 4, 5], dtype=np.int32),
        target_floor=2,
        residual_history_dimension=2,
        tau_ref=0.2,
        history_temperature_exponents=(-1, 0),
        feature_temperature_exponents=(0, 1),
        row_batch_size=2,
    )

    assert result.candidate_temperature_vectors.shape == (4, 3)
    np.testing.assert_array_equal(
        result.candidate_temperature_vectors[:, 0], result.candidate_temperature_vectors[:, 1]
    )
    assert {float(row["history_tau"]) for row in result.candidate_rows} == {0.1, 0.2}
    assert {float(row["feature_tau"]) for row in result.candidate_rows} == {0.2, 0.4}
    assert result.mean_squared_error == np.min(result.candidate_mean_squared_errors)


def test_block_loo_mse_selector_supports_horizontal_prediction_plus_entropy() -> None:
    features = np.array(
        [[-1.0, -0.8], [-0.5, -0.1], [0.0, 0.4], [0.5, 0.9], [1.0, 1.2]],
        dtype=np.float64,
    )
    result = select_block_softmax_temperature_by_loo_mse(
        calibration_history=features,
        calibration_targets=np.array([2, 3, 4, 5, 6], dtype=np.int32),
        calibration_horizontal_idx=np.array([2, 2, 3, 4, 5], dtype=np.int32),
        target_floor=2,
        residual_history_dimension=1,
        tau_ref=0.2,
        history_temperature_exponents=(-1, 0),
        feature_temperature_exponents=(0, 1),
        row_batch_size=2,
    )

    assert result.candidate_temperature_vectors.shape == (4, 2)
    assert {float(row["history_tau"]) for row in result.candidate_rows} == {0.1, 0.2}
    assert {float(row["feature_tau"]) for row in result.candidate_rows} == {0.2, 0.4}
    assert result.mean_squared_error == np.min(result.candidate_mean_squared_errors)


def test_coordinate_loo_mse_selector_floor_matches_prefloored_targets() -> None:
    rng = np.random.default_rng(20260718)
    histories = rng.normal(size=(8, 3))
    targets = np.array([1, 2, 3, 4, 5, 6, 2, 7], dtype=np.int32)
    common = {
        "calibration_history": histories,
        "calibration_horizontal_idx": np.array([4, 4, 4, 4, 5, 5, 4, 6], dtype=np.int32),
        "target_floor": 4,
        "residual_history_dimension": 2,
        "tau_ref": 0.2,
        "feature_temperature_exponents": (-1, 0, 1),
        "m_grid_radius": 0,
        "lambda_grid_size": 0,
        "row_batch_size": 3,
    }
    raw = select_coordinate_softmax_temperature_by_loo_mse(calibration_targets=targets, **common)
    floored = select_coordinate_softmax_temperature_by_loo_mse(
        calibration_targets=np.maximum(targets, 4),
        **common,
    )

    np.testing.assert_array_equal(raw.temperature_vector, floored.temperature_vector)
    np.testing.assert_array_equal(raw.candidate_mean_squared_errors, floored.candidate_mean_squared_errors)
    np.testing.assert_array_equal(raw.loo_hv_prediction, floored.loo_hv_prediction)


def test_coordinate_loo_mse_selector_has_no_query_or_test_inputs() -> None:
    parameter_names = inspect.signature(select_coordinate_softmax_temperature_by_loo_mse).parameters
    assert not any("query" in name or "test" in name for name in parameter_names)


def test_coordinate_temperature_matches_gaussian_bandwidth_kernel() -> None:
    histories = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.2],
            [2.0, 1.5, 0.8],
        ],
        dtype=np.float64,
    )
    bandwidth = np.array([2.0, 1.0, 0.5], dtype=np.float64)
    temperature = coordinate_temperature_from_bandwidth(bandwidth)
    weights = vertical_weight_matrix(
        histories,
        config=VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=temperature,
        ),
    )

    diffs = histories[:, None, :] - histories[None, :, :]
    expected_log = -0.5 * np.sum(np.square(diffs / bandwidth[None, None, :]), axis=2)
    np.fill_diagonal(expected_log, -np.inf)
    expected_log -= np.max(expected_log, axis=1, keepdims=True)
    expected = np.exp(expected_log)
    expected /= np.sum(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(weights, expected)


def test_recency_coordinate_temperature_is_monotone_from_oldest_to_newest() -> None:
    bandwidth = build_recency_coordinate_bandwidth(
        5,
        a=1.5,
        lambda_value=0.2,
    )
    temperature = coordinate_temperature_from_bandwidth(bandwidth)

    assert np.all(np.diff(bandwidth) < 0.0)
    assert np.all(np.diff(temperature) < 0.0)

    isotropic = build_recency_coordinate_bandwidth(5, a=1.5, lambda_value=0.0)
    np.testing.assert_allclose(isotropic, np.full(5, 1.5))


def test_raw_temperature_matches_standardized_history_weights() -> None:
    histories = np.array(
        [
            [10.0, 100.0],
            [12.0, 104.0],
            [16.0, 112.0],
            [20.0, 120.0],
        ],
        dtype=np.float64,
    )
    standardized, _, history_std = standardize_vertical_history(histories)
    bandwidth = np.array([1.2, 0.7], dtype=np.float64)
    standardized_temperature = coordinate_temperature_from_bandwidth(bandwidth)
    raw_temperature = coordinate_temperature_from_bandwidth(
        bandwidth,
        coordinate_scale=history_std,
    )

    standardized_weights = vertical_weight_matrix(
        standardized,
        config=VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=standardized_temperature,
        ),
    )
    raw_weights = vertical_weight_matrix(
        histories,
        config=VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=raw_temperature,
        ),
    )
    np.testing.assert_allclose(raw_weights, standardized_weights)


def test_hv_floor_and_no_floor_variants_remain_distinct() -> None:
    floor = resolve_hv_variant("floor", t0=5)
    no_floor = resolve_hv_variant("no-floor", t0=5)

    assert floor.horizontal_stop_min_step == 5
    assert floor.support_min_step == 5
    assert floor.target_floor == 5
    assert no_floor.horizontal_stop_min_step == 1
    assert no_floor.support_min_step == 1
    assert no_floor.target_floor == 1
    assert no_floor.physical_floor == 5


def test_coordinate_temperature_selection_returns_usable_vertical_config() -> None:
    histories = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.1, 0.2],
            [0.2, 0.2, 0.4],
            [1.8, 1.9, 2.0],
            [2.0, 2.1, 2.2],
            [2.2, 2.3, 2.5],
        ],
        dtype=np.float64,
    )
    targets = np.array([2, 2, 3, 5, 5, 6], dtype=np.int32)
    horizontal = np.array([2, 2, 2, 4, 4, 5], dtype=np.int32)

    result = select_coordinate_softmax_temperature(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        alpha=0.2,
        num_steps=8,
        support_min_step=1,
        target_floor=1,
        m_grid_radius=1,
        lambda_grid_size=2,
    )
    weights = vertical_weight_matrix(
        histories,
        config=VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=result.temperature_vector,
        ),
    )

    assert result.temperature_vector.shape == (3,)
    assert result.bandwidth_vector.shape == (3,)
    assert np.all(np.diff(result.standardized_temperature_vector) <= 1e-12)
    assert len(result.candidate_rows) == 9
    assert result.loo_hv_prediction.shape == (6,)
    assert result.loo_upper_prediction.shape == (6,)
    np.testing.assert_allclose(np.diag(weights), np.zeros(6))
    np.testing.assert_allclose(np.sum(weights, axis=1), np.ones(6))


def test_raw_coordinate_lambda_zero_is_scalar_softmax() -> None:
    histories = np.array(
        [
            [0.0, 0.2, 0.4],
            [0.1, 0.3, 0.8],
            [0.5, 0.7, 1.2],
            [1.0, 1.3, 1.8],
        ],
        dtype=np.float64,
    )
    bandwidth = build_recency_coordinate_bandwidth(3, a=0.8, lambda_value=0.0)
    temperature = coordinate_temperature_from_bandwidth(bandwidth)
    coordinate_weights = vertical_weight_matrix(
        histories,
        config=VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=temperature,
        ),
    )
    scalar_weights = vertical_weight_matrix(
        histories,
        config=VerticalWeightConfig(
            mode="scalar_softmax",
            temperature=float(temperature[0]),
        ),
    )

    np.testing.assert_allclose(coordinate_weights, scalar_weights)


def test_raw_coordinate_temperature_selection_skips_standardization() -> None:
    histories = np.array(
        [
            [0.0, 0.0],
            [0.1, 1.0],
            [0.2, 2.0],
            [1.0, 10.0],
            [1.1, 11.0],
            [1.2, 12.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([2, 2, 3, 5, 5, 6], dtype=np.int32)
    horizontal = np.array([2, 2, 2, 4, 4, 5], dtype=np.int32)

    result = select_coordinate_softmax_temperature(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        alpha=0.2,
        num_steps=8,
        support_min_step=1,
        target_floor=1,
        m_grid_radius=0,
        lambda_grid_size=0,
    )

    assert result.history_scaling == "raw"
    np.testing.assert_allclose(result.history_mean, np.zeros(2))
    np.testing.assert_allclose(result.history_std, np.ones(2))
    np.testing.assert_allclose(
        result.temperature_vector,
        result.standardized_temperature_vector,
    )


def test_coordinate_temperature_selection_can_use_min_ess_rule() -> None:
    histories = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [0.2, 0.4],
            [1.0, 1.2],
            [1.1, 1.4],
            [1.2, 1.6],
        ],
        dtype=np.float64,
    )
    targets = np.array([2, 2, 3, 5, 5, 6], dtype=np.int32)
    horizontal = np.array([2, 2, 2, 4, 4, 5], dtype=np.int32)

    result = select_coordinate_softmax_temperature(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        alpha=0.2,
        num_steps=8,
        support_min_step=1,
        target_floor=1,
        m_grid_radius=2,
        lambda_grid_size=2,
        selection_mode="ess_min",
        ess_min_threshold=2.0,
    )

    assert result.min_ess >= 2.0
    selected_rows = [row for row in result.candidate_rows if int(row["is_selected"]) == 1]
    assert len(selected_rows) == 1
    assert float(selected_rows[0]["min_ess"]) >= 2.0


def test_coordinate_temperature_selection_can_use_median_ess_rule() -> None:
    histories = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [0.2, 0.4],
            [1.0, 1.2],
            [1.1, 1.4],
            [1.2, 1.6],
        ],
        dtype=np.float64,
    )
    targets = np.array([2, 2, 3, 5, 5, 6], dtype=np.int32)
    horizontal = np.array([2, 2, 2, 4, 4, 5], dtype=np.int32)

    result = select_coordinate_softmax_temperature(
        calibration_history=histories,
        calibration_targets=targets,
        calibration_horizontal_idx=horizontal,
        alpha=0.2,
        num_steps=8,
        support_min_step=1,
        target_floor=1,
        m_grid_radius=2,
        lambda_grid_size=2,
        selection_mode="ess_median",
        ess_min_threshold=3.0,
    )

    assert result.median_ess >= 3.0
    selected_rows = [row for row in result.candidate_rows if int(row["is_selected"]) == 1]
    assert len(selected_rows) == 1
    assert float(selected_rows[0]["median_ess"]) >= 3.0


def test_full_conformal_hv_predictions_exposes_weight_modes() -> None:
    calibration_history = np.array([[0.0], [0.2], [2.0], [2.2]], dtype=np.float64)
    calibration_targets = np.array([2, 2, 5, 5], dtype=np.int32)
    calibration_horizontal = np.array([2, 2, 3, 3], dtype=np.int32)
    query_history = np.array([[0.1], [2.1]], dtype=np.float64)
    query_horizontal = np.array([2, 3], dtype=np.int32)

    outputs = full_conformal_hv_predictions(
        calibration_history=calibration_history,
        calibration_targets=calibration_targets,
        calibration_horizontal_idx=calibration_horizontal,
        query_history=query_history,
        query_horizontal_idx=query_horizontal,
        alpha=0.2,
        num_steps=7,
        support_min_step=1,
        target_floor=1,
        weight_config=VerticalWeightConfig(mode="coordinate_softmax", temperature_vector=np.array([1.0])),
    )

    assert outputs["predicted_idx"].shape == (2,)
    assert outputs["p_values"].shape == (2, 6)
    assert outputs["accepted_mask"].shape == (2, 6)
    assert outputs["set_size"].shape == (2,)
    assert np.all(outputs["predicted_idx"] >= 1)
    assert np.all(outputs["predicted_idx"] <= 6)


def test_binwise_hv_p_value_matches_hand_computed_bin() -> None:
    calibration_targets = np.ones(10, dtype=np.int32)
    horizontal = np.array([0, 5, 10, 15, 30, 35, 40, 45, 50, 55, 25], dtype=np.int32)
    weights = np.zeros((11, 11), dtype=np.float64)

    global_p = hv_p_value_for_candidate(
        candidate_idx=5,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal,
        weight_matrix=weights,
        target_floor=1,
        p_value_mode="global",
    )
    binwise_p = hv_p_value_for_candidate(
        candidate_idx=5,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal,
        weight_matrix=weights,
        target_floor=1,
        p_value_mode="binwise",
    )

    assert global_p == 5.0 / 11.0
    assert binwise_p == 0.5


def test_target_binwise_hv_p_value_uses_floor_target_bin() -> None:
    calibration_targets = np.array([1, 1, 5, 5, 5, 5, 5, 5, 5, 5], dtype=np.int32)
    horizontal = np.array([10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    weights = np.zeros((11, 11), dtype=np.float64)

    global_p = hv_p_value_for_candidate(
        candidate_idx=1,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal,
        weight_matrix=weights,
        target_floor=1,
        p_value_mode="global",
    )
    target_binwise_p = hv_p_value_for_candidate(
        candidate_idx=1,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal,
        weight_matrix=weights,
        target_floor=1,
        p_value_mode="target_binwise",
    )

    assert global_p == 9.0 / 11.0
    assert target_binwise_p == 1.0 / 3.0


def test_target_binwise_hv_p_value_can_use_coarse_above_floor_bins() -> None:
    calibration_targets = np.array([1, 1, 2, 2, 5, 5, 8, 8, 9, 9], dtype=np.int32)
    horizontal = np.zeros(11, dtype=np.int32)
    weights = np.zeros((11, 11), dtype=np.float64)

    p_value = hv_p_value_for_candidate(
        candidate_idx=5,
        calibration_targets=calibration_targets,
        horizontal_idx=horizontal,
        weight_matrix=weights,
        target_floor=1,
        p_value_mode="target_binwise",
        target_bin_count=1,
    )

    assert p_value == 7.0 / 9.0


def test_vectorized_full_conformal_matches_reference_for_all_weight_variants() -> None:
    rng = np.random.default_rng(20260625)
    calibration_history = rng.normal(size=(9, 4))
    calibration_targets = rng.integers(1, 8, size=9, dtype=np.int32)
    calibration_horizontal = rng.integers(1, 7, size=9, dtype=np.int32)
    query_history = rng.normal(size=(7, 4))
    query_horizontal = rng.integers(1, 7, size=7, dtype=np.int32)
    configs = [
        VerticalWeightConfig(mode="scalar_softmax", temperature=0.8),
        VerticalWeightConfig(
            mode="coordinate_softmax",
            temperature_vector=np.array([1.4, 1.0, 0.7, 0.4], dtype=np.float64),
        ),
    ]

    for config in configs:
        for target_floor in (1, 4):
            for query_atom_mode in ("candidate", "one"):
                for p_value_mode in ("global", "binwise", "target_binwise"):
                    target_bin_counts = (None, 1, 2, 3) if p_value_mode == "target_binwise" else (None,)
                    for target_bin_count in target_bin_counts:
                        reference = full_conformal_hv_predictions(
                            calibration_history=calibration_history,
                            calibration_targets=calibration_targets,
                            calibration_horizontal_idx=calibration_horizontal,
                            query_history=query_history,
                            query_horizontal_idx=query_horizontal,
                            alpha=0.2,
                            num_steps=9,
                            support_min_step=1,
                            target_floor=target_floor,
                            weight_config=config,
                            query_atom_mode=query_atom_mode,
                            p_value_mode=p_value_mode,
                            target_bin_count=target_bin_count,
                        )
                        vectorized = full_conformal_hv_predictions_vectorized(
                            calibration_history=calibration_history,
                            calibration_targets=calibration_targets,
                            calibration_horizontal_idx=calibration_horizontal,
                            query_history=query_history,
                            query_horizontal_idx=query_horizontal,
                            alpha=0.2,
                            num_steps=9,
                            support_min_step=1,
                            target_floor=target_floor,
                            weight_config=config,
                            query_batch_size=3,
                            query_atom_mode=query_atom_mode,
                            p_value_mode=p_value_mode,
                            target_bin_count=target_bin_count,
                        )

                        np.testing.assert_array_equal(vectorized["support"], reference["support"])
                        np.testing.assert_allclose(vectorized["p_values"], reference["p_values"], atol=0.0, rtol=0.0)
                        np.testing.assert_array_equal(vectorized["accepted_mask"], reference["accepted_mask"])
                        np.testing.assert_array_equal(vectorized["set_size"], reference["set_size"])
                        np.testing.assert_array_equal(vectorized["predicted_idx"], reference["predicted_idx"])


def test_exact_candidate_specific_bandwidth_matches_direct_augmented_calculation() -> None:
    calibration_history = np.array(
        [[-1.0, 0.2], [-0.4, 0.8], [0.1, -0.3], [0.8, 0.5], [1.4, -0.7]],
        dtype=np.float64,
    )
    calibration_targets = np.array([2, 4, 3, 6, 5], dtype=np.int32)
    calibration_horizontal = np.array([2, 3, 4, 4, 5], dtype=np.int32)
    query_history = np.array([[0.35, 0.1], [-0.7, 0.6]], dtype=np.float64)
    query_horizontal = np.array([3, 2], dtype=np.int32)
    temperatures = np.array(
        [[0.25, 1.0], [0.5, 0.5], [1.5, 0.2], [2.0, 2.0]],
        dtype=np.float64,
    )

    outputs = full_conformal_hv_predictions_vectorized(
        calibration_history=calibration_history,
        calibration_targets=calibration_targets,
        calibration_horizontal_idx=calibration_horizontal,
        query_history=query_history,
        query_horizontal_idx=query_horizontal,
        alpha=0.2,
        num_steps=8,
        support_min_step=2,
        target_floor=2,
        candidate_temperature_vectors=temperatures,
        query_batch_size=2,
    )

    for query_idx in range(query_history.shape[0]):
        augmented_history = np.vstack([calibration_history, query_history[query_idx]])
        augmented_horizontal = np.concatenate(
            [calibration_horizontal, query_horizontal[query_idx : query_idx + 1]]
        )
        weight_matrices = [
            vertical_weight_matrix(
                augmented_history,
                config=VerticalWeightConfig(
                    mode="coordinate_softmax",
                    temperature_vector=temperature,
                ),
            )
            for temperature in temperatures
        ]
        for support_pos, candidate_idx in enumerate(outputs["support"]):
            objectives = np.asarray(
                [
                    np.mean(
                        np.square(
                            hv_scores_for_candidate(
                                candidate_idx=int(candidate_idx),
                                calibration_targets=calibration_targets,
                                horizontal_idx=augmented_horizontal,
                                weight_matrix=weights,
                                target_floor=2,
                            )
                        )
                    )
                    for weights in weight_matrices
                ]
            )
            selected = int(np.argmin(objectives))
            expected_p_value = hv_p_value_for_candidate(
                candidate_idx=int(candidate_idx),
                calibration_targets=calibration_targets,
                horizontal_idx=augmented_horizontal,
                weight_matrix=weight_matrices[selected],
                target_floor=2,
            )
            assert int(outputs["selected_bandwidth_idx"][query_idx, support_pos]) == selected
            np.testing.assert_allclose(
                outputs["selected_bandwidth_objective"][query_idx, support_pos],
                objectives[selected],
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                outputs["p_values"][query_idx, support_pos],
                expected_p_value,
                rtol=0.0,
                atol=0.0,
            )


def test_exact_candidate_specific_vectorized_matches_readable_reference() -> None:
    rng = np.random.default_rng(20260723)
    calibration_history = rng.normal(size=(7, 2))
    calibration_targets = rng.integers(2, 8, size=7, dtype=np.int32)
    calibration_horizontal = rng.integers(2, 7, size=7, dtype=np.int32)
    query_history = rng.normal(size=(4, 2))
    query_horizontal = rng.integers(2, 7, size=4, dtype=np.int32)
    temperatures = np.array([[0.2, 0.4], [0.4, 0.2], [0.8, 0.8]], dtype=np.float64)

    for p_value_mode in ("global", "binwise", "target_binwise"):
        reference = full_conformal_hv_predictions(
            calibration_history=calibration_history,
            calibration_targets=calibration_targets,
            calibration_horizontal_idx=calibration_horizontal,
            query_history=query_history,
            query_horizontal_idx=query_horizontal,
            alpha=0.2,
            num_steps=9,
            support_min_step=2,
            target_floor=2,
            candidate_temperature_vectors=temperatures,
            p_value_mode=p_value_mode,
            target_bin_count=2 if p_value_mode == "target_binwise" else None,
        )
        vectorized = full_conformal_hv_predictions_vectorized(
            calibration_history=calibration_history,
            calibration_targets=calibration_targets,
            calibration_horizontal_idx=calibration_horizontal,
            query_history=query_history,
            query_horizontal_idx=query_horizontal,
            alpha=0.2,
            num_steps=9,
            support_min_step=2,
            target_floor=2,
            candidate_temperature_vectors=temperatures,
            query_batch_size=3,
            p_value_mode=p_value_mode,
            target_bin_count=2 if p_value_mode == "target_binwise" else None,
        )

        for key in ("support", "accepted_mask", "set_size", "predicted_idx", "selected_bandwidth_idx"):
            np.testing.assert_array_equal(vectorized[key], reference[key])
        np.testing.assert_allclose(vectorized["p_values"], reference["p_values"], rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(
            vectorized["selected_temperature_vector"],
            reference["selected_temperature_vector"],
        )


def test_exact_candidate_specific_bandwidth_ties_use_prespecified_grid_order() -> None:
    temperatures = np.array([[0.5, 1.0], [0.5, 1.0]], dtype=np.float64)
    outputs = full_conformal_hv_predictions_vectorized(
        calibration_history=np.array([[0.0, 0.0], [0.5, 0.2], [1.0, 0.8]], dtype=np.float64),
        calibration_targets=np.array([2, 4, 5], dtype=np.int32),
        calibration_horizontal_idx=np.array([2, 3, 4], dtype=np.int32),
        query_history=np.array([[0.4, 0.3]], dtype=np.float64),
        query_horizontal_idx=np.array([3], dtype=np.int32),
        alpha=0.2,
        num_steps=7,
        support_min_step=2,
        target_floor=2,
        candidate_temperature_vectors=temperatures,
    )

    np.testing.assert_array_equal(
        outputs["selected_bandwidth_idx"],
        np.zeros((1, outputs["support"].size), dtype=np.int32),
    )


def test_vertical_floor_matches_prefloored_targets_for_calibration_and_tuning() -> None:
    rng = np.random.default_rng(20260718)
    histories = rng.normal(size=(12, 3))
    targets = np.array([1, 2, 3, 4, 5, 6, 2, 7, 3, 8, 4, 6], dtype=np.int32)
    target_floor = 4
    floored_targets = np.maximum(targets, target_floor)
    horizontal = rng.integers(target_floor, 8, size=12, dtype=np.int32)
    query_history = rng.normal(size=(5, 3))
    query_horizontal = rng.integers(target_floor, 8, size=5, dtype=np.int32)

    common_prediction_args = {
        "calibration_history": histories,
        "calibration_horizontal_idx": horizontal,
        "query_history": query_history,
        "query_horizontal_idx": query_horizontal,
        "alpha": 0.2,
        "num_steps": 10,
        "support_min_step": target_floor,
        "target_floor": target_floor,
        "weight_config": VerticalWeightConfig(mode="scalar_softmax", temperature=0.9),
        "query_batch_size": 2,
    }
    raw_target_outputs = full_conformal_hv_predictions_vectorized(
        calibration_targets=targets,
        **common_prediction_args,
    )
    floored_target_outputs = full_conformal_hv_predictions_vectorized(
        calibration_targets=floored_targets,
        **common_prediction_args,
    )
    for key in ("support", "p_values", "accepted_mask", "set_size", "predicted_idx"):
        np.testing.assert_array_equal(raw_target_outputs[key], floored_target_outputs[key])

    common_tuning_args = {
        "calibration_history": histories,
        "calibration_horizontal_idx": horizontal,
        "alpha": 0.2,
        "num_steps": 10,
        "support_min_step": target_floor,
        "target_floor": target_floor,
        "m_grid_radius": 1,
        "lambda_grid_size": 1,
    }
    raw_target_tuning = select_coordinate_softmax_temperature(
        calibration_targets=targets,
        **common_tuning_args,
    )
    floored_target_tuning = select_coordinate_softmax_temperature(
        calibration_targets=floored_targets,
        **common_tuning_args,
    )
    np.testing.assert_array_equal(raw_target_tuning.temperature_vector, floored_target_tuning.temperature_vector)
    np.testing.assert_array_equal(raw_target_tuning.loo_hv_prediction, floored_target_tuning.loo_hv_prediction)
    np.testing.assert_array_equal(raw_target_tuning.loo_upper_prediction, floored_target_tuning.loo_upper_prediction)


def test_vectorized_full_conformal_matches_reference_with_external_rank_values() -> None:
    rng = np.random.default_rng(20260709)
    calibration_history = rng.normal(size=(12, 5))
    calibration_targets = rng.integers(1, 9, size=12, dtype=np.int32)
    calibration_horizontal = rng.integers(1, 8, size=12, dtype=np.int32)
    query_history = rng.normal(size=(6, 5))
    query_horizontal = rng.integers(1, 8, size=6, dtype=np.int32)
    calibration_rank = rng.normal(size=12)
    query_rank = rng.normal(size=6)

    reference = full_conformal_hv_predictions(
        calibration_history=calibration_history,
        calibration_targets=calibration_targets,
        calibration_horizontal_idx=calibration_horizontal,
        query_history=query_history,
        query_horizontal_idx=query_horizontal,
        alpha=0.2,
        num_steps=10,
        support_min_step=1,
        target_floor=3,
        weight_config=VerticalWeightConfig(mode="scalar_softmax", temperature=0.9),
        p_value_mode="binwise",
        calibration_p_value_rank=calibration_rank,
        query_p_value_rank=query_rank,
    )
    vectorized = full_conformal_hv_predictions_vectorized(
        calibration_history=calibration_history,
        calibration_targets=calibration_targets,
        calibration_horizontal_idx=calibration_horizontal,
        query_history=query_history,
        query_horizontal_idx=query_horizontal,
        alpha=0.2,
        num_steps=10,
        support_min_step=1,
        target_floor=3,
        weight_config=VerticalWeightConfig(mode="scalar_softmax", temperature=0.9),
        query_batch_size=2,
        p_value_mode="binwise",
        calibration_p_value_rank=calibration_rank,
        query_p_value_rank=query_rank,
    )

    np.testing.assert_array_equal(vectorized["support"], reference["support"])
    np.testing.assert_allclose(vectorized["p_values"], reference["p_values"], atol=0.0, rtol=0.0)
    np.testing.assert_array_equal(vectorized["accepted_mask"], reference["accepted_mask"])
    np.testing.assert_array_equal(vectorized["set_size"], reference["set_size"])
    np.testing.assert_array_equal(vectorized["predicted_idx"], reference["predicted_idx"])


def _synthetic_horizontal_cache_arrays() -> dict[str, object]:
    residuals = np.array(
        [
            [0.0, 0.8, 0.4, 0.2, 0.1, 0.05, 0.025],
            [0.0, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125],
            [0.0, 0.8, 0.4, 0.2, 0.1, 0.05, 0.025],
            [0.0, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125],
        ],
        dtype=np.float64,
    )
    loss_l1 = np.array(
        [
            [0.5, 0.4, 0.3, 0.2, 0.08, 0.04, 0.03],
            [0.5, 0.4, 0.3, 0.10, 0.08, 0.04, 0.03],
            [0.5, 0.4, 0.3, 0.2, 0.08, 0.04, 0.03],
            [0.5, 0.4, 0.3, 0.10, 0.08, 0.04, 0.03],
        ],
        dtype=np.float64,
    )
    manifest_rows = [
        {"image_id": "0", "split_role": "calibration"},
        {"image_id": "1", "split_role": "calibration"},
        {"image_id": "2", "split_role": "test"},
        {"image_id": "3", "split_role": "test"},
    ]
    return {
        "theta_grid": np.linspace(0.1, 0.7, 7, dtype=np.float64),
        "loss_l1": loss_l1,
        "loss_mse": loss_l1,
        "horizontal_one_step_residual": residuals,
        "manifest_rows": manifest_rows,
    }

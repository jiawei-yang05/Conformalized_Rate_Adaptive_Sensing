from __future__ import annotations

import numpy as np

from scripts.run_fashion_coras import (
    fixed_physical_state,
    ordered_bandwidth_squared_grid,
    run_coras_comparison,
)
from trajectory_cache import (
    infer_source_index,
    infer_split_role,
    resolve_fashion_evaluation_split,
)


def test_fixed_physical_state_and_ordered_bandwidth_grid() -> None:
    state = fixed_physical_state(
        np.array([5, 18, 31], dtype=np.int32),
        np.array([0.2, 0.5, 0.9], dtype=np.float64),
        t0=5,
        num_steps=32,
    )
    bandwidths_squared, rows = ordered_bandwidth_squared_grid(0.0125)

    np.testing.assert_allclose(state[:, 0], np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(state[:, 1], np.array([0.2, 0.5, 0.9]))
    assert bandwidths_squared.shape == (81, 2)
    np.testing.assert_allclose(bandwidths_squared[0], np.array([0.00078125, 0.00078125]))
    np.testing.assert_allclose(bandwidths_squared[1], np.array([0.00078125, 0.0015625]))
    np.testing.assert_allclose(bandwidths_squared[9], np.array([0.0015625, 0.00078125]))
    np.testing.assert_allclose(bandwidths_squared[-1], np.array([0.2, 0.2]))
    assert rows[0]["candidate_index"] == 0
    assert rows[-1]["candidate_index"] == 80


def test_fashion_paper_split_uses_documented_source_ranges() -> None:
    manifest = (
        [
            {"source_split": "train", "source_index": str(source_index)}
            for source_index in range(50000, 52000)
        ]
        + [
            {"source_split": "test", "source_index": str(source_index)}
            for source_index in range(10000)
        ]
    )

    calibration, test = resolve_fashion_evaluation_split(manifest)

    np.testing.assert_array_equal(calibration[:2000], np.arange(2000))
    np.testing.assert_array_equal(calibration[2000:], np.arange(2000, 6000))
    np.testing.assert_array_equal(test, np.arange(6000, 12000))


def test_fashion_source_directories_map_to_final_split_roles() -> None:
    assert infer_source_index("fashion_train_source", 0) == ("train", 50000)
    assert infer_source_index("fashion_test_source", 3999) == ("test", 3999)
    assert infer_split_role("train", 50000) == "calibration"
    assert infer_split_role("test", 3999) == "calibration"
    assert infer_split_role("test", 4000) == "test"


def test_coras_runner_writes_public_output_names(tmp_path) -> None:
    summary = run_coras_comparison(
        output=tmp_path,
        command="smoke",
        config={"smoke": True},
        calibration_indices=np.arange(4, dtype=np.int32),
        test_indices=np.array([4], dtype=np.int32),
        calibration_state=np.array([[0.0, 0.1], [0.2, 0.3], [0.6, 0.7], [1.0, 0.9]]),
        test_state=np.array([[0.5, 0.5]]),
        calibration_target_star=np.array([1, 1, 2, 3], dtype=np.int32),
        test_target_star=np.array([2], dtype=np.int32),
        calibration_horizontal=np.array([1, 1, 2, 3], dtype=np.int32),
        test_horizontal=np.array([2], dtype=np.int32),
        test_loss=np.array([[0.2, 0.1, 0.01, 0.001]]),
        theta=np.array([0.25, 0.5, 0.75, 1.0]),
        c_mse=0.05,
        alpha=0.1,
        t0=1,
        bandwidths_squared=np.array([[0.1, 0.1], [1.0, 1.0]]),
        candidate_rows=[{"candidate_index": 0}, {"candidate_index": 1}],
        row_batch_size=4,
        query_batch_size=1,
    )

    assert {"coras", "calibration_only"} <= summary.keys()
    assert (tmp_path / "coras_predictions.npz").exists()
    assert (tmp_path / "calibration_only_predictions.npz").exists()
    with np.load(tmp_path / "coras_predictions.npz") as saved:
        assert str(saved["bandwidth_selection_mode"]) == "candidate_specific_full_conformal"
        assert "selected_bandwidth_squared" in saved.files

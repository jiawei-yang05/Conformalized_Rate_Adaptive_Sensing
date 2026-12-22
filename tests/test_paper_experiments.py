import numpy as np
import pytest

from coras import hv_band_energy, hv_self_imputed
from coras.fashion import split as fashion_split
from coras.paper import configuration, vertical_result
from coras.timing import configurations
from scripts.mri.fastmri.run_fastmri_paper import knee, split as fastmri_split
from scripts.mri.run_m4raw_paper import slice_split as m4raw_split


@pytest.mark.parametrize("name", ("fashion_main", "fashion_cal1000", "fashion_c002"))
def test_fashion_paper_splits_preserve_paired_test_rows(name):
    config = configuration(name)
    main = configuration("fashion_main")
    assert config["runs"] == main["runs"] and len(config["runs"]) == 50
    for pair in config["runs"]:
        cal, test, reference = fashion_split(
            pair["seed"], pair["test_seed"], config["calibration"], config["test"]
        )
        full_cal, full_test, _ = fashion_split(
            pair["seed"], pair["test_seed"], main["calibration"], main["test"]
        )
        assert len(np.unique(cal)) == config["calibration"]
        assert len(np.unique(test)) == 3000
        assert not np.intersect1d(reference, test).size
        np.testing.assert_array_equal(reference, full_cal)
        np.testing.assert_array_equal(cal, full_cal[:config["calibration"]])
        np.testing.assert_array_equal(test, full_test)


def test_timing_updates_calibration_decisions_for_candidate_labels():
    support = np.arange(3, 9)
    rows, query_time, mapping, groups = configurations(
        np.array([.4, .4, .4, .4]), np.array([.4]), np.array([4, 8, 8, 8]),
        np.arange(3, 7), support, 1,
    )
    # 增广组有五张图，允许一张达到目标。校准图像不计入自己的命中。
    np.testing.assert_array_equal(query_time, [6])
    np.testing.assert_array_equal(groups, [0])
    np.testing.assert_array_equal(rows[mapping[0], 0], [6, 6, 6, 6, 6, 6])
    np.testing.assert_array_equal(rows[mapping[0], 1], [3, 3, 4, 5, 6, 6])


def test_horizontal_forecasts_first_crossing_from_visible_bands():
    profiles = hv_band_energy.geometry(np.arange(32))["B"]
    stages = hv_band_energy.THETA
    one, two = np.full(32, np.nan), np.full(32, np.nan)
    # 等能频带，时间因子随采样率单调衰减。
    one[1:8] = np.exp(-5 - 2 * stages[:7]) / 32
    two[2:8] = np.exp(-5 - 2 * stages[:6]) / 32
    reference = np.exp(-5 - 2 * stages) * (31 - np.arange(32)) / 32
    fit = hv_band_energy.predict(one, two, profiles, R=7)
    assert fit["N"] == 7 + np.flatnonzero(reference[7:] <= .003)[0]
    np.testing.assert_allclose(fit["tail"], reference, atol=1e-12)


def test_horizontal_residuals_measure_each_new_band_at_both_lags():
    columns = np.array([2, 0, 3])
    observed = np.array([[0, 1 + 2j, 3], [0, 2, 4]])
    forecast = np.zeros((2, 2, 4), dtype=complex)
    forecast[0, :, 0] = [2j, 2]
    forecast[1, :, 3] = [3, 4]
    one, two = hv_band_energy.visible_residuals(observed, forecast, columns)
    np.testing.assert_allclose(one, [np.nan, 1 / 8, 0])
    np.testing.assert_allclose(two, [np.nan, np.nan, 25 / 8])


def test_vertical_q90_scores_include_held_out_candidate_and_rank_ties():
    residual = np.array([-1, 1, 1])
    terms = hv_self_imputed.calibration_terms(np.zeros((3, 3)), residual)
    objective, counts, ties, quantiles = hv_self_imputed.evaluate(
        terms, residual, np.zeros((3, 1)), np.array([[-2, 1, 3]]),
    )
    # 等权且只有三个邻居，q90 修正等于其他残差的最大值。
    np.testing.assert_allclose(objective, [[.125, .05, .65]])
    np.testing.assert_array_equal(counts, [[3, 2, 0]])
    np.testing.assert_array_equal(ties, [[0, 2, 0]])
    np.testing.assert_array_equal(quantiles, [[1, 1, 1]])


def test_vertical_empty_singleton_and_disconnected_candidates():
    support = np.arange(3, 7)
    decisions = np.array([4, 5, 4])
    selected = np.where(support >= decisions[:, None], 0, -1)
    counts = np.array([[-1, 0, 0, 0], [-1, -1, 1, 0], [-1, 1, 0, 1]])
    outcome = vertical_result(support, decisions, counts, selected, np.array([[.05] * 3]), 9)
    np.testing.assert_array_equal(outcome["stop"], [4, 5, 6])
    np.testing.assert_array_equal(outcome["empty"], [True, False, False])
    np.testing.assert_array_equal(np.isnan(outcome["pvalues"]), selected < 0)
    np.testing.assert_array_equal(np.isnan(outcome["temperature"]).all(axis=2), selected < 0)
    assert outcome["pvalues"][0, 1] == .1
    selected[0, 1] = -1
    with pytest.raises(ValueError, match="feasible candidates"):
        vertical_result(support, decisions, counts, selected, np.array([[.05] * 3]), 9)


def test_vertical_fit_uses_first_hits_before_decision():
    # 等权情形直接按增广样本逐行计算留一分位数和名次。
    targets = np.arange(10)
    support = np.arange(3, 10)
    decisions = np.full((1, 10), 4)
    positions = {("calibration", i, 4): i for i in range(10)}
    positions["test", 0, 4] = 10
    result = knee.fit_vertical(targets, support, decisions, np.array([4]),
                               np.zeros((1, len(support)), int), positions, np.zeros((11, 11)),
                               True, {"calibration": np.full((10, 5), 6), "test": np.full((1, 5), 6)})
    for j, z in enumerate(support[1:], 1):
        residuals = np.r_[targets, z] - 6
        scores = residuals - np.array([np.sort(np.delete(residuals, i))[8] for i in range(11)])
        assert result["pvalues"][0, j] == np.mean(scores >= scores[-1])
    assert np.isnan(result["pvalues"][0, 0])


def test_m4raw_reshuffle_keeps_paper_counts_and_uses_slice_ids():
    config = configuration("m4raw_main")
    ncal, ntest = config["calibration"], config["test"]
    ids = np.arange(1, ncal + ntest + 1) * 2
    base = {"row_ids": ids, "split_role": np.repeat(["calibration", "test"], [ncal, ntest])}
    cal, test, record = m4raw_split(base, config["runs"][0])
    assert len(cal) == ncal and len(test) == ntest
    np.testing.assert_array_equal(np.sort(np.r_[cal, test]), np.arange(len(ids)))
    np.testing.assert_array_equal(record["calibration_row_ids"], ids[cal])
    np.testing.assert_array_equal(record["test_row_ids"], ids[test])
    assert np.any(base["split_role"][cal] == "test")


def test_fastmri_matched_roles_separate_patients_and_keep_field_quotas():
    rows = [
        dict(patient_group=patient, field_strength="1.494000" if patient < 4 else "2.893620",
             relative_path=f"volume-{patient}.h5", slice_index=depth)
        for patient in range(8) for depth in range(3)
    ]
    horizontal = np.repeat(np.arange(8), 3)
    cal, test, patients, fields = fastmri_split(
        rows, horizontal, horizontal / 8, 2026120401, {"1.5T": 3, "3T": 3},
    )
    assert not np.intersect1d(patients[cal], patients[test]).size
    for role in (cal, test):
        assert len(np.unique(role)) == 6
        assert np.count_nonzero(fields[role] == "1.5T") == 3
        assert np.count_nonzero(fields[role] == "3T") == 3
        np.testing.assert_array_equal(np.sort(np.unique(patients[role]) // 2), np.arange(4))


def test_fastmri_terminal_action_keeps_slice_support_and_native_first_hit():
    loss = np.array([[.01, .004, 0, np.nan], [.02, .01, .004, 0]])
    bank = {
        "counts": np.array([[24, 28, 320, 0], [24, 28, 320, 332]]),
        "valid": np.array([[True, True, True, False], [True, True, True, True]]),
        "supports": np.array([320, 332]),
        "mse_model": loss,
        "mse_zero_filled": loss,
    }
    projected = knee.project(bank, np.array([24, 28]), .0045)
    np.testing.assert_array_equal(projected["lines"], [[24, 28, 320], [24, 28, 332]])
    np.testing.assert_array_equal(projected["model_target"], [1, 2])
    np.testing.assert_array_equal(projected["model_oracle_lines"], [28, 320])

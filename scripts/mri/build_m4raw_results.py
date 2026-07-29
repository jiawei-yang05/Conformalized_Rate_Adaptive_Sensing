from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_mplconfig")

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from stopping_policies import baseline_static_index  # noqa: E402


METHODS = ("raw_fixed", "model_fixed", "adaptive")
LABELS = {
    "raw_fixed": "Raw fixed-rate",
    "model_fixed": "Model fixed-rate",
    "adaptive": "Adaptive",
}
COLORS = {"raw_fixed": "#0072B2", "model_fixed": "#D55E00", "adaptive": "#009E73"}
HATCHES = {"raw_fixed": "//", "model_fixed": "\\\\", "adaptive": ""}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final M4Raw CoRAS tables and figures.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--raw-cache-dir", type=Path, required=True)
    parser.add_argument("--coras-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--t0", type=int, default=8)
    parser.add_argument("--c-mse", type=float, default=0.0015)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--entropy-bins", type=int, default=5)
    parser.add_argument("--column-sample-size", type=int, default=1000)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--num-runs", type=int, default=50)
    parser.add_argument("--run-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260723)
    return parser.parse_args()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def oracle_indices(loss: np.ndarray, c_value: float) -> np.ndarray:
    hit = loss <= c_value
    return np.where(hit.any(axis=1), hit.argmax(axis=1), loss.shape[1] - 1).astype(np.int32)


def cluster_bootstrap_se(
    frame: pd.DataFrame,
    metric: str,
    *,
    num_bins: int,
    reps: int,
    seed: int,
) -> np.ndarray:
    study_ids = sorted(frame["study_id"].unique())
    numerators = np.zeros((len(study_ids), num_bins), dtype=np.float64)
    counts = np.zeros_like(numerators)
    for study_index, study_id in enumerate(study_ids):
        study = frame[frame["study_id"] == study_id]
        grouped = study.groupby("entropy_bin")[metric].agg(["sum", "count"])
        bins = grouped.index.to_numpy(dtype=int)
        numerators[study_index, bins] = grouped["sum"].to_numpy(dtype=float)
        counts[study_index, bins] = grouped["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(study_ids), size=(reps, len(study_ids)))
    sampled_numerators = numerators[draws].sum(axis=1)
    sampled_counts = counts[draws].sum(axis=1)
    estimates = np.divide(
        sampled_numerators,
        sampled_counts,
        out=np.full_like(sampled_numerators, np.nan),
        where=sampled_counts > 0,
    )
    return np.nanstd(estimates, axis=0, ddof=1)


def plot_entropy_columns(
    summary: pd.DataFrame,
    *,
    bin_labels: list[str],
    metric: str,
    ylabel: str,
    output: Path,
    ylim: tuple[float, float],
    reference: bool = False,
) -> None:
    num_bins = int(summary["entropy_bin"].max()) + 1
    x = np.arange(num_bins)
    width = 0.25
    fig, ax = plt.subplots(figsize=(10.0, 4.7))
    for offset, method in enumerate(METHODS):
        rows = summary[summary["method_key"] == method].sort_values("entropy_bin")
        ax.bar(
            x + (offset - 1) * width,
            rows[f"{metric}_mean"],
            width,
            yerr=rows[f"{metric}_se"],
            color=COLORS[method],
            edgecolor="#333333",
            linewidth=0.45,
            hatch=HATCHES[method],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
            label=LABELS[method],
        )
    if reference:
        ax.axhline(0.9, color="#333333", linestyle=":", linewidth=1.4)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(*ylim)
    ax.set_xticks(x, bin_labels, rotation=30, ha="right")
    ax.set_xlabel("True-image intensity entropy interval")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=15)
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)
    ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, fontsize=15)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_run_box(
    runs: pd.DataFrame,
    *,
    metric: str,
    ylabel: str,
    output: Path,
    ylim: tuple[float, float],
    reference: bool = False,
) -> None:
    values = [runs.loc[runs["method_key"] == method, metric].to_numpy() for method in METHODS]
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    box = ax.boxplot(
        values,
        tick_labels=["Raw\nfixed-rate", "Model\nfixed-rate", "Adaptive"],
        patch_artist=True,
        widths=0.58,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#333333", "markersize": 4.5},
        medianprops={"color": "#333333", "linewidth": 1.8},
        whiskerprops={"color": "#555555", "linewidth": 1.2},
        capprops={"color": "#555555", "linewidth": 1.2},
        flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "#777777", "markersize": 4.5},
    )
    for patch, method in zip(box["boxes"], METHODS, strict=True):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.62)
        patch.set_edgecolor(COLORS[method])
        patch.set_linewidth(1.6)
    for index, method in enumerate(METHODS):
        box["means"][index].set_markeredgecolor(COLORS[method])
        box["fliers"][index].set_markeredgecolor(COLORS[method])
        if np.ptp(values[index]) < 1e-12:
            box["medians"][index].set_color(COLORS[method])
            box["medians"][index].set_linewidth(2.6)
    if reference:
        ax.axhline(0.9, color="#B33A3A", linestyle="--", linewidth=1.3)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", labelsize=14)
    ax.yaxis.label.set_size(16)
    ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cache = args.cache_dir.expanduser().resolve()
    raw_cache = args.raw_cache_dir.expanduser().resolve()
    coras_dir = args.coras_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(cache / "manifest.csv")
    if manifest != read_manifest(raw_cache / "manifest.csv"):
        raise ValueError("Learned and raw cache manifests differ.")
    calibration_idx = np.asarray([i for i, row in enumerate(manifest) if row["split_role"] == "calibration"])
    test_idx = np.asarray([i for i, row in enumerate(manifest) if row["split_role"] == "test"])
    calibration_studies = {manifest[i]["study_id"] for i in calibration_idx}
    test_studies = {manifest[i]["study_id"] for i in test_idx}
    if calibration_idx.size == 0 or test_idx.size == 0:
        raise ValueError("Calibration and test splits must both be nonempty.")
    if calibration_studies & test_studies:
        raise ValueError("A study crosses calibration and test roles.")

    theta = np.load(cache / "theta_grid.npy").astype(np.float64)
    if not np.array_equal(theta, np.load(raw_cache / "theta_grid.npy").astype(np.float64)):
        raise ValueError("Learned and raw theta grids differ.")
    model_loss = np.load(cache / "loss_mse.npy").astype(np.float64)
    raw_loss = np.load(raw_cache / "loss_mse.npy").astype(np.float64)
    model_target = oracle_indices(model_loss, float(args.c_mse))
    raw_target = oracle_indices(raw_loss, float(args.c_mse))
    model_static = baseline_static_index(model_target[calibration_idx], theta.size, float(args.alpha))
    raw_static = baseline_static_index(raw_target[calibration_idx], theta.size, float(args.alpha))

    coras_config = json.loads((coras_dir / "run_config.json").read_text(encoding="utf-8"))
    expected_coras_config = {
        "c_mse": float(args.c_mse),
        "alpha": float(args.alpha),
        "t0": int(args.t0),
        "coras_method": "candidate-specific bandwidth selection for full conformal prediction (Appendix B.2)",
        "state_scaling": "prespecified physical scaling; no calibration/test moments",
        "bandwidth_grid_shape": [9, 9],
        "tie_breaking": "first minimum in increasing horizontal exponent then increasing entropy exponent",
    }
    mismatches = {
        key: (coras_config.get(key), expected)
        for key, expected in expected_coras_config.items()
        if coras_config.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"CoRAS config mismatch: {mismatches}")
    adaptive_path = coras_dir / "coras_predictions.npz"
    with np.load(adaptive_path) as saved:
        adaptive_bound = np.asarray(saved["predicted_idx"], dtype=np.int32)
        if not np.array_equal(saved["calibration_indices"], calibration_idx):
            raise ValueError("CoRAS calibration indices do not match the comparison split.")
        if not np.array_equal(saved["test_indices"], test_idx):
            raise ValueError("CoRAS test indices do not match the comparison split.")
        np.testing.assert_array_equal(
            saved["target_star_test"],
            np.maximum(model_target[test_idx], int(args.t0)),
        )
        if str(saved["bandwidth_selection_mode"]) != "candidate_specific_full_conformal":
            raise ValueError("Unexpected CoRAS bandwidth-selection mode.")
    selected_bandwidth_squared = None
    adaptive_bandwidth_selection = "CoRAS candidate-specific full conformal"
    if adaptive_bound.shape != (test_idx.size,):
        raise ValueError("Unexpected adaptive prediction shape.")

    feature_names = json.loads((cache / "feature_names.json").read_text(encoding="utf-8"))["feature_names"]
    entropy_column = feature_names.index("entropy_16bin")
    true_entropy = np.load(cache / "target_features.npy").astype(np.float64)[:, entropy_column]
    if np.any((true_entropy < 0.0) | (true_entropy > 1.0)):
        raise ValueError("Normalized entropy must lie in [0, 1].")
    num_entropy_bins = int(args.entropy_bins)
    if num_entropy_bins <= 0:
        raise ValueError("Entropy bin count must be positive.")
    equal_count_test_bins = args.column_sample_size is not None
    if equal_count_test_bins:
        column_sample_size = int(args.column_sample_size)
        if (
            column_sample_size <= 0
            or column_sample_size > test_idx.size
            or column_sample_size % num_entropy_bins != 0
        ):
            raise ValueError("Column sample size must be positive, no larger than test, and divisible by entropy bins.")
        column_rng = np.random.default_rng(int(args.seed))
        column_local_indices = np.sort(
            column_rng.choice(test_idx.size, size=column_sample_size, replace=False)
        )
        entropy_order = column_local_indices[
            np.argsort(true_entropy[test_idx][column_local_indices], kind="stable")
        ]
        entropy_bin = np.full(test_idx.size, -1, dtype=np.int32)
        for bin_index, local_indices in enumerate(np.split(entropy_order, num_entropy_bins)):
            entropy_bin[local_indices] = bin_index
    else:
        column_sample_size = int(test_idx.size)
        column_local_indices = np.arange(test_idx.size)
        calibration_quantiles = np.quantile(
            true_entropy[calibration_idx],
            np.arange(1, num_entropy_bins) / num_entropy_bins,
        )
        calibration_edges = np.concatenate(([0.0], calibration_quantiles, [1.0]))
        if np.unique(calibration_edges).size != calibration_edges.size:
            raise ValueError("Calibration entropy quantiles are not distinct.")
        entropy_bin = np.searchsorted(
            calibration_edges[1:-1],
            true_entropy[test_idx],
            side="right",
        ).astype(np.int32)

    common_floored_target = np.maximum(model_target[test_idx], int(args.t0))
    bounds = {
        "raw_fixed": np.full(test_idx.size, raw_static, dtype=np.int32),
        "model_fixed": np.full(test_idx.size, model_static, dtype=np.int32),
        "adaptive": adaptive_bound,
    }
    targets = {"raw_fixed": raw_target[test_idx], "model_fixed": model_target[test_idx], "adaptive": model_target[test_idx]}
    losses = {"raw_fixed": raw_loss[test_idx], "model_fixed": model_loss[test_idx], "adaptive": model_loss[test_idx]}
    local = np.arange(test_idx.size)
    frames = []
    for method in METHODS:
        bound = bounds[method]
        target = targets[method]
        frames.append(
            pd.DataFrame(
                {
                    "method_key": method,
                    "method": LABELS[method],
                    "test_row_index": test_idx,
                    "study_id": [manifest[i]["study_id"] for i in test_idx],
                    "slice_index": [int(manifest[i]["slice_index"]) for i in test_idx],
                    "true_entropy": true_entropy[test_idx],
                    "entropy_bin": entropy_bin,
                    "target_idx": target,
                    "bound_idx": bound,
                    "target_theta": theta[target],
                    "bound_theta": theta[bound],
                    "stopping_covered": (bound >= target).astype(np.int8),
                    "loss_success": (losses[method][local, bound] <= float(args.c_mse)).astype(np.int8),
                    "selected_loss": losses[method][local, bound],
                    "common_floored_target_idx": common_floored_target,
                    "common_floored_target_theta": theta[common_floored_target],
                    "excess_sampling_rate": theta[bound] - theta[common_floored_target],
                }
            )
        )
    per_image = pd.concat(frames, ignore_index=True)
    per_image.to_csv(output / "per_slice_results.csv", index=False)
    pd.DataFrame(
        {
            "test_local_index": np.arange(test_idx.size),
            "test_row_index": test_idx,
            "study_id": [manifest[i]["study_id"] for i in test_idx],
            "slice_index": [int(manifest[i]["slice_index"]) for i in test_idx],
            "true_entropy": true_entropy[test_idx],
            "included_in_column_plots": entropy_bin >= 0,
            "entropy_bin": entropy_bin,
        }
    ).to_csv(output / "column_sample_assignments.csv", index=False)

    overall = (
        per_image.groupby(["method_key", "method"], sort=False)
        .agg(
            test_slices=("loss_success", "size"),
            coverage_rate=("stopping_covered", "mean"),
            loss_success=("loss_success", "mean"),
            sampling_rate=("bound_theta", "mean"),
            excess_sampling_rate=("excess_sampling_rate", "mean"),
        )
        .reset_index()
    )
    overall.to_csv(output / "overall_summary.csv", index=False)
    studies = (
        per_image.groupby(["method_key", "method", "study_id"], sort=False)
        .agg(
            study_slices=("loss_success", "size"),
            coverage_rate=("stopping_covered", "mean"),
            loss_success=("loss_success", "mean"),
            sampling_rate=("bound_theta", "mean"),
            excess_sampling_rate=("excess_sampling_rate", "mean"),
        )
        .reset_index()
    )
    if studies["study_slices"].nunique() != 1 or int(studies["study_slices"].iloc[0]) != 18:
        raise ValueError("Study summaries require exactly 18 slices per test study.")
    studies.to_csv(output / "study_summary.csv", index=False)

    num_runs = int(args.num_runs)
    run_size = int(args.run_size)
    if num_runs <= 0 or not 0 < run_size <= test_idx.size:
        raise ValueError("Run count must be positive and run size must lie within the test set.")
    rng = np.random.default_rng(int(args.seed))
    sampled_local = np.stack(
        [rng.choice(test_idx.size, size=run_size, replace=False) for _ in range(num_runs)]
    )
    if any(np.unique(row).size != run_size for row in sampled_local):
        raise AssertionError("Each run must contain unique test slices.")
    assignment_rows = []
    for run_index, local_indices in enumerate(sampled_local, start=1):
        for draw_position, local_index in enumerate(local_indices, start=1):
            manifest_row = manifest[int(test_idx[local_index])]
            assignment_rows.append(
                {
                    "run_id": run_index,
                    "draw_position": draw_position,
                    "test_row_index": int(test_idx[local_index]),
                    "study_id": manifest_row["study_id"],
                    "slice_index": int(manifest_row["slice_index"]),
                }
            )
    pd.DataFrame(assignment_rows).to_csv(output / "run_assignments.csv", index=False)

    run_study_counts = np.asarray(
        [len({manifest[int(test_idx[i])]["study_id"] for i in row}) for row in sampled_local],
        dtype=np.int32,
    )
    run_frames = []
    for method in METHODS:
        frame = per_image[per_image["method_key"] == method]
        if not np.array_equal(frame["test_row_index"].to_numpy(), test_idx):
            raise AssertionError("Method rows are not aligned with the shared test order.")
        run_frames.append(
            pd.DataFrame(
                {
                    "method_key": method,
                    "method": LABELS[method],
                    "run_id": np.arange(1, num_runs + 1),
                    "run_slices": run_size,
                    "run_studies": run_study_counts,
                    "coverage_rate": frame["stopping_covered"].to_numpy()[sampled_local].mean(axis=1),
                    "sampling_rate": frame["bound_theta"].to_numpy()[sampled_local].mean(axis=1),
                    "excess_sampling_rate": frame["excess_sampling_rate"].to_numpy()[sampled_local].mean(axis=1),
                }
            )
        )
    runs = pd.concat(run_frames, ignore_index=True)
    runs.to_csv(output / "run_summary.csv", index=False)
    run_stats = (
        runs.groupby(["method_key", "method"], sort=False)
        .agg(
            coverage_mean=("coverage_rate", "mean"),
            coverage_sd=("coverage_rate", "std"),
            sampling_mean=("sampling_rate", "mean"),
            sampling_sd=("sampling_rate", "std"),
            excess_mean=("excess_sampling_rate", "mean"),
            excess_sd=("excess_sampling_rate", "std"),
        )
        .reset_index()
    )
    run_stats.to_csv(output / "run_summary_stats.csv", index=False)

    bin_entropy = [
        true_entropy[test_idx][entropy_bin == bin_index]
        for bin_index in range(num_entropy_bins)
    ]
    if any(values.size == 0 for values in bin_entropy):
        raise ValueError("Every entropy bin must contain at least one test slice.")
    if equal_count_test_bins:
        expected_bin_size = column_sample_size // num_entropy_bins
        if any(values.size != expected_bin_size for values in bin_entropy):
            raise AssertionError("Equal-count test entropy bins have unexpected sizes.")
        edge_rows = pd.DataFrame(
            {
                "entropy_bin": np.arange(num_entropy_bins),
                "test_min": [float(np.min(values)) for values in bin_entropy],
                "test_max": [float(np.max(values)) for values in bin_entropy],
                "test_slices": [int(values.size) for values in bin_entropy],
                "interval": [
                    f"[{float(np.min(values)):.3f}, {float(np.max(values)):.3f}]"
                    for values in bin_entropy
                ],
            }
        )
        column_plot_source = "one shared subset of the full exact test result; no run resampling"
        column_binning = "sort sampled test slices by true entropy and split into equal-count contiguous bins"
    else:
        edge_rows = pd.DataFrame(
            {
                "entropy_bin": np.arange(num_entropy_bins),
                "calibration_left": calibration_edges[:-1],
                "calibration_right": calibration_edges[1:],
                "test_slices": [int(values.size) for values in bin_entropy],
                "interval": [
                    f"[{left:.3f}, {right:.3f}{']' if index == num_entropy_bins - 1 else ')'}"
                    for index, (left, right) in enumerate(
                        zip(calibration_edges[:-1], calibration_edges[1:], strict=True)
                    )
                ],
            }
        )
        column_plot_source = "all test slices; no run resampling"
        column_binning = "fixed calibration true-entropy quantile intervals"
    edge_rows.to_csv(output / "true_entropy_bin_edges.csv", index=False)
    entropy_rows = []
    for method_index, method in enumerate(METHODS):
        frame = per_image[
            (per_image["method_key"] == method)
            & (per_image["entropy_bin"] >= 0)
        ]
        grouped = frame.groupby("entropy_bin")
        means = grouped[["stopping_covered", "bound_theta", "excess_sampling_rate"]].mean()
        counts = grouped.size()
        standard_errors = {
            metric: cluster_bootstrap_se(
                frame,
                metric,
                num_bins=num_entropy_bins,
                reps=int(args.bootstrap_reps),
                seed=int(args.seed) + method_index,
            )
            for metric in ("stopping_covered", "bound_theta", "excess_sampling_rate")
        }
        for bin_index in range(num_entropy_bins):
            entropy_rows.append(
                {
                    "method_key": method,
                    "method": LABELS[method],
                    "entropy_bin": bin_index,
                    "test_slices": int(counts.loc[bin_index]),
                    "coverage_rate_mean": float(means.loc[bin_index, "stopping_covered"]),
                    "coverage_rate_se": float(standard_errors["stopping_covered"][bin_index]),
                    "sampling_rate_mean": float(means.loc[bin_index, "bound_theta"]),
                    "sampling_rate_se": float(standard_errors["bound_theta"][bin_index]),
                    "excess_sampling_rate_mean": float(means.loc[bin_index, "excess_sampling_rate"]),
                    "excess_sampling_rate_se": float(standard_errors["excess_sampling_rate"][bin_index]),
                }
            )
    entropy_summary = pd.DataFrame(entropy_rows)
    entropy_summary.to_csv(output / "true_entropy_summary.csv", index=False)

    plot_entropy_columns(
        entropy_summary,
        bin_labels=edge_rows["interval"].tolist(),
        metric="coverage_rate",
        ylabel="Coverage rate",
        output=output / "true_entropy_coverage_columns",
        ylim=(0.50, 1.0),
        reference=True,
    )
    plot_entropy_columns(
        entropy_summary,
        bin_labels=edge_rows["interval"].tolist(),
        metric="sampling_rate",
        ylabel="Sampling rate",
        output=output / "true_entropy_sampling_columns",
        ylim=(0.20, 0.68),
    )
    plot_entropy_columns(
        entropy_summary,
        bin_labels=edge_rows["interval"].tolist(),
        metric="excess_sampling_rate",
        ylabel="Excess sampling rate",
        output=output / "true_entropy_excess_sampling_columns",
        ylim=(-0.02, 0.34),
    )
    plot_run_box(
        runs,
        metric="coverage_rate",
        ylabel="Coverage rate",
        output=output / "run_coverage_boxplot",
        ylim=(0.60, 1.0),
        reference=True,
    )
    plot_run_box(
        runs,
        metric="sampling_rate",
        ylabel="Sampling rate",
        output=output / "run_sampling_boxplot",
        ylim=(0.20, 0.68),
    )
    plot_run_box(
        runs,
        metric="excess_sampling_rate",
        ylabel="Excess sampling rate",
        output=output / "run_excess_sampling_boxplot",
        ylim=(-0.12, 0.42),
    )

    config = {
        "cache_dir": str(cache),
        "raw_cache_dir": str(raw_cache),
        "adaptive_run_dir": str(coras_dir),
        "adaptive_prediction_file": adaptive_path.name,
        "adaptive_bandwidth_selection": adaptive_bandwidth_selection,
        "t0": int(args.t0),
        "c_mse": float(args.c_mse),
        "alpha": float(args.alpha),
        "selected_horizontal_bandwidth_squared": (
            None if selected_bandwidth_squared is None else float(selected_bandwidth_squared[0])
        ),
        "selected_entropy_bandwidth_squared": (
            None if selected_bandwidth_squared is None else float(selected_bandwidth_squared[1])
        ),
        "split_seed": int(args.seed),
        "calibration_slices_studies": [int(calibration_idx.size), len(calibration_studies)],
        "test_slices_studies": [int(test_idx.size), len(test_studies)],
        "run_resampling": {
            "num_runs": num_runs,
            "run_size": run_size,
            "within_run_replacement": False,
            "between_run_reuse": True,
            "seed": int(args.seed),
        },
        "column_plots": {
            "source": column_plot_source,
            "available_test_slices": int(test_idx.size),
            "sample_slices": column_sample_size,
            "randomly_dropped_slices": int(test_idx.size - column_sample_size),
            "seed": int(args.seed),
            "entropy_bins": num_entropy_bins,
            "slices_per_bin": column_sample_size // num_entropy_bins if equal_count_test_bins else None,
            "binning": column_binning,
        },
        "entropy_error_bars": f"study-cluster bootstrap SE, {int(args.bootstrap_reps)} replicates",
        "status": "study-disjoint M4Raw comparison",
    }
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# M4Raw canonical development comparison",
        "",
        f"- Setting: `t0={int(args.t0)}`, `c_mse={float(args.c_mse):g}`, `alpha={float(args.alpha):g}`.",
        f"- Adaptive bandwidth selection: {adaptive_bandwidth_selection}.",
        f"- Split: seed `{int(args.seed)}`, {len(calibration_studies)}/{len(test_studies)} calibration/test studies and {calibration_idx.size}/{test_idx.size} slices.",
        (
            f"- Column plots use one seed-{int(args.seed)} sample of {column_sample_size} test slices, "
            f"split into {num_entropy_bins} equal true-entropy bins; no run resampling enters these plots."
            if equal_count_test_bins
            else f"- Column plots use all {column_sample_size} test slices in {num_entropy_bins} fixed calibration-quantile intervals."
        ),
        "- Stopping coverage and actual MSE success are reported separately because learned loss paths need not be perfectly monotone.",
        f"- Run box plots use {num_runs} random samples of {run_size} distinct test slices; slices may recur across runs.",
        "",
        "| Method | Stopping coverage | MSE success | Sampling rate | Excess sampling rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in overall.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.coverage_rate:.5f} | {row.loss_success:.5f} | "
            f"{row.sampling_rate:.5f} | {row.excess_sampling_rate:.5f} |"
        )
    lines.extend(["", "## Random-run mean +/- sample SD", "", "| Method | Coverage | Sampling rate | Excess sampling rate |", "| --- | ---: | ---: | ---: |"])
    for row in run_stats.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.coverage_mean:.5f} +/- {row.coverage_sd:.5f} | "
            f"{row.sampling_mean:.5f} +/- {row.sampling_sd:.5f} | "
            f"{row.excess_mean:.5f} +/- {row.excess_sd:.5f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(overall.to_string(index=False))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

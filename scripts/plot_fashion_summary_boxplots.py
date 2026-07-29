from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from plot_fashion_true_entropy_coverage import COLORS, METHOD_ORDER


DISPLAY_LABELS = {
    "raw_fixed": "Raw\nfixed-rate",
    "model_fixed": "Model\nfixed-rate",
    "adaptive": "Adaptive",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Fashion run-level success and cost box plots.")
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def plot_single_box(
    run_data: pd.DataFrame,
    *,
    method_order: tuple[str, ...],
    metric: str,
    ylabel: str,
    output_prefix: Path,
    ylim: tuple[float, float],
    coverage_reference: bool = False,
) -> None:
    values = [run_data.loc[run_data["method_key"] == key, metric].to_numpy() for key in method_order]
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    box = ax.boxplot(
        values,
        tick_labels=[DISPLAY_LABELS[key] for key in method_order],
        patch_artist=True,
        widths=0.58,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#333333", "markersize": 4.5},
        medianprops={"color": "#333333", "linewidth": 1.8},
        whiskerprops={"color": "#555555", "linewidth": 1.2},
        capprops={"color": "#555555", "linewidth": 1.2},
        flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "#777777", "markersize": 4.5},
    )
    for patch, method_key in zip(box["boxes"], method_order, strict=True):
        patch.set_facecolor(COLORS[method_key])
        patch.set_alpha(0.62)
        patch.set_edgecolor(COLORS[method_key])
        patch.set_linewidth(1.6)
    for index, method_key in enumerate(method_order):
        box["means"][index].set_markeredgecolor(COLORS[method_key])
        box["fliers"][index].set_markeredgecolor(COLORS[method_key])
        if np.ptp(values[index]) < 1e-12:
            box["medians"][index].set_color(COLORS[method_key])
            box["medians"][index].set_linewidth(2.6)
    if coverage_reference:
        ax.axhline(0.9, color="#B33A3A", linestyle="--", linewidth=1.3)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", labelsize=14)
    ax.yaxis.label.set_size(16)
    ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    data = pd.read_csv(results_dir / "per_image_results.csv")
    config = json.loads((results_dir / "run_config.json").read_text(encoding="utf-8"))
    theta_grid = np.load(Path(config["cache_dir"]) / "theta_grid.npy")
    t0 = int(config["t0"])
    if set(data["method_key"]) != set(METHOD_ORDER):
        raise ValueError(f"Expected methods {METHOD_ORDER}, got {sorted(data['method_key'].unique())}.")

    data["floored_target_theta"] = theta_grid[
        np.maximum(data["target_idx"].to_numpy(int), t0)
    ]
    data["stopping_success"] = (
        data["bound_theta"].to_numpy() >= data["floored_target_theta"].to_numpy() - 1e-12
    )
    run_data = (
        data.groupby(["method_key", "run_index"], sort=False)
        .agg(success=("stopping_success", "mean"), cost=("bound_theta", "mean"), run_n=("image_id", "size"))
        .reset_index()
    )
    method_order = METHOD_ORDER
    run_counts = run_data.groupby("method_key")["run_index"].nunique()
    if not (run_counts == int(config["test_run_count"])).all():
        raise ValueError(f"Incomplete run-level data: {run_counts.to_dict()}")
    if run_data["run_n"].nunique() != 1 or int(run_data["run_n"].iloc[0]) != int(config["chunk_size"]):
        raise ValueError("Box plots require equal-sized runs matching the saved chunk size.")

    output_dir.mkdir(parents=True, exist_ok=True)
    run_data.assign(method=run_data["method_key"].map(DISPLAY_LABELS).str.replace("\n", " ")).to_csv(
        output_dir / "fashion_coverage_sampling_boxplots_50runs120_data.csv", index=False
    )
    plot_single_box(
        run_data,
        method_order=method_order,
        metric="success",
        ylabel="Coverage rate",
        output_prefix=output_dir / "fashion_coverage_boxplot_50runs120",
        ylim=(0.60, 1.0),
        coverage_reference=True,
    )
    plot_single_box(
        run_data,
        method_order=method_order,
        metric="cost",
        ylabel="Sampling rate",
        output_prefix=output_dir / "fashion_sampling_boxplot_50runs120",
        ylim=(0.28, 0.59),
    )

    print(
        run_data.groupby("method_key", sort=False)[["success", "cost"]]
        .agg(["mean", "std", "min", "median", "max"])
        .to_string()
    )


if __name__ == "__main__":
    main()

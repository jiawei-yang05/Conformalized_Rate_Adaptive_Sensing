from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_fashion_true_entropy_coverage import COLORS, HATCHES, METHOD_ORDER


DISPLAY_LABELS = {
    "raw_fixed": "Raw fixed-rate",
    "model_fixed": "Model fixed-rate",
    "adaptive": "Adaptive",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the final Fashion-MNIST excess-sampling results.")
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def save_figure(fig: plt.Figure, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def entropy_summary(
    data: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    metric: str,
) -> pd.DataFrame:
    per_run = (
        data.groupby(["method_key", "method", "run_index", "entropy_bin"], sort=False)
        .agg(value=(metric, "mean"), bin_n=(metric, "size"))
        .reset_index()
    )
    run_count = int(data["run_index"].nunique())
    if per_run.groupby(["method_key", "entropy_bin"])["run_index"].nunique().min() < run_count:
        raise ValueError(f"Every method/bin combination must be represented in all {run_count} test runs.")
    summary = (
        per_run.groupby(["method_key", "method", "entropy_bin"], sort=False)
        .agg(
            value_mean=("value", "mean"),
            value_se=("value", lambda values: values.std(ddof=1) / np.sqrt(values.size)),
            run_count=("value", "size"),
            min_images_per_run=("bin_n", "min"),
            max_images_per_run=("bin_n", "max"),
        )
        .reset_index()
        .merge(edges_df[["bin_index", "interval"]], left_on="entropy_bin", right_on="bin_index")
    )
    rank = {method_key: index for index, method_key in enumerate(METHOD_ORDER)}
    return (
        summary.assign(_method_rank=summary["method_key"].map(rank))
        .sort_values(["_method_rank", "entropy_bin"])
        .drop(columns="_method_rank")
    )


def plot_entropy_columns(summary: pd.DataFrame, *, ylabel: str, output_prefix: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    x = np.arange(summary["entropy_bin"].nunique())
    width = 0.25
    for offset, method_key in enumerate(METHOD_ORDER):
        rows = summary.loc[summary["method_key"] == method_key].sort_values("entropy_bin")
        ax.bar(
            x + (offset - 1) * width,
            rows["value_mean"],
            width,
            yerr=rows["value_se"],
            color=COLORS[method_key],
            edgecolor="#333333",
            linewidth=0.45,
            hatch=HATCHES[method_key],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
            label=DISPLAY_LABELS[method_key],
        )
    intervals = summary.drop_duplicates("entropy_bin").sort_values("entropy_bin")["interval"]
    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.2, zorder=0)
    ax.set_xlabel("True-image intensity entropy interval")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, intervals, rotation=30, ha="right")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=15)
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)
    ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, fontsize=15)
    fig.tight_layout(pad=1.0)
    save_figure(fig, output_prefix)


def run_level_metrics(data: pd.DataFrame) -> pd.DataFrame:
    run_data = (
        data.groupby(["method_key", "run_index"], sort=False)
        .agg(
            excess_sampling_rate=("excess_sampling_rate", "mean"),
            run_n=("image_id", "size"),
        )
        .reset_index()
    )
    if run_data.groupby("method_key")["run_index"].nunique().nunique() != 1 or run_data["run_n"].nunique() != 1:
        raise ValueError("Marginal box plots require complete equal-sized runs for all methods.")
    return run_data


def plot_single_box(run_data: pd.DataFrame, *, metric: str, ylabel: str, output_prefix: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    labels = [DISPLAY_LABELS[key].replace(" ", "\n", 1) for key in METHOD_ORDER]
    values = [run_data.loc[run_data["method_key"] == key, metric].to_numpy() for key in METHOD_ORDER]
    box = ax.boxplot(
        values,
        tick_labels=labels,
        patch_artist=True,
        widths=0.58,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#333333", "markersize": 4.5},
        medianprops={"color": "#333333", "linewidth": 1.8},
        whiskerprops={"color": "#555555", "linewidth": 1.2},
        capprops={"color": "#555555", "linewidth": 1.2},
        flierprops={"marker": "o", "markerfacecolor": "none", "markeredgecolor": "#777777", "markersize": 4.5},
    )
    for patch, method_key in zip(box["boxes"], METHOD_ORDER, strict=True):
        patch.set_facecolor(COLORS[method_key])
        patch.set_alpha(0.62)
        patch.set_edgecolor(COLORS[method_key])
        patch.set_linewidth(1.6)
    for index, method_key in enumerate(METHOD_ORDER):
        box["means"][index].set_markeredgecolor(COLORS[method_key])
        box["fliers"][index].set_markeredgecolor(COLORS[method_key])
        if np.ptp(values[index]) < 1e-12:
            box["medians"][index].set_color(COLORS[method_key])
            box["medians"][index].set_linewidth(2.6)
    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.2, zorder=0)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", labelsize=14)
    ax.yaxis.label.set_size(16)
    ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_prefix)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    data = pd.read_csv(results_dir / "per_image_results.csv")
    required = {"excess_sampling_rate"}
    if not required.issubset(data.columns):
        raise ValueError(f"Master comparison is missing columns: {sorted(required - set(data.columns))}")
    if set(data["method_key"]) != set(METHOD_ORDER):
        raise ValueError(f"Expected methods {METHOD_ORDER}, got {sorted(data['method_key'].unique())}.")

    edges_df = pd.read_csv(results_dir / "true_entropy_bin_edges.csv")
    edges = np.concatenate((edges_df["left"].to_numpy(), [edges_df["right"].iloc[-1]]))
    data["entropy_bin"] = np.searchsorted(edges[1:-1], data["true_entropy"].to_numpy(), side="right")

    outputs = (("excess_sampling_rate", "Excess sampling rate", "fashion_true_entropy_excess_sampling"),)
    for metric, ylabel, stem in outputs:
        summary = entropy_summary(data, edges_df, metric=metric)
        summary.to_csv(output_dir / f"{stem}_bin_summary.csv", index=False)
        plot_entropy_columns(summary, ylabel=ylabel, output_prefix=output_dir / stem)

    run_data = run_level_metrics(data)
    run_data.to_csv(output_dir / "fashion_excess_sampling_boxplot_50runs120_data.csv", index=False)
    for metric, ylabel, stem in (
        ("excess_sampling_rate", "Excess sampling rate", "fashion_excess_sampling_boxplot_50runs120"),
    ):
        plot_single_box(run_data, metric=metric, ylabel=ylabel, output_prefix=output_dir / stem)
    print(run_data.groupby("method_key")[["excess_sampling_rate"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()

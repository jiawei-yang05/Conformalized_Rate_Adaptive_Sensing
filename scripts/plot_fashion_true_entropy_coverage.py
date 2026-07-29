from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


METHOD_ORDER = ("raw_fixed", "model_fixed", "adaptive")
COLORS = {"raw_fixed": "#0072B2", "model_fixed": "#D55E00", "adaptive": "#009E73"}
HATCHES = {"raw_fixed": "//", "model_fixed": "\\\\", "adaptive": ""}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Fashion-MNIST coverage across true-image entropy.")
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--output_prefix", type=Path, required=True)
    parser.add_argument("--ymin", type=float, default=0.60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.expanduser().resolve()
    output_prefix = args.output_prefix.expanduser().resolve()
    data = pd.read_csv(results_dir / "per_image_results.csv")
    edges_df = pd.read_csv(results_dir / "true_entropy_bin_edges.csv")
    edges = np.concatenate((edges_df["left"].to_numpy(), [edges_df["right"].iloc[-1]]))
    data["entropy_bin"] = np.searchsorted(edges[1:-1], data["true_entropy"].to_numpy(), side="right")

    per_run = (
        data.groupby(["method_key", "method", "run_index", "entropy_bin"], sort=False)
        .agg(coverage=("stopping_covered", "mean"), bin_n=("stopping_covered", "size"))
        .reset_index()
    )
    run_count = int(data["run_index"].nunique())
    if per_run.groupby(["method_key", "entropy_bin"])["run_index"].nunique().min() < run_count:
        raise ValueError(f"Every method/bin combination must be represented in all {run_count} test runs.")
    bin_summary = (
        per_run.groupby(["method_key", "method", "entropy_bin"], sort=False)
        .agg(
            coverage_mean=("coverage", "mean"),
            coverage_se=("coverage", lambda values: values.std(ddof=1) / np.sqrt(values.size)),
            run_count=("coverage", "size"),
            min_images_per_run=("bin_n", "min"),
            max_images_per_run=("bin_n", "max"),
        )
        .reset_index()
    )
    bin_summary = bin_summary.merge(edges_df[["bin_index", "interval"]], left_on="entropy_bin", right_on="bin_index")
    method_rank = {method_key: rank for rank, method_key in enumerate(METHOD_ORDER)}
    bin_summary = (
        bin_summary.assign(_method_rank=bin_summary["method_key"].map(method_rank))
        .sort_values(["_method_rank", "entropy_bin"])
        .drop(columns="_method_rank")
    )
    bin_summary.to_csv(output_prefix.with_name(output_prefix.name + "_bin_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    labels = data.drop_duplicates("method_key").set_index("method_key")["method"].to_dict()
    labels["adaptive"] = "Adaptive"

    x = np.arange(len(edges_df))
    width = 0.25
    for method_offset, method_key in enumerate(METHOD_ORDER):
        rows = bin_summary[bin_summary["method_key"] == method_key].sort_values("entropy_bin")
        ax.bar(
            x + (method_offset - 1) * width,
            rows["coverage_mean"],
            width,
            yerr=rows["coverage_se"],
            color=COLORS[method_key],
            edgecolor="#333333",
            linewidth=0.45,
            hatch=HATCHES[method_key],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
            label=labels[method_key],
        )

    ax.axhline(0.9, color="#333333", linestyle=":", linewidth=1.4, zorder=0)
    ax.set_ylim(float(args.ymin), 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("True-image intensity entropy interval")
    ax.set_ylabel("Coverage rate")
    ax.set_xticks(x, edges_df["interval"], rotation=30, ha="right")
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=15)
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, fontsize=15)
    fig.tight_layout(pad=1.0)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(bin_summary.to_string(index=False))


if __name__ == "__main__":
    main()

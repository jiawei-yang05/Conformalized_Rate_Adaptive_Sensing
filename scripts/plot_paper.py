import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coras.paper import METHODS, configuration
from coras.storage import read, sha256


LABELS = ("Raw static", "Model static", "CoRAS-fixed", "CoRAS")
COLORS = ("#edba51", "#ab4873", "#53a077", "#557eb1")


def main():
    parser = argparse.ArgumentParser(description="Summarize completed paper runs and plot coverage and sampling.")
    parser.add_argument("config")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = configuration(args.config)
    runs = []
    for entry in config["runs"]:
        seed = entry["seed"] if isinstance(entry, dict) else entry
        folder = args.runs / str(seed)
        receipt = json.loads((folder / "COMPLETE.json").read_text())
        for name, digest in receipt.items():
            if sha256(folder / name) != digest:
                raise ValueError(f"Run file changed: {folder / name}")
        protocol = json.loads((folder / "protocol.json").read_text())
        if protocol["query_limit"] is not None:
            raise ValueError(f"Paper plots require full test sets: {folder}")
        results = [read(folder / f"{m}.npz") for m in METHODS]
        if any("empty" not in result for result in results[2:]):
            raise ValueError(f"Revised plots require revised calibration results: {folder}")
        runs.append((seed, results))
    plot_runs(config, runs, args.output)


def plot_runs(config, runs, output):
    edges = [0, *config["plot_edges"], 1]
    groups = len(edges) - 1
    intervals = [f"[{a:.3f}, {b:.3f})" for a, b in zip(edges, edges[1:])]
    intervals[-1] = intervals[-1][:-1] + "]"
    output.mkdir(parents=True)
    with (output / "by_run.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "method", "coverage", "success", "sampling", "excess", "empty_count"])
        for seed, results in runs:
            for method, values in zip(METHODS, results):
                means = [np.mean(values[k]) for k in ("covered", "success", "sampling", "excess")]
                writer.writerow([seed, method, *means, values["empty"].sum() if "empty" in values else ""])
    for metric, key in (("coverage", "covered"), ("sampling", "sampling"), ("excess", "excess")):
        fig, ax = plt.subplots(figsize=(7.4, 3.7))
        ax.boxplot([[100 * np.mean(results[i][key]) for _, results in runs] for i in range(4)])
        ax.set_xticks(np.arange(1, 5), LABELS)
        ax.set_ylabel(f"{metric.title()} (%)")
        if key == "covered":
            ax.axhline(90, color="0.4", linestyle="--")
        fig.savefig(output / f"{metric}_by_run.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(max(8.4, 1.25 * groups), 4.6))
        with (output / f"{metric}_by_entropy.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "group", "rate", "test_appearances", "sd", "entropy_left", "entropy_right"])
            for i, (label, color) in enumerate(zip(LABELS, COLORS)):
                buckets = [[results[i][key][results[i]["entropy_group"] == g] for _, results in runs]
                           for g in range(groups)]
                means = np.array([[run.mean() for run in bucket] for bucket in buckets])
                sizes = np.array([[len(run) for run in bucket] for bucket in buckets])
                weights = None if config["dataset"] == "fashion" else sizes
                aggregate = np.average(means, axis=1, weights=weights)
                sd = means.std(axis=1, ddof=1)
                writer.writerows((METHODS[i], g + 1, value, sizes[g].sum(), sd[g], edges[g], edges[g + 1])
                                 for g, value in enumerate(aggregate))
                ax.bar(np.arange(groups) + (i - 1.5) * .19, aggregate * 100,
                       .18, yerr=sd * 100, capsize=2, label=label, color=color)
        ax.set_xticks(np.arange(groups), intervals, fontsize=8)
        ax.set(xlabel="True-image intensity entropy interval", ylabel=f"{metric.title()} (%)")
        if key == "covered":
            ax.axhline(90, color="0.4", linestyle="--")
        ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False)
        fig.savefig(output / f"{metric}_by_entropy.pdf", bbox_inches="tight")
        plt.close(fig)
    if config["dataset"] == "fashion":
        from coras.fashion_plots import plot_diagnostics
        plot_diagnostics(runs, output)


if __name__ == "__main__":
    main()

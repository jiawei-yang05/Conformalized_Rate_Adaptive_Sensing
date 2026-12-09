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
        runs.append((seed, [read(folder / f"{m}.npz") for m in METHODS]))
    groups = 10 if config["dataset"] == "fashion" else len(config["plot_edges"]) + 1
    args.output.mkdir(parents=True)
    with (args.output / "by_run.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "method", "coverage", "success", "sampling", "excess"])
        for seed, results in runs:
            for method, values in zip(METHODS, results):
                writer.writerow([seed, method, *(np.mean(values[k]) for k in ("covered", "success", "sampling", "excess"))])
    for metric, key in (("coverage", "covered"), ("sampling", "sampling"), ("excess", "excess")):
        fig, ax = plt.subplots(figsize=(7.4, 3.7))
        ax.boxplot([[100 * np.mean(results[i][key]) for _, results in runs] for i in range(4)])
        ax.set_xticks(np.arange(1, 5), LABELS)
        ax.set_ylabel(f"{metric.title()} (%)")
        if key == "covered":
            ax.axhline(90, color="0.4", linestyle="--")
        fig.savefig(args.output / f"{metric}_by_run.pdf", bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8.4, 3.7))
        with (args.output / f"{metric}_by_entropy.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "group", "rate", "test_appearances"])
            for i, (label, color) in enumerate(zip(LABELS, COLORS)):
                buckets = [[results[i][key][results[i]["entropy_group"] == g] for _, results in runs]
                           for g in range(groups)]
                aggregate = [np.mean([np.mean(run) for run in bucket if run.size])
                             if config["dataset"] == "fashion" else np.mean(np.concatenate(bucket))
                             for bucket in buckets]
                writer.writerows((METHODS[i], g + 1, value, sum(map(len, bucket)))
                                 for g, (value, bucket) in enumerate(zip(aggregate, buckets)))
                ax.bar(np.arange(groups) + (i - 1.5) * .19, np.asarray(aggregate) * 100,
                       .18, label=label, color=color)
        ax.set_xticks(np.arange(groups), np.arange(1, groups + 1))
        ax.set(xlabel="True-image entropy group", ylabel=f"{metric.title()} (%)")
        if key == "covered":
            ax.axhline(90, color="0.4", linestyle="--")
        ax.legend(ncols=2)
        fig.savefig(args.output / f"{metric}_by_entropy.pdf", bbox_inches="tight")
        plt.close(fig)
    if config["dataset"] == "fashion":
        from coras.fashion_plots import plot_diagnostics
        plot_diagnostics(runs, args.output)


if __name__ == "__main__":
    main()

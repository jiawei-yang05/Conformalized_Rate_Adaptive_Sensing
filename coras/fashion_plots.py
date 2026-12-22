import csv

import matplotlib.pyplot as plt
import numpy as np


def plot_diagnostics(runs, output):
    plots = (
        ("resolved_by_early_entropy_top", "Early reconstruction entropy group", "Resolved (%)", 30),
        ("horizontal_error", "True-image entropy decile", "Absolute error (steps)", 10),
        ("vertical_residuals", "Reference-image entropy decile",
         r"Vertical residual $e_j=T_j-\widehat{T}_j^H$ (sampling steps)", 10),
    )
    for name, xlabel, ylabel, count in plots:
        fig, ax = plt.subplots(figsize=(9.3 if count == 30 else 7.5, 3.7))
        with (output / f"{name}.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "group", "mean", "sd", "q25", "median", "q75", "q90"])
            for route, (label, color, offset) in enumerate((
                    ("CoRAS-fixed", "#53a077", -.14), ("CoRAS", "#557eb1", .14)), start=2):
                points, means, sd, boxes = [], [], [], []
                for group in range(count):
                    rows = [methods[route] for _, methods in runs]
                    buckets = []
                    for data in rows:
                        if count == 30:
                            mask = data["early_entropy_group"] == group
                            values = 100 * (data["has_hit"] & (data["target"] <= data["R"]))
                        else:
                            mask = data["entropy_decile"] == group
                            target = data["target"].astype(int)
                            values = target - data["horizontal"]
                            if name == "horizontal_error":
                                values = np.abs(np.maximum(target, 3) - data["horizontal"])
                        if mask.any():
                            buckets.append(values[mask])
                    if not buckets:
                        continue
                    points.append(group + 1 + offset)
                    if name == "vertical_residuals":
                        support = np.arange(-31, 32)
                        prob = np.mean([np.bincount(b + 31, minlength=len(support)) / len(b)
                                        for b in buckets], axis=0)
                        values = support[prob > 0]
                        cumulative = np.cumsum(prob[prob > 0])
                        q1, med, q3, q90 = values[np.searchsorted(cumulative, [.25, .5, .75, .9])]
                        inside = values[(values >= q1 - 1.5 * (q3 - q1)) &
                                        (values <= q3 + 1.5 * (q3 - q1))]
                        boxes.append(dict(q1=q1, med=med, q3=q3, whislo=inside[0], whishi=inside[-1],
                                          fliers=np.setdiff1d(values, inside), q90=q90))
                        writer.writerow([label, group + 1, "", "", q1, med, q3, q90])
                    else:
                        aggregate = [b.mean() for b in buckets]
                        means.append(float(np.mean(aggregate)))
                        sd.append(float(np.std(aggregate, ddof=1)) if len(aggregate) > 1 else 0)
                        writer.writerow([label, group + 1, means[-1], sd[-1], "", "", "", ""])
                if boxes:
                    ax.bxp(boxes, positions=points, widths=.23, manage_ticks=False, patch_artist=True,
                           boxprops=dict(facecolor=color, alpha=.6))
                    ax.scatter(points, [box["q90"] for box in boxes], marker="D", facecolor="white",
                               edgecolor=color, label=label)
                else:
                    ax.errorbar(points, means, yerr=np.stack([np.minimum(means, sd), sd]),
                                marker="o", color=color, label=label)
        if count == 30:
            ax.axhline(20, color="0.4", linestyle="--")
        ax.set(xlabel=xlabel, ylabel=ylabel, xticks=np.arange(1, count + 1))
        ax.legend()
        fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

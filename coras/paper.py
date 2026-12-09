import json
from pathlib import Path

import numpy as np

from .storage import sha256, write_json


METHODS = ("raw_static", "model_static", "coras_fixed", "coras")
METRICS = ("covered", "success", "sampling", "excess")
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def configuration(name):
    return json.loads((CONFIGS / f"{name}.json").read_text())


def static_action(targets, last):
    return int(np.quantile(np.r_[targets, last], .9, method="higher"))


def limit_queries(test, limit):
    if limit is None:
        return test
    if not 0 < limit <= len(test):
        raise ValueError("Query limit must be within the selected test set")
    return test[:limit]


def fingerprint(paths):
    return {name: sha256(path) for name, path in paths.items()}


def finish(out, summary):
    write_json(out / "summary.json", summary)
    names = [*(f"{method}.npz" for method in METHODS), "protocol.json", "split.json", "summary.json"]
    write_json(out / "COMPLETE.json", fingerprint({name: out / name for name in names}))


def summarize(data):
    return {metric: float(np.mean(data[metric])) for metric in METRICS}

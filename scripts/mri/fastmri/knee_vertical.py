import csv
import hashlib
from itertools import product
import json

import numpy as np

from coras import hv_self_imputed as vertical
from coras.timing import pattern


ALPHA = .1
TEMPERATURES = [.003125, .0125, .05]


def load_role(root):
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(root / "trajectories.npz", allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    np.testing.assert_array_equal(values["row_ids"], [int(row["image_id"]) for row in rows])
    return values


def project(values, common, threshold):
    n = np.arange(len(values["counts"]))
    final = values["valid"].sum(axis=1) - 1
    slots = np.column_stack([np.tile(np.arange(len(common)), (len(n), 1)), final])
    lines = values["counts"][n[:, None], slots]
    np.testing.assert_array_equal(lines[:, :-1], np.broadcast_to(common, lines[:, :-1].shape))
    np.testing.assert_array_equal(lines[:, -1], values["supports"])
    result = dict(values, lines=lines)
    for name in ("model", "zero_filled"):
        path = values[f"mse_{name}"]
        loss = path[n[:, None], slots]
        hits = values["valid"] & (path <= threshold)
        if not hits.any(axis=1).all():
            raise ValueError("Each slice needs to reach the error target.")
        native_lines = values["counts"][n, hits.argmax(axis=1)]
        label = (lines >= native_lines[:, None]).argmax(axis=1)
        np.testing.assert_array_equal(label, (loss <= threshold).argmax(axis=1))
        result.update({f"{name}_target": label, f"{name}_oracle_lines": native_lines, f"{name}_loss": loss})
    return result


def timing(omega_cal, omega_query, target, decisions, groups):
    vectors, lookup, query_time, mappings = [], {}, [], []
    for value in omega_query:
        augmented = np.r_[omega_cal, value]
        cuts = np.quantile(augmented, np.arange(1, groups) / groups, method="linear")
        bins = np.searchsorted(cuts, augmented, side="right")
        rq, rows = pattern(bins[:-1], bins[-1], target, decisions, groups)
        query_time.append(rq)
        ids = []
        for row in rows:
            key = row.tobytes()
            if key not in lookup:
                lookup[key] = len(vectors)
                vectors.append(row)
            ids.append(lookup[key])
        mappings.append(ids)
    return np.stack(vectors), np.asarray(query_time), np.asarray(mappings)


def geometry(positions, distances, rc, rq, selected, scale, hc, hq):
    cal_keys = [positions["calibration", i, r] for i, r in enumerate(rc)]
    query_keys = [positions["test", i, r] for i, r in zip(selected, rq)]
    cc = [((rc[:, None] - rc) / scale) ** 2, ((hc[:, None] - hc) / scale) ** 2]
    cq = [((rc[:, None] - rq) / scale) ** 2, ((hc[:, None] - hq) / scale) ** 2]
    return np.array([*cc, distances[np.ix_(cal_keys, cal_keys)]]), np.array([*cq, distances[np.ix_(cal_keys, query_keys)]])


def fit_vertical(targets, support, rc_rows, rq, mapping, positions, distances, fixed, horizontal):
    axes = (TEMPERATURES[:1] if fixed else TEMPERATURES, TEMPERATURES, TEMPERATURES)
    temps = list(product(*axes))
    best = np.full(mapping.shape, np.inf)
    counts = np.zeros(mapping.shape, dtype=np.int32)
    selected = np.full(mapping.shape, -1, dtype=np.int32)
    for config in np.unique(mapping):
        q = np.flatnonzero(np.any(mapping == config, axis=1))
        label = np.flatnonzero(np.any(mapping[q] == config, axis=0))
        rc = rc_rows[config]
        hc = horizontal["calibration"][np.arange(len(rc)), rc]
        hq = horizontal["test"][q, rq[q]]
        if np.any(hc < rc) or np.any(hq < rq[q]):
            raise ValueError("Missing or infeasible Horizontal forecast.")
        cc, cq = geometry(positions, distances, rc, rq[q], q, support[-1] - support[0], hc, hq)
        residual = np.maximum(targets, rc) - hc
        query_residual = np.maximum(support[label], rq[q, None]) - hq[:, None]
        for j, temp in enumerate(temps):
            inverse = 1 / np.asarray(temp)
            terms = vertical.calibration_terms(-np.einsum("kij,k->ij", cc, inverse), residual)
            for start in range(0, len(q), 16):
                batch = slice(start, start + 16)
                cells = np.ix_(q[batch], label)
                log = -np.einsum("kij,k->ij", cq[:, :, batch], inverse)
                objective, result, _, _ = vertical.evaluate(terms, residual, log, query_residual[batch])
                better = (mapping[cells] == config) & (objective < best[cells])
                best[cells] = np.where(better, objective, best[cells])
                counts[cells] = np.where(better, result, counts[cells])
                selected[cells] = np.where(better, j, selected[cells])
    if np.any(selected < 0):
        raise ValueError("Some candidate labels did not receive a Vertical calibration.")
    pvalues = (counts + 1) / (len(targets) + 1)
    upper = np.max(np.where(pvalues > ALPHA, support, -1), axis=1)
    return np.maximum(np.where(upper < 0, support[-1], upper), rq), pvalues, np.asarray(temps)[selected]


def load_horizontal(root, bank, roles, common, decisions, threshold):
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["threshold_mse"] != threshold:
        raise ValueError("The Horizontal forecasts use a different error threshold.")
    projected = {}
    for role, values in roles.items():
        source = bank / role / "trajectories.npz"
        if hashlib.sha256(source.read_bytes()).hexdigest() != metadata["roles"][role]["trajectory_bank_sha256"]:
            raise ValueError(f"Horizontal forecasts do not match the {role} trajectory bank.")
        with np.load(root / f"{role}.npz", allow_pickle=False) as forecasts:
            np.testing.assert_array_equal(forecasts["row_ids"], values["row_ids"])
            cols = np.searchsorted(forecasts["decision_counts"], common[decisions])
            np.testing.assert_array_equal(forecasts["decision_counts"][cols], common[decisions])
            requested = forecasts["forecast_lines"][:, cols]
        if np.any(requested < common[decisions]) or np.any(requested > values["lines"][:, -1, None]):
            raise ValueError("Horizontal forecast lies outside its measured sampling path.")
        indexed = (values["lines"][:, None, :] >= requested[:, :, None]).argmax(axis=2)
        projected[role] = np.full(values["lines"].shape, -1, dtype=np.int32)
        projected[role][:, decisions] = indexed
    return projected

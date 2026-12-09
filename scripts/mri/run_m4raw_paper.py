from __future__ import annotations

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coras import m4raw_horizontal as horizontal, hv_self_imputed as vertical
from coras.storage import read, run_directory, save, sha256, write_json
from coras.timing import pattern
from coras.paper import configuration, finish, limit_queries, static_action
from scripts.mri.export_m4raw_coras_features import COUNTS, MAP_START, SIDE, expected_columns, verify_stage


LAST = len(COUNTS) - 1
ALPHA = 0.1


def band_profiles() -> np.ndarray:
    frequencies = np.fft.fftshift(np.fft.fftfreq(SIDE)) * SIDE
    radius = 1.0 + np.hypot(frequencies[:, None], frequencies[None, :])
    bands = []
    previous = np.array([], dtype=np.int32)
    for step in range(len(COUNTS)):
        columns = expected_columns(step)
        bands.append(radius[:, np.setdiff1d(columns, previous)])
        previous = columns
    profiles = np.array([
        [np.sum(band ** -beta) / SIDE**2 for band in bands] for beta in horizontal.BETA
    ])
    np.testing.assert_allclose(profiles[0], np.diff(np.r_[0, COUNTS]) / SIDE)
    return profiles


def load_prefix(root: Path, stop: int, low: int, high: int) -> tuple[dict, dict]:
    stage = verify_stage(root, stop)
    base = read(root / stage["base"]["file"])
    np.testing.assert_array_equal(base["theta_counts"], COUNTS)
    size = len(base["row_ids"])
    prefix = {key: np.full((size, high + 1), np.nan, np.float32)
              for key in ("one_step", "two_step", "recon_entropy")}
    prefix["bins"] = np.empty((size, high - low + 1, SIDE * SIDE), np.uint8)
    prefix["table"] = np.empty((size, high - low + 1, 16), np.float32)
    stages = [stage]
    if stage["start"]:
        stages.insert(0, json.loads((root / f"stage-{stage['start']:02d}.json").read_text()))
    for item in stages:
        if item["start"] > high:
            break
        next_row = 0
        for chunk in item["chunks"]:
            left, right = chunk["rows"]
            if left != next_row or not left < right <= size:
                raise ValueError("Feature chunks must cover the base rows in order")
            next_row = right
            rows = slice(left, right)
            with np.load(root / chunk["file"], allow_pickle=False) as data:
                steps = data["steps"]
                map_steps = data["map_steps"]
                np.testing.assert_array_equal(data["row_ids"], base["row_ids"][rows])
                np.testing.assert_array_equal(steps, np.arange(item["start"], item["stop"]))
                np.testing.assert_array_equal(map_steps, steps[steps >= MAP_START])
                keep = steps <= high
                for key in ("one_step", "two_step", "recon_entropy"):
                    prefix[key][rows, steps[keep]] = data[key][:, keep]
                keep = (map_steps >= low) & (map_steps <= high)
                slots = map_steps[keep] - low
                images = data["surprisal_bins"][:, keep]
                prefix["bins"][rows, slots] = images.reshape(right - left, len(slots), SIDE * SIDE)
                prefix["table"][rows, slots] = data["surprisal_table"][:, keep]
        if next_row != size:
            raise ValueError("Feature stage does not cover all input rows")
    for key, first in (("one_step", 1), ("two_step", 2), ("recon_entropy", 0)):
        if not np.isfinite(prefix[key][:, first:]).all():
            raise ValueError(f"Missing or invalid {key} in the requested feature prefix")
    return base, prefix


def timing_configs(cal_entropy, test_entropy, targets, groups, low, high):
    decisions = np.arange(low, high + 1)
    partitions = {}
    vectors = {}
    r_query = []
    mapping = []
    for value in test_entropy:
        augmented = np.r_[cal_entropy, value]
        cuts = np.quantile(augmented, np.arange(1, groups) / groups, method="linear")
        membership = np.searchsorted(cuts, augmented, side="right")
        signature = membership.tobytes()
        if signature not in partitions:
            rq, cal_times = pattern(membership[:-1], membership[-1], targets, decisions, groups)
            ids = [vectors.setdefault(times.tobytes(), len(vectors)) for times in cal_times]
            partitions[signature] = rq, np.r_[ids[:-1], np.repeat(ids[-1], LAST - high)]
        rq, ids = partitions[signature]
        r_query.append(rq)
        mapping.append(ids)
    configurations = np.array([np.frombuffer(key, dtype=np.int32) for key in vectors])
    return configurations, np.asarray(r_query, np.int32), np.asarray(mapping, np.int32)


def needed_states(cal, test, cal_times, test_times, low, high):
    active = {step: set() for step in range(low, high + 1)}
    for times in cal_times:
        for step in active:
            active[step].update(cal[times == step])
    for step in active:
        active[step].update(test[test_times == step])
    active[low].update(np.r_[cal, test])
    return {step: np.array(sorted(rows), dtype=np.int32) for step, rows in active.items() if rows}


def spatial_distances(prefix: dict, states: dict, low: int):
    @lru_cache(maxsize=4)
    def maps(step):
        rows = states[step]
        bins = prefix["bins"][rows, step - low]
        tables = prefix["table"][rows, step - low]
        return np.take_along_axis(tables, bins, axis=1).astype(np.float64) / SIDE

    @lru_cache(maxsize=32)
    def block(first, second):
        return vertical.squared(maps(first), maps(second))

    def distances(left_rows, left_steps, right_rows, right_steps):
        result = np.empty((len(left_rows), len(right_rows)), dtype=float)
        for first in np.unique(left_steps):
            left = np.flatnonzero(left_steps == first)
            left_keys = np.searchsorted(states[first], left_rows[left])
            for second in np.unique(right_steps):
                right = np.flatnonzero(right_steps == second)
                right_keys = np.searchsorted(states[second], right_rows[right])
                values = block(first, second) if first <= second else block(second, first).T
                result[np.ix_(left, right)] = values[np.ix_(left_keys, right_keys)]
        return result

    return distances


def horizontal_predictions(prefix, states, threshold, path):
    shape = prefix["one_step"].shape
    prediction = read(path)["prediction"] if path.exists() else np.full(shape, -1, np.int32)
    if prediction.shape != shape:
        raise ValueError("Horizontal checkpoint does not match the feature prefix")
    profiles = band_profiles()
    rates = COUNTS / 195.0
    for step, rows in states.items():
        missing = rows[prediction[rows, step] < 0]
        if not missing.size:
            continue
        for row in missing:
            out = horizontal.predict(prefix["one_step"][row], prefix["two_step"][row],
                                     profiles, int(step), theta=rates, threshold=threshold)
            prediction[row, step] = out["N"]
        save(path, prediction=prediction)
        print(f"Horizontal step {step}: {len(missing)} slices", flush=True)
    return prediction


def select_vertical(cal, test, targets, config_times, r_query, mapping, support,
                    prediction, distances, grid, checkpoint):
    configs = np.unique(mapping)
    state = read(checkpoint) if checkpoint.exists() else {
        "next_configuration": np.array(0),
        "objective": np.full(mapping.shape, np.inf),
        "counts": np.zeros(mapping.shape, np.int32),
        "selected": np.full(mapping.shape, -1, np.int32),
    }
    for index in range(int(state["next_configuration"]), len(configs)):
        config = int(configs[index])
        q = np.flatnonzero(np.any(mapping == config, axis=1))
        labels = np.flatnonzero(np.any(mapping[q] == config, axis=0))
        ix = np.ix_(q, labels)
        compatible = mapping[ix] == config
        rc, rq = config_times[config], r_query[q]
        nc, nq = prediction[cal, rc], prediction[test[q], rq]
        if np.any(nc < rc) or np.any(nq < rq):
            raise ValueError("Missing or infeasible Horizontal prediction")
        # Use the same dimensionless state coordinates as the Fashion solver.
        scale = LAST - support[0]
        cc = np.array([(rc[:, None] - rc) ** 2 / scale**2,
                       (nc[:, None] - nc) ** 2 / scale**2,
                       distances(cal, rc, cal, rc)])
        cq = np.array([(rc[:, None] - rq) ** 2 / scale**2,
                       (nc[:, None] - nq) ** 2 / scale**2,
                       distances(cal, rc, test[q], rq)])
        residual = np.maximum(targets, rc) - nc
        query = np.maximum(support[labels], rq[:, None]) - nq[:, None]
        for ti, temperature in enumerate(grid):
            inverse = 1 / temperature
            terms = vertical.calibration_terms(-np.einsum("kij,k->ij", cc, inverse), residual)
            for left in range(0, len(q), 16):
                batch = slice(left, left + 16)
                log = -np.einsum("kij,k->ij", cq[:, :, batch], inverse)
                objective, counts, _, _ = vertical.evaluate(terms, residual, log, query[batch])
                cells = np.ix_(q[batch], labels)
                old = state["objective"][cells]
                better = compatible[batch] & (objective < old)
                state["objective"][cells] = np.where(better, objective, old)
                state["counts"][cells] = np.where(better, counts, state["counts"][cells])
                state["selected"][cells] = np.where(better, ti, state["selected"][cells])
        state["next_configuration"] = np.array(index + 1)
        save(checkpoint, **state)
        print(f"{checkpoint.stem}: configuration {index + 1}/{len(configs)}", flush=True)
    if np.any(state["selected"] < 0):
        raise ValueError("Missing Vertical selection")
    pvalues = (state["counts"] + 1) / (len(cal) + 1)
    upper = np.max(np.where(pvalues > ALPHA, support, -1), axis=1)
    return {
        "stop": np.maximum(np.where(upper < 0, LAST, upper), r_query),
        "R": r_query,
        "pvalues": pvalues,
        "temperature": grid[state["selected"]],
    }


def first_crossing(loss, threshold):
    hits = loss <= threshold
    return np.where(hits.any(axis=1), hits.argmax(axis=1), LAST + 1)


def slice_split(base, seed):
    roles = base["split_role"]
    count = int(np.count_nonzero(roles == "calibration"))
    if not 0 < count < len(roles) or count + np.count_nonzero(roles == "test") != len(roles):
        raise ValueError("Slice reshuffling requires a calibration and test cache")
    shuffled = np.random.default_rng(seed).permutation(len(roles))
    cal, test = np.split(shuffled, [count])
    cal, test = np.sort(cal), np.sort(test)
    row_ids = base["row_ids"]
    split = {"seed": seed, "calibration_row_ids": row_ids[cal].tolist(),
             "test_row_ids": row_ids[test].tolist()}
    return cal, test, split


def run(args):
    base, prefix = load_prefix(args.cache, args.stage, args.low, args.high)
    cal, test, assignment = slice_split(base, args.slice_split_seed)
    if len(cal) < max(2, args.groups) or not len(test):
        raise ValueError("At least two calibration slices, one test slice and one calibration slice per group are required")
    test = limit_queries(test, args.query_limit)
    learned_loss = base["legacy_learned_loss_mse"]
    model_target = first_crossing(learned_loss, args.threshold)
    raw_target = first_crossing(base["raw_loss_mse"], args.threshold)
    entropy = prefix["recon_entropy"][:, args.low]
    cal_times, r_query, mapping = timing_configs(entropy[cal], entropy[test], model_target[cal],
                                                args.groups, args.low, args.high)
    support = np.arange(args.low, LAST + 1)
    states = needed_states(cal, test, cal_times, r_query, args.low, args.high)
    distances = spatial_distances(prefix, states, args.low)
    axis = np.asarray(args.temperature_axis, dtype=float)
    extra_r = args.additional_r_temperature
    adaptive_grid = np.array(list(product([*axis, *extra_r], axis, axis)))
    protocol = {
        "stage": sha256(args.cache / f"stage-{args.stage:02d}.json"),
        "early_stage": sha256(args.cache / "stage-17.json"),
        "code": {p.name: sha256(p) for p in
                 (Path(__file__), Path(horizontal.__file__), Path(vertical.__file__))},
        "decision_window": [args.low, args.high],
        "groups": args.groups,
        "threshold": args.threshold,
        "temperature_axis": axis.tolist(),
        "numpy": np.__version__,
        "query_limit": args.query_limit,
        "slice_split": assignment,
        "additional_r_temperature": extra_r,
    }
    with run_directory(args.output, protocol, args.resume):
        write_json(args.output / "split.json", {"calibration": base["row_ids"][cal].tolist(),
                                                "test": base["row_ids"][test].tolist()})
        horizontal_path = args.output / "horizontal.npz"
        prediction = horizontal_predictions(prefix, states, args.threshold, horizontal_path)
        adaptive_results = {}
        fixed_grid = np.array([(axis[0], n, s) for n, s in product(axis, repeat=2)])
        fixed_cal = np.full((1, len(cal)), args.low)
        fixed_test = np.full(len(test), args.low)
        adaptive_results["coras_fixed"] = select_vertical(
            cal, test, model_target[cal], fixed_cal, fixed_test, np.zeros_like(mapping), support,
            prediction, distances, fixed_grid, args.output / "coras_fixed.checkpoint.npz",
        )
        adaptive_results["coras"] = select_vertical(
            cal, test, model_target[cal], cal_times, r_query, mapping, support, prediction,
            distances, adaptive_grid, args.output / "coras.checkpoint.npz",
        )

        rates = COUNTS / 195.0
        common = np.minimum(np.maximum(model_target[test], args.low), LAST)
        summary = {}
        for name, targets, losses in (
            ("raw_static", raw_target, base["raw_loss_mse"]),
            ("model_static", model_target, learned_loss),
            ("coras_fixed", model_target, learned_loss),
            ("coras", model_target, learned_loss),
        ):
            if name in adaptive_results:
                outcome = adaptive_results[name]
            else:
                bound = static_action(targets[cal], LAST)
                outcome = {"stop": np.full(len(test), min(bound, LAST), dtype=np.int32)}
            stop = outcome["stop"]
            metrics = {
                "covered": stop >= targets[test],
                "success": losses[test, stop] <= args.threshold,
                "sampling": rates[stop],
                "excess": rates[stop] - rates[common],
            }
            entropy_true = base["true_entropy"][test]
            save(args.output / f"{name}.npz", **outcome, **metrics, row_ids=base["row_ids"][test],
                 target=targets[test], study_id=base["study_id"][test], true_entropy=base["true_entropy"][test],
                 has_hit=targets[test] <= LAST, candidate_support=support,
                 entropy_group=np.searchsorted(configuration("m4raw_main")["plot_edges"], entropy_true, side="right"))
            summary[name] = {key: float(values.mean()) for key, values in metrics.items()}
        finish(args.output, summary)
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Reproduce one M4Raw paper slice split.")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=(17, 38), type=int, default=17)
    parser.add_argument("--slice-split-seed", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--query-limit", type=int)
    args = parser.parse_args()
    config = configuration("m4raw_main")
    if args.slice_split_seed not in config["runs"]:
        parser.error("--slice-split-seed must select a saved M4Raw paper run")
    args.low, args.high = config["decision_window"]
    args.groups = config["groups"]
    args.threshold = config["threshold"]
    args.temperature_axis = config["temperature_axis"]
    args.additional_r_temperature = config["additional_r_temperature"]
    run(args)


if __name__ == "__main__":
    main()

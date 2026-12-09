from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np

from . import hv_band_energy as horizontal
from .hv_self_imputed import squared
from .native_scores import compact_terms, residual_groups
from .paper import static_action
from .storage import oracle, read, save
from .timing import configurations


def split(seed, test_seed, ncal, ntest):
    cal, pool = np.random.default_rng(seed).permutation(12000).astype(np.int32).reshape(2, 6000)
    positions = np.random.default_rng(test_seed).choice(len(pool), ntest, replace=False)
    return cal[:ncal], pool[positions], cal


def feature_bank(base, residuals, shards, keys, threshold, columns, cache):
    bank = read(base)
    for name in ("source_split", "source_index"):
        expected = [r[name] for r in cache["rows"]]
        np.testing.assert_array_equal(bank[name], np.asarray(expected, dtype=bank[name].dtype))
    prefix = read(residuals)
    if any(prefix[name].shape[0] != len(cache["rows"]) for name in ("one", "two")):
        raise ValueError("Residual bank does not match cache row count")
    maps = {tuple(key): value for key, value in zip(bank["keys"], bank["S"], strict=True)}
    known = {tuple(key): int(value) for key, value in zip(bank["keys"], bank["N"], strict=True)
             if value >= key[1]} if threshold == .003 else {}
    for path in shards:
        shard = read(path)
        for key, value in zip(shard["keys"], shard["S"], strict=True):
            maps.setdefault(tuple(key), value)
        for (row, stage), value in zip(shard["residual_keys"], shard["two"], strict=True):
            if stage >= prefix["two"].shape[1]:
                raise ValueError("Residual shard lies outside the residual bank")
            prefix["two"][row, stage] = value
    profiles = horizontal.geometry(columns)["B"]
    result = {}
    for row, action in sorted(keys):
        key = row, action
        if key not in maps:
            raise ValueError(f"Missing feature for Fashion cache row {row} at action {action}")
        prediction = known.get(key)
        if prediction is None:
            fit = horizontal.predict(prefix["one"][row], prefix["two"][row], profiles, int(action))
            prediction = (fit["N"] if threshold == .003 else
                          horizontal.tail_prediction(fit["a"], fit["beta_index"], fit["gamma"],
                                                     profiles, int(action), threshold)[0])
        result[key] = prediction, maps[key]
    return result


def bandwidth_grid(fixed):
    axis = .0125 * 2. ** np.arange(-4, 5)
    axes = (axis[:1], axis, axis) if fixed else (axis, axis[2:5], axis[3:6])
    return np.array(list(product(*axes)))


def select(native, cal, test, targets, rc_rows, rq, mapping, support, features, fixed, checkpoint,
           workers):
    grid = bandwidth_grid(fixed)
    state = read(checkpoint) if checkpoint.exists() else dict(
        next_config=np.array(0), objective=np.full(mapping.shape, np.inf),
        counts=np.zeros(mapping.shape, np.int32), selected=np.full(mapping.shape, -1, np.int32))
    configs = np.unique(mapping)
    for index in range(int(state["next_config"]), len(configs)):
        config = configs[index]
        q = np.flatnonzero(np.any(mapping == config, axis=1))
        labels = np.flatnonzero(np.any(mapping[q] == config, axis=0))
        cells = np.ix_(q, labels)
        compatible = np.ascontiguousarray(mapping[cells] == config, dtype=np.uint8)
        rc, query_r = rc_rows[config], rq[q]
        hc, sc = zip(*(features[row, r] for row, r in zip(cal, rc, strict=True)))
        hq, sq = zip(*(features[row, r] for row, r in zip(test[q], query_r, strict=True)))
        hc, hq = np.asarray(hc), np.asarray(hq)
        time_cal, time_query, h_cal, h_query = ((x - 5) / 26 for x in (rc, query_r, hc, hq))
        sc, sq = np.asarray(sc, float) / 32, np.asarray(sq, float) / 32
        cc = np.stack(((time_cal[:, None] - time_cal) ** 2,
                       (h_cal[:, None] - h_cal) ** 2, squared(sc, sc)))
        cq = np.stack(((time_cal[:, None] - time_query) ** 2,
                       (h_cal[:, None] - h_query) ** 2, squared(sc, sq)))
        residual = (np.maximum(targets, rc) - hc).astype(np.int32)
        query = (np.maximum(support[labels], query_r[:, None]) - hq[:, None]).astype(np.int32)
        grouped = residual_groups(residual)
        insert = np.searchsorted(grouped[1], query, side="right").astype(np.int32)

        def score(tau):
            inverse = 1 / tau
            terms = compact_terms(cc, inverse, grouped[0], grouped[2])
            objective = np.empty(query.shape)
            counts = np.empty(query.shape, np.int32)
            for start in range(0, len(q), 64):
                batch = slice(start, start + 64)
                log = -np.einsum("kij,k->ij", cq[:, :, batch], inverse)
                objective[batch], counts[batch] = native.evaluate(
                    terms, grouped, residual, log, query[batch], insert[batch], compatible[batch])
            return objective, counts

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for ti, (objective, counts) in enumerate(executor.map(score, grid)):
                better = compatible.astype(bool) & (objective < state["objective"][cells])
                for name, values in (("objective", objective), ("counts", counts), ("selected", ti)):
                    state[name][cells] = np.where(better, values, state[name][cells])
        state["next_config"] = np.array(index + 1)
        save(checkpoint, **state)
        print(f"{checkpoint.stem}: {index + 1}/{len(configs)} configurations", flush=True)
    if np.any(state["selected"] < 0):
        raise ValueError("Incomplete bandwidth selection")
    pvalues = (state["counts"] + 1) / (len(cal) + 1)
    upper = np.max(np.where(pvalues > .1, support, -1), axis=1)
    return dict(stop=np.maximum(np.where(upper < 0, 31, upper), rq), R=rq, pvalues=pvalues,
                temperature=grid[state["selected"]], rank_count=state["counts"])


def predict(cache, config, cal, test, native, inputs, out, workers):
    threshold = config["threshold"]
    loss = cache["loss"]
    model_cal = oracle(loss[cal], threshold)[0]
    low, high = config["decision_window"]
    support = np.arange(low, 32)
    entropy = cache["recon"][:, low, 12].astype(float)
    rc, rq, mapping, groups = configurations(entropy[cal], entropy[test], model_cal,
                                             np.arange(low, high + 1), support, config["groups"],
                                             exact_order_statistics=True)
    keys = {(int(row), int(action)) for times in rc for row, action in zip(cal, times)}
    keys.update(zip(test, rq))
    keys.update((row, low) for row in np.r_[cal, test])
    columns = np.array(sorted(range(32), key=lambda x: (abs(x - 16), x >= 16)))
    features = feature_bank(*inputs, keys, threshold, columns, cache)
    for method, kind in (("raw_static", "raw_loss"), ("model_static", "loss")):
        targets = oracle(cache[kind][cal], threshold)[0]
        yield method, kind, dict(stop=np.full(len(test), static_action(targets, 31)))
    for fixed, method in ((True, "coras_fixed"), (False, "coras")):
        windows = ((np.full((1, len(cal)), low), np.full(len(test), low), np.zeros_like(mapping))
                   if fixed else (rc, rq, mapping))
        outcome = select(native, cal, test, model_cal, *windows, support, features, fixed,
                         out / f"{method}.checkpoint.npz", workers)
        outcome["horizontal"] = np.array([features[row, r][0] for row, r in zip(test, outcome["R"])])
        outcome["early_entropy_group"] = groups
        yield method, "loss", outcome

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from coras.paper import configuration, finish, fingerprint, limit_queries, static_action, summarize
from coras.storage import code_hashes, environment, read, run_directory, save, sha256, write_json
from scripts.mri.fastmri import knee_vertical as knee
from scripts.mri.fastmri.subset_knee_coras_bank import ROLES, read_rows, select


FIELD = {"1.494000": "1.5T", "2.893620": "3T"}


def split(rows, h, entropy, seed, quotas):
    patients = np.array([int(r["patient_group"]) for r in rows])
    fields = np.array([FIELD[r["field_strength"]] for r in rows])
    rng, *sample = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    selected = [[], []]
    for field, quota in quotas.items():
        group = np.unique(patients[fields == field])
        medians = np.array([[np.median(v[patients == p]) for v in (h, entropy)] for p in group])
        match = ((medians - medians.mean(axis=0)) /
                 np.maximum(medians.std(axis=0), 1e-12)).mean(axis=1)
        pairs = group[np.lexsort((group, match))].reshape(-1, 2)
        swap = rng.integers(0, 2, len(pairs))
        for i, side in enumerate((swap, 1 - swap)):
            pool = np.flatnonzero(np.isin(patients, pairs[np.arange(len(pairs)), side]))
            indices, _ = select([rows[j] for j in pool], quota, sample[i])
            selected[i].extend(pool[indices])
    cal, test = [np.sort(part) for part in selected]
    if np.intersect1d(patients[cal], patients[test]).size:
        raise ValueError("Calibration and test patients overlap")
    return cal, test, patients, fields


def compact_distances(bank, extra, common, roles, needed):
    positions = {}
    pixels = 320 ** 2
    count = sum(map(len, needed.values()))
    packed = np.empty((count, pixels), np.uint8)
    values = np.empty((count, 16), np.float32)
    for role, data in roles.items():
        def load_maps(path):
            maps = read(path)
            np.testing.assert_array_equal(maps["row_ids"], data["row_ids"])
            return {int(lines): (maps["bins"], maps["table"], j)
                    for j, lines in enumerate(maps["counts"])}

        available = load_maps(bank / role / "surprisal_maps.npz")
        missing = {int(common[r]) for _, r in needed[role]} - available.keys()
        if missing:
            if extra is None:
                raise ValueError(f"Missing fastMRI maps for counts {sorted(missing)}")
            metadata = json.loads((extra / "metadata.json").read_text())
            if metadata["roles"][role]["trajectory_bank_sha256"] != sha256(bank / role / "trajectories.npz"):
                raise ValueError(f"Supplemental maps do not match the {role} bank")
            supplemental = load_maps(extra / f"{role}.npz")
            available.update({lines: supplemental[lines] for lines in missing})
            del supplemental
        for row, action in sorted(needed[role]):
            pos = positions[role, row, action] = len(positions)
            bins, table, j = available[int(common[action])]
            packed[pos], values[pos] = bins[row, j].ravel(), table[row, j]
        del available, bins, table

    def decode(rows):
        return np.divide(np.take_along_axis(values[rows], packed[rows], axis=1),
                         np.sqrt(pixels), dtype=np.float64)

    blocks = [slice(i, i + 512) for i in range(0, count, 512)]
    norms = np.empty(count)
    matrix = np.empty((count, count))
    for rows in blocks:
        v = decode(rows)
        norms[rows] = np.sum(v * v, axis=1)
    for i, left in enumerate(blocks):
        a = decode(left)
        for right in blocks[:i + 1]:
            block = norms[left, None] + norms[None, right] - 2 * (a @ decode(right).T)
            np.maximum(block, 0, out=block)
            matrix[left, right] = block
            if left != right:
                matrix[right, left] = block.T
    return positions, matrix


def main():
    parser = argparse.ArgumentParser(description="Reproduce one matched-patient fastMRI paper split.")
    for name in ("bank", "forecasts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--extra-maps", type=Path)
    parser.add_argument("--reference-entropy", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = configuration("fastmri_main")
    if args.seed not in config["runs"]:
        parser.error("Seed is outside the paper manifest")
    threshold = config["threshold"]
    rows = [row for role in ROLES for row in read_rows(args.bank / role / "manifest.csv")]
    roles = {role: knee.load_role(args.bank / role) for role in ROLES}
    common = roles["calibration"]["counts"][0]
    common = common[(common > 0) & (common < min(d["supports"].min() for d in roles.values()))]
    lo, hi = np.searchsorted(common, config["decision_window"])
    np.testing.assert_array_equal(common[[lo, hi]], config["decision_window"])
    roles = {role: knee.project(data, common, threshold) for role, data in roles.items()}
    keys = ("row_ids", "lines", "model_target", "model_oracle_lines", "model_loss", "recon_entropy",
            "zero_filled_target", "zero_filled_oracle_lines", "zero_filled_loss")
    pooled = {key: np.concatenate([d[key][:, :len(common)] if key == "recon_entropy" else d[key]
                                   for d in roles.values()]) for key in keys}
    ids = pooled["row_ids"]
    if len(set(ids)) != len(rows) or len(rows) != 2216:
        raise ValueError("The paper pool requires 2,216 distinct held-out slice IDs")
    forecasts = knee.load_horizontal(args.forecasts, args.bank, roles, common, np.arange(lo, hi + 1), threshold)
    horizontal = np.concatenate(list(forecasts.values()))
    cal, test, patients, fields = split(rows, horizontal[:, lo], pooled["recon_entropy"][:, lo],
                                        args.seed, config["field_quotas"])
    for part in (cal, test):
        if len(np.unique(patients[part])) != 29 or len(part) != 1000:
            raise ValueError("Expected 29 patients and 1,000 slices per role")
    test = limit_queries(test, args.query_limit)
    assignment = {role: dict(ids=ids[which].tolist(), patients=np.unique(patients[which]).tolist(),
                              field_counts={f: int((fields[which] == f).sum()) for f in config["field_quotas"]})
                  for role, which in zip(ROLES, (cal, test), strict=True)}
    if args.check:
        print(json.dumps(assignment))
        return
    if args.reference_entropy:
        ref = read(args.reference_entropy)
        np.testing.assert_array_equal(ref["row_ids"], ids)
        entropy = ref["entropy"]
    else:
        entropy = np.concatenate([role["reference_entropy"] for role in roles.values()])
    rc, rq, mapping = knee.timing(pooled["recon_entropy"][cal, lo], pooled["recon_entropy"][test, lo],
                                  pooled["model_target"][cal], np.arange(lo, hi + 1), groups=config["groups"])
    support = np.arange(lo, len(common) + 1)
    mapping = mapping[:, np.clip(support - lo, 0, hi - lo + 1)]
    windows = {"coras_fixed": (np.full((1, len(cal)), lo), np.full(len(test), lo), np.zeros_like(mapping)),
               "coras": (rc, rq, mapping)}
    boundary = len(roles["calibration"]["row_ids"])

    def source(row, action):
        return ("calibration", row, action) if row < boundary else ("test", row - boundary, action)

    needed = {role: set() for role in ROLES}
    for cal_r, test_r, _ in windows.values():
        for sample_ids, decisions in ((cal, cal_r), (test, test_r[None, :])):
            for i, row in enumerate(sample_ids):
                for action in np.unique(decisions[:, i]):
                    role, j, r = source(row, action)
                    needed[role].add((j, r))
    inputs = {"runner": Path(__file__), "vertical": Path(knee.__file__)}
    for role in ROLES:
        for name in ("trajectories.npz", "manifest.csv", "surprisal_maps.npz"):
            inputs[f"{role}/{name}"] = args.bank / role / name
        inputs[f"forecast/{role}"] = args.forecasts / f"{role}.npz"
        if args.extra_maps:
            inputs[f"extra/{role}"] = args.extra_maps / f"{role}.npz"
    inputs["forecast/metadata"] = args.forecasts / "metadata.json"
    if args.extra_maps:
        inputs["extra/metadata"] = args.extra_maps / "metadata.json"
    if args.reference_entropy:
        inputs["reference_entropy"] = args.reference_entropy
    protocol = dict(seed=args.seed, settings={k: v for k, v in config.items() if k != "runs"},
                    inputs=fingerprint(inputs), code=code_hashes(), environment=environment(),
                    query_limit=args.query_limit)
    with run_directory(args.output, protocol, args.resume) as out:
        write_json(out / "split.json", assignment)
        local, distances = compact_distances(args.bank, args.extra_maps, common, roles, needed)
        lines = pooled["lines"][test]
        index = np.arange(len(test))
        reference = np.maximum(pooled["model_oracle_lines"][test], common[lo])
        summary = {}
        for method in ("raw_static", "model_static", *windows):
            kind = "zero_filled" if method == "raw_static" else "model"
            targets = pooled[f"{kind}_target"][cal]
            details = {}
            if method in windows:
                rc, rq, mapping = windows[method]
                positions = {(role, j, r): local[source(row, r)]
                             for role, part, rs in (("calibration", cal, rc), ("test", test, rq[None, :]))
                             for j, row in enumerate(part) for r in np.unique(rs[:, j])}
                details = knee.fit_vertical(targets, support, rc, rq, mapping, positions,
                    distances, method == "coras_fixed", {"calibration": horizontal[cal], "test": horizontal[test]})
                stop = details.pop("stop")
                details.update(decision_lines=common[rq], H=lines[index, horizontal[test, rq]])
            else:
                stop = np.full(len(test), static_action(targets, support[-1]))
            observed = lines[index, stop]
            target = pooled[f"{kind}_oracle_lines"][test]
            data = dict(**details, row_ids=ids[test], patient=patients[test], field=fields[test], stop=stop,
                        stop_lines=observed, target=pooled[f"{kind}_target"][test], target_lines=target,
                        supports=lines[:, -1], true_entropy=entropy[test],
                        has_hit=np.ones(len(test), dtype=bool),
                        covered=observed >= target, success=pooled[f"{kind}_loss"][test, stop] <= threshold,
                        sampling=observed / lines[:, -1], excess=(observed - reference) / lines[:, -1],
                        entropy_group=np.searchsorted(config["plot_edges"], entropy[test], side="right"))
            save(out / f"{method}.npz", **data)
            summary[method] = summarize(data)
        finish(out, summary)


if __name__ == "__main__":
    main()

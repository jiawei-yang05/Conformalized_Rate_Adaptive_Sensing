"""Sample a volume-stratified or slice-shuffled fastMRI trajectory subset."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROLES = ("calibration", "test")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(rows, size, rng):
    volumes = defaultdict(list)
    for i, row in enumerate(rows):
        volumes[row["relative_path"]].append(i)
    groups = [sorted(volumes[name], key=lambda i: int(rows[i]["slice_index"])) for name in sorted(volumes)]
    if not len(groups) <= size <= len(rows):
        raise ValueError("Choose a subset size that can include every volume.")
    sizes = np.array([len(group) for group in groups])
    ideal = size * sizes / len(rows)
    quota = np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - quota), kind="stable")
    quota[order[:size - quota.sum()]] += 1
    if np.any(quota == 0) or np.any(quota > sizes):
        raise ValueError("Volume allocation cannot meet the requested sample size.")
    sampled = [int(rng.choice(depth_bin)) for group, n in zip(groups, quota) for depth_bin in np.array_split(group, n)]
    return np.asarray(sorted(sampled), dtype=np.int32), len(groups)


def subset_role(source, output, size, rng):
    rows = read_rows(source / "manifest.csv")
    indices, n_volumes = select(rows, size, rng)
    ids = [int(row["image_id"]) for row in rows]
    output.mkdir()
    write_rows(output / "manifest.csv", [rows[i] for i in indices])
    with np.load(source / "trajectories.npz", allow_pickle=False) as bank:
        np.testing.assert_array_equal(bank["row_ids"], ids)
        selected = {key: bank[key][indices] for key in bank.files if key != "threshold_mse"}
        np.savez_compressed(output / "trajectories.npz", threshold_mse=bank["threshold_mse"], **selected)
    with np.load(source / "surprisal_maps.npz", allow_pickle=False) as maps:
        np.testing.assert_array_equal(maps["row_ids"], ids)
        np.savez_compressed(output / "surprisal_maps.npz", row_ids=selected["row_ids"], counts=maps["counts"],
                            table=maps["table"][indices], bins=maps["bins"][indices])
    patients = {rows[i]["patient_group"] for i in indices}
    if patients != {row["patient_group"] for row in rows}:
        raise ValueError("Subset lost a patient group.")
    return patients, {"slices": len(indices), "patients": len(patients), "volumes": n_volumes,
                      "observed_stages": int(selected["valid"].sum())}


def select_shuffled(source, output, size, seed):
    sources = {role: read_rows(source / role / "manifest.csv") for role in ROLES}
    pooled = [(role, i, row) for role, rows in sources.items() for i, row in enumerate(rows)]
    if 2 * size > len(pooled) or len({row["image_id"] for _, _, row in pooled}) != len(pooled):
        raise ValueError("Need enough unique held-out slices to shuffle.")
    draw = np.random.default_rng(seed).permutation(len(pooled))[:2 * size]
    trajectories = {role: np.load(source / role / "trajectories.npz", allow_pickle=False) for role in ROLES}
    widths = {role: data["valid"].shape[1] for role, data in trajectories.items()}
    patients, volumes, stats = {}, {}, {}
    for i, dest_role in enumerate(ROLES):
        chosen = [pooled[j] for j in sorted(draw[i * size:(i + 1) * size])]
        picked = {role: np.array([j for origin, j, _ in chosen if origin == role], dtype=np.int32) for role in ROLES}
        rows = [dict(row, split=dest_role, source_split=origin) for origin, _, row in chosen]
        dest = output / dest_role
        dest.mkdir()
        write_rows(dest / "manifest.csv", rows)
        steps = max(widths.values())
        selected = {}
        for key in trajectories[ROLES[0]].files:
            if key == "threshold_mse":
                selected[key] = trajectories[ROLES[0]][key]
                continue
            parts = []
            for role in ROLES:
                part = trajectories[role][key][picked[role]]
                if part.ndim == 2 and key != "support_bounds" and part.shape[1] < steps:
                    fill = np.nan if np.issubdtype(part.dtype, np.floating) else 0
                    part = np.pad(part, ((0, 0), (0, steps - part.shape[1])), constant_values=fill)
                parts.append(part)
            selected[key] = np.concatenate(parts)
        np.testing.assert_array_equal(selected["row_ids"], [int(row["image_id"]) for row in rows])
        np.savez_compressed(dest / "trajectories.npz", **selected)

        parts = {key: [] for key in ("row_ids", "bins", "table")}
        map_counts = None
        for role in ROLES:
            with np.load(source / role / "surprisal_maps.npz", allow_pickle=False) as maps:
                np.testing.assert_array_equal(maps["row_ids"], [int(row["image_id"]) for row in sources[role]])
                if map_counts is None:
                    map_counts = maps["counts"]
                np.testing.assert_array_equal(map_counts, maps["counts"])
                for key in parts:
                    parts[key].append(maps[key][picked[role]])
        maps = {key: np.concatenate(values) for key, values in parts.items()}
        np.testing.assert_array_equal(maps["row_ids"], selected["row_ids"])
        np.savez_compressed(dest / "surprisal_maps.npz", counts=map_counts, **maps)
        del parts, maps
        patients[dest_role] = {row["patient_group"] for row in rows}
        volumes[dest_role] = {row["relative_path"] for row in rows}
        stats[dest_role] = {"slices": len(rows), "patients": len(patients[dest_role]), "volumes": len(volumes[dest_role]),
                            "from_original_roles": {role: len(picked[role]) for role in ROLES},
                            "observed_stages": int(selected["valid"].sum())}
        print(f"{dest_role}: {stats[dest_role]}", flush=True)
    for data in trajectories.values():
        data.close()
    return stats, {"patients": len(patients[ROLES[0]] & patients[ROLES[1]]),
                   "volumes": len(volumes[ROLES[0]] & volumes[ROLES[1]])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slices", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--shuffle-slices", action="store_true", help="Pool old held-out roles, then randomly allocate slices.")
    args = parser.parse_args()
    raw = (args.source / "metadata.json").read_bytes()
    source = json.loads(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {key: source[key] for key in ("threshold_mse", "checkpoint_sha256", "split_manifest_sha256",
                                             "sampling_grid", "split_unit", "normalization", "scale_floor", "map_counts")}
    if "reference_entropy_definition" in source:
        metadata["reference_entropy_definition"] = source["reference_entropy_definition"]
    metadata.update(source_metadata_sha256=hashlib.sha256(raw).hexdigest(), seed=args.seed)
    if args.shuffle_slices:
        if args.slices <= 0 or source["split_unit"] != "patient_id":
            parser.error("Slice shuffling needs a positive sample size and an original patient-disjoint bank.")
        roles, overlap = select_shuffled(args.source, args.output, args.slices, args.seed)
        metadata.update(roles=roles, split_unit="slice", overlap=overlap,
                        sampling="Random permutation of the pooled original calibration and test slices, without replacement")
    else:
        selected, roles = {}, {}
        for role, seed in zip(ROLES, np.random.SeedSequence(args.seed).spawn(2)):
            selected[role], roles[role] = subset_role(args.source / role, args.output / role, args.slices,
                                                     np.random.default_rng(seed))
            print(f"{role}: {roles[role]}", flush=True)
        if selected["calibration"] & selected["test"]:
            raise ValueError("Calibration and test patients overlap.")
        metadata.update(roles=roles,
                        sampling="Within each fixed patient role: proportional per-volume quotas and one seeded draw per slice-depth bin")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

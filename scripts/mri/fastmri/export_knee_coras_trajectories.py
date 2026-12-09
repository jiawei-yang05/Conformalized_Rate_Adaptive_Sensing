"""Export CoRAS trajectories from the patient-grouped fastMRI checkpoint."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from knee_inference import load_model, mse, predict, verified_roles
from reference_entropy import REFERENCE_ENTROPY_DEFINITION, reference_entropy
from run_knee_mixed_grid import START4_GRID, prepare_path, stage_counts
from run_knee_pilot import get_device, positive_int, read_manifest_rows, write_completion, write_manifest_rows


THRESHOLD = 0.0045
MAP_RANGE = (24, 80)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slice_key(row):
    return row["relative_path"], int(row["slice_index"])


def select_rows(split, expected_hash):
    roles = verified_roles(split / "all_slices.csv", expected_hash)
    file_roles = {}
    patients = {}
    for role in ("train", "calibration", "test"):
        for row in read_manifest_rows(split / f"{role}_files.csv"):
            path, patient = row["relative_path"], row["patient_id"]
            if not patient or patients.setdefault(patient, role) != role or path in file_roles:
                raise ValueError("Expected a disjoint patient split and unique H5 paths.")
            file_roles[path] = role, patient, int(row["width"])

    test = read_manifest_rows(split / "test_slices.csv")
    calibration = read_manifest_rows(split / "calibration_slices.csv")
    selected = {"calibration": calibration, "test": sorted(test, key=slice_key)}
    checks = {role: defaultdict(int) for role in selected}
    patient_groups = {patient: i for i, patient in enumerate(sorted(patients))}
    for role, rows in selected.items():
        keys = [slice_key(row) for row in rows]
        if len(keys) != len(set(keys)) or any(roles.get(key) != role for key in keys):
            raise ValueError(f"Expected distinct {role} rows from the original manifest.")
        if set(keys) != {key for key, value in roles.items() if value == role}:
            raise ValueError(f"The role manifest does not contain the complete {role} split.")
        for row in rows:
            file_role, patient, width = file_roles[row["relative_path"]]
            if file_role != role or row["split"] != role:
                raise ValueError(f"Sample role disagrees with file membership for {slice_key(row)}.")
            row["patient_group"] = patient_groups[patient]
            row["encoded_width"] = width
            checks[role][patient] += 1
        if set(checks[role]) != {p for p in patients if patients[p] == role}:
            raise ValueError(f"Missing patients in the {role} selection.")
    return selected


def entropy_features(images):
    # Clip only for the entropy features. Scoring keeps the original checkpoint scale.
    bins = np.minimum((np.clip(images, 0, 1) * 16).astype(np.uint8), 15)
    tables = np.zeros((len(bins), 16), dtype=np.float32)
    entropy = np.empty(len(bins), dtype=np.float32)
    for i, image in enumerate(bins):
        p = np.bincount(image.ravel(), minlength=16) / image.size
        positive = p > 0
        tables[i, positive] = -np.log(p[positive]) / np.log(16)
        entropy[i] = p @ tables[i]
    return bins, tables, entropy


@torch.inference_mode()
def replay(rows, args, model, config, device, role, map_counts, bins_file):
    step_limit = len(config["line_counts"]) + 1
    shape = (len(rows), step_limit)
    values = {name: np.full(shape, np.nan, dtype=np.float32) for name in (
        "fractions", "mse_model", "mse_zero_filled", "band_energy", "recon_entropy",
        "zero_fill_entropy", "adjacent_recon_mse",
    )}
    values.update(counts=np.zeros(shape, dtype=np.int32), valid=np.zeros(shape, dtype=bool),
                  intensity_scale=np.empty(len(rows)), support_bounds=np.empty((len(rows), 2), dtype=np.int32),
                  target_entropy=np.empty(len(rows), dtype=np.float32), reference_entropy=np.empty(len(rows)))
    side = config["size"]
    map_bins = np.memmap(bins_file, mode="w+", dtype=np.uint8, shape=(len(rows), len(map_counts), side, side))
    map_tables = np.empty((len(rows), len(map_counts), 16), dtype=np.float32)
    for i, row in enumerate(rows):
        raw, target, fractions, counts, energy, bounds, scale = prepare_path(args.h5_root, row, config)
        np.testing.assert_array_equal(counts, stage_counts(config, counts[-1]))
        raw, target = raw.to(device), target.to(device)
        recon = predict(model, raw, fractions, device, args.batch_size)
        torch.testing.assert_close(recon[-1], raw[-1], atol=0, rtol=0)
        slot = np.searchsorted(counts, map_counts)
        np.testing.assert_array_equal(counts[slot], map_counts)
        bins, tables, entropy = entropy_features(recon.cpu().numpy())
        map_bins[i], map_tables[i] = bins[slot], tables[slot]
        target_image = target.cpu().numpy()
        values["target_entropy"][i] = entropy_features(target_image[None])[2][0]
        # The target is already divided by the four-line scale, which cancels in self-normalization.
        values["reference_entropy"][i] = reference_entropy(target_image, scale_floor=1e-8 / scale)
        for name, item in (
            ("counts", counts), ("fractions", fractions), ("valid", True), ("band_energy", energy),
            ("mse_model", mse(recon, target)), ("mse_zero_filled", mse(raw, target)),
            ("recon_entropy", entropy), ("zero_fill_entropy", entropy_features(raw.cpu().numpy())[2]),
        ):
            values[name][i, :len(counts)] = item
        values["adjacent_recon_mse"][i, 1:len(counts)] = mse(recon[1:], recon[:-1])
        values["support_bounds"][i] = bounds
        values["intensity_scale"][i] = scale
        if (i + 1) % 100 == 0 or i + 1 == len(rows):
            print(f"{role}: {i + 1}/{len(rows)} slices", flush=True)

    last = values["valid"].sum(axis=1) - 1
    steps = slice(0, int(last.max()) + 1)
    values = {k: v[:, steps] if v.shape == shape else v for k, v in values.items()}
    n = np.arange(len(rows))
    np.testing.assert_array_equal(values["fractions"][n, last], 1)
    supports = np.diff(values["support_bounds"], axis=1)[:, 0]
    np.testing.assert_array_equal(values["counts"][n, last], supports)
    valid = values["valid"]
    for name in ("fractions", "mse_model", "mse_zero_filled", "band_energy", "recon_entropy", "zero_fill_entropy"):
        if not np.isfinite(values[name][valid]).all():
            raise ValueError(f"Nonfinite valid entries in {name}.")
    for name in ("model", "zero_filled"):
        hits = (values[f"mse_{name}"] <= THRESHOLD) & valid
        values[f"first_hit_index_{name}"] = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
    widths = np.array([row["encoded_width"] for row in rows], dtype=np.int32)
    return (dict(values, supports=supports, encoded_width=widths, threshold_mse=np.float64(THRESHOLD)),
            dict(counts=map_counts, bins=map_bins, table=map_tables))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("h5-root", "split", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--map-range", type=positive_int, nargs=2, metavar=("FIRST", "LAST"), default=MAP_RANGE,
                        help="Inclusive line-count bounds for retaining pixel-level entropy maps.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    model, config = load_model(args.checkpoint, device)
    digest = sha256(args.checkpoint)
    if config["sampling_grid"] != START4_GRID or config["size"] != 320:
        raise ValueError("Expected the four-line-start, 320-pixel reconstruction checkpoint.")
    map_min, map_max = args.map_range
    map_counts = np.array([n for n in config["line_counts"] if map_min <= n <= map_max], dtype=np.int32)
    if not len(map_counts) or (map_counts[0], map_counts[-1]) != (map_min, map_max):
        parser.error("Both map range bounds must be stages of the checkpoint grid.")
    rows = select_rows(args.split, config["manifest_sha256"])
    args.output.mkdir(parents=True, exist_ok=False)
    role_records = {}
    for role, sample in rows.items():
        dest = args.output / role
        dest.mkdir()
        row_ids = np.array([int(row["image_id"]) for row in sample], dtype=np.int32)
        with tempfile.TemporaryFile(dir=dest) as bins_file:
            values, maps = replay(sample, args, model, config, device, role, map_counts, bins_file)
            np.savez_compressed(dest / "surprisal_maps.npz", row_ids=row_ids, **maps)
            del maps
        write_manifest_rows(dest / "manifest.csv", sample)
        np.savez_compressed(dest / "trajectories.npz", row_ids=row_ids, **values)
        role_records[role] = {"slices": len(sample), "patients": len({row["patient_group"] for row in sample}),
                              "observed_stages": int(values["valid"].sum())}

    write_completion(args.output, {
        "threshold_mse": THRESHOLD, "checkpoint_sha256": digest,
        "split_manifest_sha256": config["manifest_sha256"], "sampling_grid": config["sampling_grid"],
        "reference": "reconstruction_esc", "normalization": "first four-line P99.5 with frozen training floor",
        "scale_floor": config["scale_floor"], "split_unit": "patient_id", "roles": role_records,
        "test_sample": "all held-out test slices",
        "maps": "16-bin clipped-intensity pixel surprisal; map = table[bins] per slice and stage",
        "reference_entropy_definition": REFERENCE_ENTROPY_DEFINITION,
        "map_counts": map_counts.tolist(), "band_energy": "sum of squared native k-space magnitude added at this stage",
        "first_hit": "zero-based native-grid stage index, -1 means never attained",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "wall_seconds": round(time.perf_counter() - start, 3),
    })


if __name__ == "__main__":
    main()

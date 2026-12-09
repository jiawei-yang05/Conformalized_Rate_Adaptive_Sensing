"""Export observable one- and two-step residuals on fastMRI's native k-space grid."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from knee_inference import load_model, predict
from export_knee_coras_trajectories import entropy_features, sha256
from run_knee_mixed_grid import START4_GRID, stage_counts
from run_knee_pilot import get_device, positive_int, read_manifest_rows, write_completion

from mri.fastmri_io import read_fastmri_slice
from mri.masks import build_nested_cartesian_order
from mri.ops import center_crop_2d, centered_fft2, centered_ifft2


OBSERVATION = "native complex residual on the newly acquired band; previous crop magnitude correction lifted with observed phase"
NORMALIZATION = "four-line checkpoint intensity scale and 320x320 Parseval area"
CACHE_FIELDS = ("supports", "support_bounds", "width", "height", "one_step", "two_step", "acquired_band")


def read_cached_bands(paths, digest, max_lines):
    by_slice = {}
    for path in paths:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if (metadata["checkpoint_sha256"], metadata["max_lines"], metadata["observation"], metadata["normalization"]) != (
            digest, max_lines, OBSERVATION, NORMALIZATION
        ):
            raise ValueError(f"Cached Horizontal observations are incompatible: {path}.")
        for role in metadata["roles"]:
            with np.load(path / f"{role}.npz", allow_pickle=False) as data:
                if data["counts"][-1] != max_lines:
                    raise ValueError(f"Cached prefix ends at a different line count: {path}.")
                columns = [data[k] for k in CACHE_FIELDS]
                for key, *record in zip(data["row_ids"], *columns):
                    if key in by_slice:
                        for old, current in zip(by_slice[key], record):
                            np.testing.assert_allclose(old, current, rtol=1e-5, atol=1e-9, equal_nan=True)
                    else:
                        by_slice[key] = record
    return by_slice


@torch.inference_mode()
def visible_bands(observed, columns, width, counts, support, model, config, device, batch_size):
    """All model inputs at a given stage use only the columns acquired by that stage."""
    height = observed.shape[0]
    size = config["size"]
    prefix = torch.arange(len(columns))[None] < torch.from_numpy(counts)[:, None]
    native = torch.zeros((len(counts), height, width), dtype=observed.dtype)
    native[:, :, columns] = observed * prefix[:, None]
    complex_crop = center_crop_2d(centered_ifft2(native), (size, size))
    magnitude = complex_crop.abs()
    scale = max(float(np.quantile(magnitude[0].numpy(), .995)), config["scale_floor"])
    raw = magnitude / scale
    fractions = counts.astype(np.float32) / support
    reconstruction = predict(model, raw.to(device), fractions, device, batch_size).cpu()

    # The zero-filled complex image has zero coefficients on later bands.
    # Only its magnitude correction contributes to a forecast for those bands.
    phase = torch.polar(torch.ones_like(magnitude), complex_crop.angle())
    delta = (reconstruction - raw) * phase
    top, left = (height - size) // 2, (width - size) // 2
    correction = centered_fft2(F.pad(delta, (left, width - size - left, top, height - size - top)))
    one = np.full(len(counts), np.nan, dtype=np.float64)
    two = np.full_like(one, np.nan)
    raw_band = np.empty_like(one)
    edges = np.r_[0, counts]
    for step, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        acquired = observed[:, start:end] / scale
        raw_band[step] = float(acquired.abs().square().sum()) / size**2
        new_columns = columns[start:end]
        if step >= 1:
            one[step] = float((acquired - correction[step - 1][:, new_columns]).abs().square().sum()) / size**2
        if step >= 2:
            two[step] = float((acquired - correction[step - 2][:, new_columns]).abs().square().sum()) / size**2
    entropy = entropy_features(reconstruction.numpy())[2]
    return one, two, raw_band, scale, entropy


def geometry(encoding, width):
    lo, hi, center = encoding.padding_left, encoding.padding_right, encoding.phase_encoding_center
    if lo is None or hi is None or center is None or not lo <= center <= hi:
        raise ValueError("Invalid phase-encoding limits.")
    shift = width // 2 - center
    return shift + lo, shift + hi + 1


def export_role(args, dest, role, model, config, device, cached):
    rows = read_manifest_rows(args.bank / role / "manifest.csv")
    if args.smoke:
        rows = rows[:args.smoke]
    path = args.bank / role / "trajectories.npz"
    with np.load(path, allow_pickle=False) as fs:
        bank = {key: fs[key][:len(rows)] for key in (
            "row_ids", "counts", "supports", "support_bounds", "encoded_width", "intensity_scale", "band_energy", "recon_entropy",
        )}
    np.testing.assert_array_equal(bank["row_ids"], [int(row["image_id"]) for row in rows])
    counts = np.array([n for n in config["line_counts"] if n <= args.max_lines], dtype=np.int32)
    if not len(counts) or counts[-1] != args.max_lines or args.max_lines >= bank["supports"].min():
        raise ValueError("Maximum line count must be a common nonterminal stage.")
    np.testing.assert_array_equal(bank["counts"][:, :len(counts)], np.tile(counts, (len(rows), 1)))
    one, two, raw_band = np.empty((3, len(rows), len(counts)), dtype=np.float64)
    height = np.empty(len(rows), dtype=np.int32)
    max_entropy_delta = 0.0
    reused = 0
    prefix_checked = False
    for i, row in enumerate(rows):
        scale = bank["intensity_scale"][i]
        native_energy = bank["band_energy"][i, :len(counts)] / (scale**2 * config["size"]**2)
        key = bank["row_ids"][i]
        if key in cached:
            support, bounds, width, height[i], one[i], two[i], raw_band[i] = cached[key]
            np.testing.assert_array_equal([support, *bounds, width],
                                          [bank["supports"][i], *bank["support_bounds"][i], bank["encoded_width"][i]])
            np.testing.assert_allclose(raw_band[i], native_energy, rtol=2e-5, atol=1e-10)
            reused += 1
            continue
        sample = read_fastmri_slice(args.h5_root / row["relative_path"], int(row["slice_index"]), read_reconstruction=False)
        kspace = torch.from_numpy(sample["kspace"][0])
        height[i], width = kspace.shape
        left, right = geometry(sample["encoding"], width)
        if len(sample["kspace"]) != 1 or not 0 <= left < right <= width:
            raise ValueError("Expected valid single-coil k-space geometry.")
        np.testing.assert_array_equal([left, right, width], [*bank["support_bounds"][i], bank["encoded_width"][i]])
        support = right - left
        order = build_nested_cartesian_order(width, order_mode="low_to_high")
        columns = order[(left <= order) & (order < right)][:counts[-1]]
        assert len(columns) == counts[-1] and stage_counts(config, support)[:len(counts)] == counts.tolist()
        observed = kspace[:, columns]
        one[i], two[i], raw_band[i], scale, entropy = visible_bands(
            observed, columns, width, counts, support, model, config, device, args.batch_size)
        np.testing.assert_allclose(scale, bank["intensity_scale"][i], rtol=2e-6, atol=1e-12)
        np.testing.assert_allclose(raw_band[i], native_energy, rtol=2e-5, atol=1e-10)
        max_entropy_delta = max(max_entropy_delta, float(np.max(np.abs(entropy - bank["recon_entropy"][i, :len(counts)]))))
        if not prefix_checked:
            check = len(counts) // 2
            earlier = visible_bands(observed[:, :counts[check - 1]], columns[:counts[check - 1]], width,
                                    counts[:check], support, model, config, device, args.batch_size)
            for observed_prefix, complete in zip(earlier[:3], (one[i], two[i], raw_band[i])):
                np.testing.assert_allclose(observed_prefix, complete[:check], rtol=1e-5, atol=1e-9)
            prefix_checked = True
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"{role}: {i + 1}/{len(rows)} residual paths", flush=True)
    assert np.isfinite(one[:, 1:]).all() and np.isfinite(two[:, 2:]).all()
    if max_entropy_delta > .002:
        raise ValueError(f"Reconstruction entropy no longer matches the staged bank: {max_entropy_delta}.")
    np.savez_compressed(dest / f"{role}.npz", row_ids=bank["row_ids"], counts=counts, one_step=one,
                        two_step=two, acquired_band=raw_band, supports=bank["supports"],
                        support_bounds=bank["support_bounds"], width=bank["encoded_width"], height=height)
    print(f"{role}: {len(rows)} complete, {reused} reused", flush=True)
    return {"slices": len(rows), "reused_slices": reused, "entropy_max_abs_difference": max_entropy_delta,
            "trajectory_bank_sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("bank", "output", "checkpoint", "h5-root"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--max-lines", type=positive_int, default=80)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--smoke", type=positive_int, help="Only replay this many calibration slices.")
    parser.add_argument("--reuse-bands", type=Path, action="append", default=[], help="Reuse verified prior prefixes by slice ID.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    model, config = load_model(args.checkpoint, device)
    metadata = json.loads((args.bank / "metadata.json").read_text(encoding="utf-8"))
    digest = sha256(args.checkpoint)
    if config["sampling_grid"] != START4_GRID or config["size"] != 320 or digest != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint and the four-line-start trajectory bank do not match.")
    args.output.mkdir(parents=True, exist_ok=False)
    roles = ("calibration",) if args.smoke else ("calibration", "test")
    cached = read_cached_bands(args.reuse_bands, digest, args.max_lines)
    stats = {role: export_role(args, args.output, role, model, config, device, cached) for role in roles}
    write_completion(args.output, {"checkpoint_sha256": digest, "roles": stats, "max_lines": args.max_lines,
                                  "observation": OBSERVATION, "normalization": NORMALIZATION,
                                  "reuse_metadata_sha256": [sha256(path / "metadata.json") for path in args.reuse_bands],
                                  "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                                  "wall_seconds": round(time.perf_counter() - start, 3)})


if __name__ == "__main__":
    main()

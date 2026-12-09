"""Replay selected fastMRI stages to supplement a frozen entropy-map bank."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from knee_inference import load_model, mse, predict
from export_knee_coras_trajectories import entropy_features, sha256
from run_knee_mixed_grid import START4_GRID, prepare_path
from run_knee_pilot import get_device, positive_int, write_completion
from subset_knee_coras_bank import ROLES, read_rows


@torch.inference_mode()
def replay(args, model, config, device, role, counts):
    source = args.bank / role
    rows = read_rows(source / "manifest.csv")
    side = config["size"]
    bins = np.empty((len(rows), len(counts), side, side), dtype=np.uint8)
    table = np.empty((len(rows), len(counts), 16), dtype=np.float32)
    entropy = np.empty(table.shape[:2], dtype=np.float32)
    loss = np.empty_like(entropy)
    for first in range(0, len(rows), args.batch_size):
        batch = rows[first:first + args.batch_size]
        raw, target, rates = [], [], []
        for row in batch:
            images, reference, fractions, native, *_ = prepare_path(args.h5_root, row, config, counts.tolist())
            np.testing.assert_array_equal(native[:len(counts)], counts)
            raw.append(images[:len(counts)])
            target.append(reference.expand(len(counts), -1, -1))
            rates.append(fractions[:len(counts)])
        reconstruction = predict(model, torch.cat(raw).to(device), np.concatenate(rates), device, args.batch_size)
        image_bins, tables, entropies = entropy_features(reconstruction.cpu().numpy())
        sl = slice(first, first + len(batch))
        bins[sl] = image_bins.reshape(bins[sl].shape)
        table[sl] = tables.reshape(table[sl].shape)
        entropy[sl] = entropies.reshape(entropy[sl].shape)
        loss[sl] = mse(reconstruction, torch.cat(target).to(device)).reshape(loss[sl].shape)
        if (first // args.batch_size + 1) % 25 == 0 or sl.stop == len(rows):
            print(f"{role}: {sl.stop}/{len(rows)} slices", flush=True)
    ids = np.asarray([int(row["image_id"]) for row in rows], dtype=np.int32)
    trajectories = source / "trajectories.npz"
    with np.load(trajectories, allow_pickle=False) as cached:
        np.testing.assert_array_equal(ids, cached["row_ids"])
        slots = np.searchsorted(cached["counts"][0, cached["valid"][0]], counts)
        np.testing.assert_array_equal(cached["counts"][:, slots], np.broadcast_to(counts, entropy.shape))
        expected = cached["recon_entropy"][:, slots]
        np.testing.assert_allclose(entropy, expected, rtol=0, atol=.002)
        np.testing.assert_allclose(loss, cached["mse_model"][:, slots], rtol=2e-4, atol=2e-7)
    np.savez_compressed(args.output / f"{role}.npz", row_ids=ids, counts=counts, bins=bins, table=table)
    return dict(trajectory_bank_sha256=sha256(trajectories), slices=len(rows),
                max_entropy_difference=float(np.abs(expected - entropy).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "h5-root", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lines", type=positive_int, nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(2)
    device = get_device(args.device)
    model, config = load_model(args.checkpoint, device)
    digest = sha256(args.checkpoint)
    archive = json.loads((args.bank / "metadata.json").read_text(encoding="utf-8"))
    if digest != archive["checkpoint_sha256"] or config["sampling_grid"] != START4_GRID:
        raise ValueError("Expected the four-line-start checkpoint used by the source trajectory bank.")
    counts = np.asarray(sorted(set(args.lines)), dtype=np.int32)
    if not set(counts).issubset(config["line_counts"]):
        parser.error("Every requested line count must be a stage of the checkpoint grid.")
    args.output.mkdir(parents=True, exist_ok=False)
    roles = {role: replay(args, model, config, device, role, counts) for role in ROLES}
    write_completion(args.output, dict(checkpoint_sha256=digest, counts=counts.tolist(), roles=roles,
                                       device=str(device), seconds=time.perf_counter() - start))


if __name__ == "__main__":
    main()

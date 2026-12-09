import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from conditioning import build_conditioned_observation
from unet import UNet
from coras.hv_band_energy import visible_residuals
from coras.storage import load_cache, local_path, save, sha256, write_json


def surprisal(image):
    bins = np.minimum((np.clip(image, 0, 1) * 16).astype(np.int16), 15).ravel()
    hist = np.bincount(bins, minlength=16).astype(float)
    return (-np.log((hist / hist.sum())[bins]) / np.log(16)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Export the observed-prefix features for the Fashion paper.")
    for name in ("cache", "data-root", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Generate features for a small subset for testing.")
    args = parser.parse_args()
    stored = load_cache(args.cache)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if (config.get("condition_mode", "none") != "none" or config["mri_order"] != "low_to_high"
            or config["physics_mode"] != "mri"):
        raise ValueError("Expected the unconditioned low-to-high Fashion checkpoint")
    torch.set_num_threads(args.threads)
    torch.backends.mkldnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    model = UNet(config["in_channels"], config["out_channels"], bilinear=True).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    columns = np.array(sorted(range(32), key=lambda x: (abs(x - 16), x >= 16)))
    if args.limit is not None and not 0 < args.limit <= len(stored["rows"]):
        parser.error("Limit is outside the input cache")
    rows = stored["rows"][:args.limit]
    keys = np.array([(i, r) for i in range(len(rows)) for r in range(3, 13)], np.int32)
    maps = np.empty((len(keys), 1024), np.float32)
    one = np.full((len(rows), 32), np.nan)
    two = one.copy()
    with torch.inference_mode():
        for i, row in enumerate(rows):
            with Image.open(local_path(args.data_root, row["target_relpath"])) as image:
                clean = torch.from_numpy(np.array(image.convert("L"), np.float32) / 255).unsqueeze(0)
            trajectory = torch.load(local_path(args.data_root, row["trajectory_relpath"]),
                                    map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(trajectory.numpy(), columns)
            x = torch.stack([build_conditioned_observation(clean, trajectory, (t + 1) / 32)[0]
                             for t in range(13)]).to(device)
            recon = model(x).clamp(0, 1)[:, 0].cpu().numpy()
            target = clean[0].numpy().astype(float)
            np.testing.assert_allclose(np.mean((target - recon) ** 2, axis=(1, 2)), stored["loss"][i, :13],
                                       atol=1e-7, rtol=1e-5)
            spectral = np.fft.fftshift(np.fft.fft2(target, norm="ortho"))
            forecast = np.fft.fftshift(np.fft.fft2(recon[:12].astype(float), norm="ortho"), axes=(-2, -1))
            one[i, :13], two[i, :13] = visible_residuals(spectral[:, columns[:13]], forecast, columns)
            maps[i * 10:(i + 1) * 10] = [surprisal(image) for image in recon[3:]]
    identity = dict(source_split=np.array([r["source_split"] for r in rows]),
                    source_index=np.array([int(r["source_index"]) for r in rows]))
    args.output.mkdir(parents=True)
    save(args.output / "bank.npz", keys=keys, S=maps, N=np.full(len(keys), -1, np.int32), **identity)
    save(args.output / "residual_prefixes.npz", one=one, two=two, **identity)
    write_json(args.output / "protocol.json", dict(cache=stored["hashes"], checkpoint=sha256(args.checkpoint),
                                                   rows=len(rows), device=str(device)))


if __name__ == "__main__":
    main()

import hashlib

import torch

from run_knee_pilot import KneeResidualCNN, read_manifest_rows


def verified_roles(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Split manifest SHA-256 differs from the checkpoint: {path}.")
    rows = read_manifest_rows(path)
    roles = {(row["relative_path"], int(row["slice_index"])): row["split"] for row in rows}
    if len(roles) != len(rows):
        raise ValueError(f"The split manifest contains duplicate slice keys: {path}.")
    return roles


def load_model(checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = KneeResidualCNN(payload["unet_width"]).to(device).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, payload["config"]


def predict(model, images, fractions, device, batch_size):
    rates = torch.from_numpy(fractions).to(device)
    results = []
    for start in range(0, len(images), batch_size):
        end = min(start + batch_size, len(images))
        indices = torch.arange(start, start + batch_size, device=device).clamp_max(end - 1)
        prediction = model(images[indices, None], rates[indices])[:end - start, 0]
        results.append(prediction.clamp_min(0))
    return torch.cat(results)


def mse(images, target):
    return (images - target).square().mean(dim=(-2, -1)).cpu().numpy()

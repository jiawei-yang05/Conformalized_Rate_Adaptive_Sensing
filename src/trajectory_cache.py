from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import datasets as tv_datasets

current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from conditioning import build_conditioned_stack
from unet import UNet


def make_study_dir(project_root: Path, tag: str) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = project_root / "results" / "trajectory_studies" / f"{timestamp}_{tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_json(path: Path, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_manifest_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_fashion_evaluation_split(
    manifest_rows: list[dict[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    def select(source_split: str, start: int, stop: int) -> np.ndarray:
        selected = sorted(
            (
                int(row["source_index"]),
                row_index,
            )
            for row_index, row in enumerate(manifest_rows)
            if row.get("source_split") == source_split
            and start <= int(row.get("source_index", -1)) < stop
        )
        source_indices = [source_index for source_index, _ in selected]
        if source_indices != list(range(start, stop)):
            raise ValueError(f"Missing or duplicated Fashion-MNIST {source_split}[{start}:{stop}] rows.")
        return np.asarray([row_index for _, row_index in selected], dtype=np.int32)

    calibration = np.concatenate(
        [
            select("train", 50000, 52000),
            select("test", 0, 4000),
        ]
    )
    test = select("test", 4000, 10000)
    return calibration, test


def write_markdown(path: Path, content: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def load_model(project_root: Path, exp_name: str, device: torch.device) -> tuple[UNet, Path, dict[str, Any]]:
    exp_dir = project_root / "experiments" / exp_name
    checkpoints = sorted(
        list(exp_dir.glob("checkpoint_epoch*.pth")),
        key=lambda item: int(item.stem.split("epoch")[-1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found in {exp_dir}")

    model_path = checkpoints[-1]
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint["config"]

    model = UNet(
        n_channels_in=config["in_channels"],
        n_channels_out=config["out_channels"],
        bilinear=True,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, model_path, config


def infer_split_role(source_split: str, source_index: int) -> str:
    if source_split == "train" and 50000 <= source_index < 52000:
        return "calibration"
    if source_split == "test" and 0 <= source_index < 4000:
        return "calibration"
    if source_split == "test" and 4000 <= source_index < 10000:
        return "test"
    return "unknown"


def infer_source_index(dataset_name: str, dataset_pos: int) -> tuple[str, int]:
    if dataset_name.endswith("_train_source"):
        return "train", 50000 + dataset_pos
    if dataset_name.endswith("_test_source"):
        return "test", dataset_pos
    return "train", dataset_pos


def infer_dataset_kind(dataset_name: str) -> str:
    if dataset_name.startswith("fashion_"):
        return "fashion"
    return "unknown"


def _load_label_lookup(project_root: Path, dataset_name: str, source_split: str) -> tuple[list[int] | None, list[str] | None]:
    dataset_kind = infer_dataset_kind(dataset_name)
    data_root = project_root / "data"

    try:
        if dataset_kind == "fashion":
            dataset = tv_datasets.FashionMNIST(
                root=str(data_root),
                train=(source_split == "train"),
                download=False,
            )
            targets = dataset.targets.tolist()
            classes = list(dataset.classes)
            return targets, classes

    except Exception:
        return None, None

    return None, None


def build_manifest_rows(
    project_root: Path,
    dataset_names: list[str],
    max_images_per_dataset: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    global_image_id = 0

    for dataset_name in dataset_names:
        target_dir = project_root / "data" / "processed" / dataset_name / "target"
        traj_dir = project_root / "data" / "processed" / dataset_name / "trajectory"
        if not target_dir.exists():
            raise FileNotFoundError(f"Missing target directory: {target_dir}")
        if not traj_dir.exists():
            raise FileNotFoundError(f"Missing trajectory directory: {traj_dir}")

        image_files = sorted(target_dir.glob("*.png"), key=lambda item: int(item.stem))
        if max_images_per_dataset is not None:
            image_files = image_files[:max_images_per_dataset]

        source_split, _ = infer_source_index(dataset_name, 0)
        targets, classes = _load_label_lookup(project_root, dataset_name, source_split)

        for dataset_pos, target_path in enumerate(image_files):
            source_split, source_index = infer_source_index(dataset_name, dataset_pos)
            split_role = infer_split_role(source_split, source_index)
            label = ""
            label_name = ""
            if targets is not None and 0 <= source_index < len(targets):
                label_value = int(targets[source_index])
                label = str(label_value)
                if classes is not None and 0 <= label_value < len(classes):
                    label_name = classes[label_value]

            rows.append(
                {
                    "image_id": global_image_id,
                    "dataset_name": dataset_name,
                    "split_role": split_role,
                    "dataset_pos": dataset_pos,
                    "source_split": source_split,
                    "source_index": source_index,
                    "label": label,
                    "label_name": label_name,
                    "target_relpath": os.path.relpath(target_path, project_root),
                    "trajectory_relpath": os.path.relpath(traj_dir / f"{target_path.stem}.pt", project_root),
                }
            )
            global_image_id += 1

    return rows


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Manifest rows must not be empty.")

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_grayscale_tensor(path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(path).convert("L")
    return TF.to_tensor(image).to(device)


def build_input_stack(
    clean_img: torch.Tensor,
    trajectory: torch.Tensor,
    theta_grid: np.ndarray,
    condition_mode: str = "none",
    physics_mode: str = "mri",
    physics_kwargs: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return build_conditioned_stack(
        clean_img=clean_img,
        trajectory=trajectory,
        theta_grid=theta_grid,
        condition_mode=condition_mode,
        physics_mode=physics_mode,
        physics_kwargs=physics_kwargs,
    )


def load_cache_arrays(cache_dir: Path) -> dict[str, Any]:
    required_files = {
        "theta_grid": cache_dir / "theta_grid.npy",
        "loss_l1": cache_dir / "loss_l1.npy",
        "loss_mse": cache_dir / "loss_mse.npy",
        "loss_weighted": cache_dir / "loss_weighted.npy",
    }
    arrays = {key: np.load(path) for key, path in required_files.items()}

    optional_files = {
        "target_features": cache_dir / "target_features.npy",
        "input_features": cache_dir / "input_features.npy",
        "recon_features": cache_dir / "recon_features.npy",
        "input_recon_l1": cache_dir / "input_recon_l1.npy",
        "input_recon_mse": cache_dir / "input_recon_mse.npy",
        "pairwise_recon_l1": cache_dir / "pairwise_recon_l1.npy",
        "pairwise_recon_mse": cache_dir / "pairwise_recon_mse.npy",
    }
    for key, path in optional_files.items():
        if path.exists():
            arrays[key] = np.load(path)

    for path in sorted(cache_dir.glob("loss_*.npy")):
        arrays[path.stem] = np.load(path)

    for path in sorted(cache_dir.glob("gap_local_monotone*.npy")):
        arrays[path.stem] = np.load(path)

    for path in sorted(cache_dir.glob("innovation_*.npy")):
        arrays[path.stem] = np.load(path)

    for path in sorted(cache_dir.glob("horizontal_*.npy")):
        arrays[path.stem] = np.load(path)

    feature_names_path = cache_dir / "feature_names.json"
    if feature_names_path.exists():
        arrays["feature_names"] = read_json(feature_names_path)["feature_names"]
    arrays["metadata"] = read_json(cache_dir / "metadata.json")
    arrays["manifest_rows"] = read_manifest_rows(cache_dir / "manifest.csv")
    return arrays


def save_sample_bundle(
    path: Path,
    clean_image: np.ndarray,
    input_stack: np.ndarray,
    recon_stack: np.ndarray,
    l1_losses: np.ndarray,
    pairwise_l1: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    np.savez_compressed(
        path,
        clean_image=clean_image.astype(np.float32),
        input_stack=input_stack.astype(np.float32),
        recon_stack=recon_stack.astype(np.float32),
        l1_losses=l1_losses.astype(np.float32),
        pairwise_l1=pairwise_l1.astype(np.float32),
        metadata=json.dumps(metadata, ensure_ascii=False),
    )

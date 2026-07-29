import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.append(str(src_path))

from trajectory_features import (
    DEFAULT_LOCAL_GAP_PATCH_SIZE,
    DEFAULT_LOCAL_GAP_WINDOW_SIZE,
    FEATURE_NAMES,
    compute_basic_losses,
    compute_image_features,
    compute_local_gap_summary_features,
    compute_pairwise_distances,
    compute_stack_features,
    get_condition_kwargs_from_config,
    get_default_theta_grid,
    get_device,
    get_effective_mri_theta_grid,
    get_local_gap_summary_keys,
    weighted_l1_losses,
)
from trajectory_cache import (
    build_input_stack,
    build_manifest_rows,
    load_grayscale_tensor,
    load_model,
    make_study_dir,
    save_sample_bundle,
    write_json,
    write_manifest,
    write_markdown,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the Fashion-MNIST trajectory cache.")
    parser.add_argument("--exp_name", type=str, default="fashion_reconstruction")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fashion_train_source", "fashion_test_source"],
        help="Processed datasets with target/trajectory folders.",
    )
    parser.add_argument("--tag", type=str, default="fashion_trajectory_cache")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--max_images_per_dataset", type=int, default=0)
    parser.add_argument("--save_sample_count", type=int, default=12)
    parser.add_argument(
        "--theta_grid_mode",
        type=str,
        default="effective_mri_columns",
        choices=["effective_mri_columns"],
        help="Use one point per effective MRI column count.",
    )
    parser.add_argument(
        "--effective_grid_width",
        type=int,
        default=32,
        help="Image width used for --theta_grid_mode effective_mri_columns.",
    )
    parser.add_argument(
        "--effective_grid_min_keep",
        type=int,
        default=1,
        help="Minimum kept MRI columns for --theta_grid_mode effective_mri_columns.",
    )
    parser.add_argument(
        "--effective_grid_max_keep",
        type=int,
        default=0,
        help="Maximum kept MRI columns for --theta_grid_mode effective_mri_columns; 0 means width.",
    )
    parser.add_argument("--weighted_threshold", type=float, default=0.1)
    parser.add_argument("--weighted_background_weight", type=float, default=0.05)
    parser.add_argument("--local_patch_size", type=int, default=DEFAULT_LOCAL_GAP_PATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    if args.theta_grid_mode == "default":
        theta_grid = get_default_theta_grid()
    else:
        max_keep = args.effective_grid_max_keep if args.effective_grid_max_keep > 0 else None
        theta_grid = get_effective_mri_theta_grid(
            width=args.effective_grid_width,
            min_keep=args.effective_grid_min_keep,
            max_keep=max_keep,
        )

    output_dir = Path(args.output_dir) if args.output_dir else make_study_dir(project_root, args.tag)
    cache_dir = output_dir / "cache"
    sample_dir = output_dir / "samples"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    max_images = args.max_images_per_dataset if args.max_images_per_dataset > 0 else None
    manifest_rows = build_manifest_rows(
        project_root=project_root,
        dataset_names=args.datasets,
        max_images_per_dataset=max_images,
    )
    if not manifest_rows:
        raise RuntimeError("No images were found for cache export.")

    model, model_path, config = load_model(project_root, args.exp_name, device)
    condition_kwargs = get_condition_kwargs_from_config(config)

    num_images = len(manifest_rows)
    num_steps = len(theta_grid)
    num_features = len(FEATURE_NAMES)

    target_features = np.zeros((num_images, num_features), dtype=np.float32)
    input_features = np.zeros((num_images, num_steps, num_features), dtype=np.float32)
    recon_features = np.zeros((num_images, num_steps, num_features), dtype=np.float32)

    loss_l1 = np.zeros((num_images, num_steps), dtype=np.float32)
    loss_mse = np.zeros((num_images, num_steps), dtype=np.float32)
    loss_raw_l1 = np.zeros((num_images, num_steps), dtype=np.float32)
    loss_raw_mse = np.zeros((num_images, num_steps), dtype=np.float32)
    loss_weighted = np.zeros((num_images, num_steps), dtype=np.float32)
    input_recon_l1 = np.zeros((num_images, num_steps), dtype=np.float32)
    input_recon_mse = np.zeros((num_images, num_steps), dtype=np.float32)
    pairwise_recon_l1 = np.zeros((num_images, num_steps, num_steps), dtype=np.float32)
    pairwise_recon_mse = np.zeros((num_images, num_steps, num_steps), dtype=np.float32)
    local_gap_summary = {
        key: np.zeros((num_images, num_steps), dtype=np.float32)
        for key in get_local_gap_summary_keys(window_size=DEFAULT_LOCAL_GAP_WINDOW_SIZE)
    }

    sample_count = min(args.save_sample_count, num_images)
    sample_image_ids = set(np.linspace(0, num_images - 1, num=sample_count, dtype=int).tolist())

    print(f"Exporting cache to: {output_dir}")
    print(f"Device: {device}")
    print(f"Model checkpoint: {model_path}")
    print(f"Images: {num_images} | Theta steps: {num_steps}")

    for manifest_row in tqdm(manifest_rows, desc="Export cache"):
        image_id = int(manifest_row["image_id"])
        target_path = project_root / manifest_row["target_relpath"]
        trajectory_path = project_root / manifest_row["trajectory_relpath"]

        clean_img = load_grayscale_tensor(target_path, device)
        trajectory = torch.load(trajectory_path, map_location=device)

        input_batch, degraded_batch, _ = build_input_stack(clean_img, trajectory, theta_grid, **condition_kwargs)
        with torch.no_grad():
            recon_batch = model(input_batch)
            recon_batch = torch.clamp(recon_batch, 0.0, 1.0)

        l1_values, mse_values = compute_basic_losses(recon_batch, clean_img)
        raw_l1_values, raw_mse_values = compute_basic_losses(degraded_batch, clean_img)
        weighted_values = weighted_l1_losses(
            recon_batch,
            clean_img,
            threshold=args.weighted_threshold,
            background_weight=args.weighted_background_weight,
        )

        input_np = degraded_batch.squeeze(1).detach().cpu().numpy().astype(np.float32)
        recon_np = recon_batch.squeeze(1).detach().cpu().numpy().astype(np.float32)
        clean_np = clean_img.squeeze(0).detach().cpu().numpy().astype(np.float32)

        target_features[image_id] = compute_image_features(clean_np)
        input_features[image_id] = compute_stack_features(input_np)
        recon_features[image_id] = compute_stack_features(recon_np)

        input_recon_l1[image_id] = np.mean(np.abs(input_np - recon_np), axis=(1, 2), dtype=np.float32)
        input_recon_mse[image_id] = np.mean(np.square(input_np - recon_np), axis=(1, 2), dtype=np.float32)
        pairwise_l1, pairwise_mse = compute_pairwise_distances(recon_np)
        local_gap_values = compute_local_gap_summary_features(
            recon_np,
            theta_grid,
            patch_size=args.local_patch_size,
            window_size=DEFAULT_LOCAL_GAP_WINDOW_SIZE,
            normalize="none",
            metric_name="l1",
        )

        loss_l1[image_id] = l1_values
        loss_mse[image_id] = mse_values
        loss_raw_l1[image_id] = raw_l1_values
        loss_raw_mse[image_id] = raw_mse_values
        loss_weighted[image_id] = weighted_values
        pairwise_recon_l1[image_id] = pairwise_l1
        pairwise_recon_mse[image_id] = pairwise_mse
        for key, values in local_gap_values.items():
            local_gap_summary[key][image_id] = values

        if image_id in sample_image_ids:
            sample_path = sample_dir / f"sample_{image_id:04d}.npz"
            sample_metadata = {
                "image_id": image_id,
                "dataset_name": manifest_row["dataset_name"],
                "split_role": manifest_row["split_role"],
                "dataset_pos": int(manifest_row["dataset_pos"]),
                "label": manifest_row["label"],
                "label_name": manifest_row["label_name"],
            }
            save_sample_bundle(
                sample_path,
                clean_image=clean_np,
                input_stack=input_np,
                recon_stack=recon_np,
                l1_losses=l1_values,
                pairwise_l1=pairwise_l1,
                metadata=sample_metadata,
            )

    np.save(cache_dir / "theta_grid.npy", theta_grid)
    np.save(cache_dir / "target_features.npy", target_features)
    np.save(cache_dir / "input_features.npy", input_features)
    np.save(cache_dir / "recon_features.npy", recon_features)
    np.save(cache_dir / "loss_l1.npy", loss_l1)
    np.save(cache_dir / "loss_mse.npy", loss_mse)
    np.save(cache_dir / "loss_raw_l1.npy", loss_raw_l1)
    np.save(cache_dir / "loss_raw_mse.npy", loss_raw_mse)
    np.save(cache_dir / "loss_weighted.npy", loss_weighted)
    np.save(cache_dir / "input_recon_l1.npy", input_recon_l1)
    np.save(cache_dir / "input_recon_mse.npy", input_recon_mse)
    np.save(cache_dir / "pairwise_recon_l1.npy", pairwise_recon_l1)
    np.save(cache_dir / "pairwise_recon_mse.npy", pairwise_recon_mse)
    for key, values in local_gap_summary.items():
        np.save(cache_dir / f"{key}.npy", values)

    write_manifest(cache_dir / "manifest.csv", manifest_rows)
    write_json(cache_dir / "feature_names.json", {"feature_names": FEATURE_NAMES})

    metadata = {
        "project_root": str(project_root),
        "exp_name": args.exp_name,
        "model_path": str(model_path),
        "device": str(device),
        "datasets": args.datasets,
        "theta_grid_mode": args.theta_grid_mode,
        "effective_grid_width": args.effective_grid_width,
        "effective_grid_min_keep": args.effective_grid_min_keep,
        "effective_grid_max_keep": (
            args.effective_grid_max_keep if args.effective_grid_max_keep > 0 else args.effective_grid_width
        ),
        "theta_grid": theta_grid.tolist(),
        "num_images": num_images,
        "num_steps": num_steps,
        "feature_names": FEATURE_NAMES,
        "weighted_threshold": args.weighted_threshold,
        "weighted_background_weight": args.weighted_background_weight,
        "local_gap_patch_size": args.local_patch_size,
        "local_gap_window_size": DEFAULT_LOCAL_GAP_WINDOW_SIZE,
        "local_gap_quantiles": {"q75": 0.75, "q90": 0.90},
        "command": " ".join(sys.argv),
        "sample_count": sample_count,
        "cache_files": [
            "theta_grid.npy",
            "manifest.csv",
            "target_features.npy",
            "input_features.npy",
            "recon_features.npy",
            "loss_l1.npy",
            "loss_mse.npy",
            "loss_raw_l1.npy",
            "loss_raw_mse.npy",
            "loss_weighted.npy",
            "input_recon_l1.npy",
            "input_recon_mse.npy",
            "pairwise_recon_l1.npy",
            "pairwise_recon_mse.npy",
        ]
        + [f"{key}.npy" for key in local_gap_summary],
        "checkpoint_config": config,
    }
    write_json(cache_dir / "metadata.json", metadata)

    readme = f"""# Fashion-MNIST Trajectory Cache

This directory stores the reusable trajectory cache used by the final method.

## Command

`{metadata["command"]}`

## Model

- Experiment: `{args.exp_name}`
- Checkpoint: `{model_path}`
- Device used during export: `{device}`

## Datasets

- {' , '.join(args.datasets)}
- Total images: `{num_images}`
- Theta steps: `{num_steps}`

## Key folders

- `cache/`: reusable arrays and manifest
- `samples/`: a small subset of raw trajectory bundles for visual inspection

## Main cache files

- `cache/manifest.csv`: one row per image with split/source metadata
- `cache/theta_grid.npy`: the theta grid shared by all arrays
- `cache/loss_l1.npy`, `cache/loss_mse.npy`, `cache/loss_raw_l1.npy`, `cache/loss_raw_mse.npy`
- `cache/loss_weighted.npy`
- `cache/input_features.npy`, `cache/recon_features.npy`, `cache/target_features.npy`
- `cache/pairwise_recon_l1.npy`, `cache/pairwise_recon_mse.npy`
- `cache/gap_local_monotone3_l1_mean.npy`, `..._var.npy`, `..._q75.npy`, `..._q90.npy`

"""
    write_markdown(output_dir / "README.md", readme)

    print("Cache export complete.")
    print(f"Cache directory: {cache_dir}")


if __name__ == "__main__":
    main()

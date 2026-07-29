from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parents[2]
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from mri.learned import (
    M4RawMonotoneTrainDataset,
    M4RawResidualUNet,
    mean_mse_per_sample,
    monotone_path_penalty,
    read_manifest_rows,
    resolve_theta_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the monotonicity-aware M4Raw reconstruction model.")
    parser.add_argument("--manifest_dir", type=str, required=True)
    parser.add_argument("--h5_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--exp_name", type=str, default="m4raw_t101_reconstruction")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--max_train_slices", type=int, default=1296)
    parser.add_argument("--sample_seed", type=int, default=20260723)
    parser.add_argument("--theta_count", type=int, default=3)
    parser.add_argument("--theta_min", type=float, default=0.04)
    parser.add_argument("--theta_max", type=float, default=1.0)
    parser.add_argument("--theta_min_gap", type=float, default=0.10)
    parser.add_argument(
        "--theta_counts",
        type=str,
        default="16,20,24,28,32,36,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,165,170,175,180,185,190,195",
        help="Optional comma-separated acquired-line counts for active-support masks, e.g. 16,20,...,195.",
    )
    parser.add_argument(
        "--theta_count_denominator",
        type=int,
        default=195,
        help="Denominator used to convert theta_counts to training theta values.",
    )
    parser.add_argument("--center_fraction", type=float, default=0.08)
    parser.add_argument("--mask_seed", type=int, default=0)
    parser.add_argument("--mask_order", type=str, default="low_to_high", choices=["low_to_high"])
    parser.add_argument("--mask_mode", type=str, default="active_support", choices=["active_support"])
    parser.add_argument("--active_threshold", type=float, default=1e-8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lambda_monotone", type=float, default=1.0)
    parser.add_argument("--monotone_margin", type=float, default=0.0)
    parser.add_argument("--residual_scale", type=float, default=1.0)
    parser.add_argument("--no_clamp_output", action="store_true")
    parser.add_argument("--resume_checkpoint", type=str, default="")
    parser.add_argument("--no_resume_optimizer", action="store_true")
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def get_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_train_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    rows = read_manifest_rows(Path(args.manifest_dir) / "train_slices.csv")
    if args.sample_seed > 0:
        rng = random.Random(int(args.sample_seed))
        rng.shuffle(rows)
    if args.max_train_slices > 0:
        rows = rows[: int(args.max_train_slices)]
    if not rows:
        raise RuntimeError("No train rows selected.")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    history: list[dict[str, Any]] = []
    for row in rows:
        parsed: dict[str, Any] = {}
        for key, value in row.items():
            if key == "epoch":
                parsed[key] = int(value)
            elif value == "":
                parsed[key] = float("nan")
            else:
                parsed[key] = float(value)
        history.append(parsed)
    return history


def save_checkpoint(
    path: Path,
    *,
    model: M4RawResidualUNet,
    optimizer: optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": vars(args),
        "model": {
            "class": "M4RawResidualUNet",
            "in_channels": 3,
            "out_channels": 1,
            "residual_scale": float(args.residual_scale),
            "clamp_output": not bool(args.no_clamp_output),
        },
    }
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)

    run_dir = Path(args.output_dir) / args.exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    rows = select_train_rows(args)
    theta_grid_values, theta_counts = resolve_theta_grid(
        theta_min=args.theta_min,
        theta_max=args.theta_max,
        theta_step=0.02,
        theta_counts=args.theta_counts,
        theta_count_denominator=args.theta_count_denominator,
    )
    if theta_counts is None:
        theta_grid_values = None
    dataset = M4RawMonotoneTrainDataset(
        rows,
        h5_root=args.h5_root,
        theta_count=args.theta_count,
        theta_min=args.theta_min,
        theta_max=args.theta_max,
        theta_min_gap=args.theta_min_gap,
        theta_grid_values=theta_grid_values,
        center_fraction=args.center_fraction,
        mask_seed=args.mask_seed,
        mask_order=args.mask_order,
        mask_mode=args.mask_mode,
        active_threshold=args.active_threshold,
        random_seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = M4RawResidualUNet(
        residual_scale=args.residual_scale,
        clamp_output=not args.no_clamp_output,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 1
    if args.resume_checkpoint:
        checkpoint = torch.load(args.resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if not args.no_resume_optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if start_epoch > int(args.epochs):
            raise ValueError(
                f"resume checkpoint epoch {start_epoch - 1} is already >= requested epochs {args.epochs}."
            )

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "num_train_slices": len(rows),
        "config": vars(args),
        "loss_design": {
            "reconstruction": "mean squared error over all sampled theta values",
            "monotone": "mean ReLU(L(theta_high) - L(theta_low) + margin) over the ordered theta path, where L is MSE",
            "residual_gate": "prediction = zero_filled + residual_scale * (1 - theta) * UNet([zero_filled, mask, theta])",
            "mask_mode": args.mask_mode,
            "mask_order": args.mask_order,
            "active_support": "when mask_mode=active_support, theta is the fraction of detected nonzero phase columns",
            "theta_counts": None if theta_counts is None else theta_counts.tolist(),
            "theta_count_denominator": None if theta_counts is None else int(args.theta_count_denominator),
            "resume_checkpoint": args.resume_checkpoint,
            "resume_optimizer": bool(args.resume_checkpoint) and not bool(args.no_resume_optimizer),
            "start_epoch": start_epoch,
        },
    }
    with open(run_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    history = read_history(run_dir / "train_history.csv") if args.resume_checkpoint else []
    elapsed_offset = float(history[-1].get("elapsed_sec", 0.0)) if history else 0.0
    start = perf_counter()
    print(f"run_dir={run_dir}")
    print(f"device={device} gpu={metadata['gpu']}")
    print(f"train_slices={len(rows)} batches_per_epoch={len(loader)}")
    if args.resume_checkpoint:
        print(f"resume_checkpoint={args.resume_checkpoint} start_epoch={start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = perf_counter()
        model.train()
        totals = {
            "loss": 0.0,
            "rec_loss": 0.0,
            "mono": 0.0,
            "upward_rate": 0.0,
        }
        seen = 0

        with tqdm(total=len(dataset), desc=f"Epoch {epoch}/{args.epochs}", unit="slice") as pbar:
            for batch in loader:
                inputs = batch["inputs"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                theta = batch["theta"].to(device, non_blocking=True)

                batch_size, theta_count = inputs.shape[:2]
                flat_inputs = inputs.flatten(0, 1)
                flat_theta = theta.flatten(0, 1)
                flat_target = target[:, None].expand(-1, theta_count, -1, -1, -1).flatten(0, 1)

                preds = model(flat_inputs, flat_theta)
                model_path_loss = mean_mse_per_sample(preds, flat_target).view(batch_size, theta_count)
                rec_loss = model_path_loss.mean()
                mono_loss = monotone_path_penalty(model_path_loss, margin=args.monotone_margin)
                loss = rec_loss + float(args.lambda_monotone) * mono_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    upward = (
                        (model_path_loss[:, 1:] > model_path_loss[:, :-1]).float().mean()
                        if theta_count > 1
                        else loss.new_tensor(0.0)
                    )
                weight = int(batch_size)
                seen += weight
                totals["loss"] += float(loss.item()) * weight
                totals["rec_loss"] += float(rec_loss.item()) * weight
                totals["mono"] += float(mono_loss.item()) * weight
                totals["upward_rate"] += float(upward.item()) * weight
                pbar.update(weight)
                pbar.set_postfix(
                    loss=f"{float(loss.item()):.4f}",
                    rec=f"{float(rec_loss.item()):.4f}",
                    mono=f"{float(mono_loss.item()):.4f}",
                    up=f"{float(upward.item()):.3f}",
                )

        row = {
            "epoch": epoch,
            "elapsed_sec": elapsed_offset + perf_counter() - start,
            "epoch_sec": perf_counter() - epoch_start,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{key: value / max(seen, 1) for key, value in totals.items()},
        }
        history.append(row)
        write_csv(run_dir / "train_history.csv", history)
        print(json.dumps(row, indent=2))

        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(
                checkpoint_dir / f"checkpoint_epoch{epoch}.pth",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={key: float(row[key]) for key in row if key not in {"epoch"}},
                args=args,
            )
            save_checkpoint(
                checkpoint_dir / "latest.pth",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={key: float(row[key]) for key in row if key not in {"epoch"}},
                args=args,
            )


if __name__ == "__main__":
    main()

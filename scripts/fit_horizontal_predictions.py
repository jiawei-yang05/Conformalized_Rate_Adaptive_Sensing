from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from hv_conformal import fit_horizontal_predictions  # noqa: E402
from trajectory_cache import load_cache_arrays  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and save the shared Section-4 Horizontal outputs."
    )
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--c_mse", type=float, default=0.003)
    parser.add_argument("--t0", type=int, default=5)
    parser.add_argument("--residual_source", type=str, default="horizontal_one_step_residual")
    parser.add_argument("--qmax", type=int, default=5)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Use --overwrite to replace files.")
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays = load_cache_arrays(args.cache_dir)
    if args.residual_source not in arrays:
        raise KeyError(f"Missing {args.residual_source}.npy under {args.cache_dir}.")
    residuals = np.asarray(arrays[args.residual_source], dtype=np.float64)
    theta_grid = np.asarray(arrays["theta_grid"], dtype=np.float64)

    started = time.perf_counter()
    horizontal = fit_horizontal_predictions(
        residuals,
        c_value=float(args.c_mse),
        t0=int(args.t0),
        num_steps_total=int(theta_grid.shape[0]),
        stop_min_step=1,
        qmax=int(args.qmax),
        num_folds=int(args.num_folds),
        eps=float(args.eps),
    )
    elapsed_seconds = time.perf_counter() - started

    horizontal_floor = np.maximum(horizontal.horizontal_idx, int(args.t0)).astype(np.int32)
    np.save(output_dir / "observed_steps.npy", horizontal.observed_steps)
    np.save(output_dir / "log_history.npy", horizontal.log_history)
    np.save(output_dir / "horizontal_idx_no_floor.npy", horizontal.horizontal_idx)
    np.save(output_dir / "horizontal_idx_floor.npy", horizontal_floor)
    np.save(output_dir / "selected_order.npy", horizontal.selected_order)
    np.save(output_dir / "cv_loss.npy", horizontal.cv_loss)
    np.save(output_dir / "fit_success.npy", horizontal.fit_success)
    np.save(output_dir / "log_fitted_paths.npy", horizontal.log_fitted_paths)
    np.save(output_dir / "residual_fitted_paths.npy", horizontal.residual_fitted_paths)
    with open(output_dir / "fit_messages.json", "w", encoding="utf-8") as handle:
        json.dump(horizontal.fit_messages, handle)

    metadata = {
        "cache_dir": str(args.cache_dir.expanduser().resolve()),
        "output_dir": str(output_dir),
        "num_images": int(residuals.shape[0]),
        "num_residual_steps": int(residuals.shape[1]),
        "num_steps": int(theta_grid.shape[0]),
        "residual_source": str(args.residual_source),
        "c_mse": float(args.c_mse),
        "t0": int(args.t0),
        "qmax": int(args.qmax),
        "num_folds": int(args.num_folds),
        "eps": float(args.eps),
        "shared_fit_stop_min_step": 1,
        "floor_definition": "horizontal_idx_floor = max(horizontal_idx_no_floor, t0)",
        "fit_success_rate": float(np.mean(horizontal.fit_success)),
        "mean_horizontal_idx_no_floor": float(np.mean(horizontal.horizontal_idx)),
        "mean_horizontal_idx_floor": float(np.mean(horizontal_floor)),
        "below_t0_rate_no_floor": float(np.mean(horizontal.horizontal_idx < int(args.t0))),
        "elapsed_seconds": float(elapsed_seconds),
        "command": " ".join(sys.argv),
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

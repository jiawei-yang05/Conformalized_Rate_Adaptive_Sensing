from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from hv_residuals import compute_keep_counts
from dataset_fashion import PhysicsDegradation
from physics import TrajectoryGenerator, build_sampling_mask
from trajectory_features import get_condition_kwargs_from_config


def test_low_to_high_mri_trajectory_is_deterministic() -> None:
    generator = TrajectoryGenerator(32, 32, mode="mri", mri_order="low_to_high")

    first = generator.generate()
    second = generator.generate()

    expected_prefix = torch.tensor([16, 15, 17, 14, 18, 13, 19, 12], dtype=torch.long)
    assert torch.equal(first, second)
    assert torch.equal(first[: expected_prefix.numel()], expected_prefix)
    assert sorted(first.tolist()) == list(range(32))


def test_low_to_high_effective_grid_adds_one_shared_column_each_step() -> None:
    theta_grid = np.arange(1, 33, dtype=np.float64) / 32.0
    keep_counts = compute_keep_counts(theta_grid, width=32)
    trajectory = TrajectoryGenerator(32, 32, mode="mri", mri_order="low_to_high").generate()
    clean = torch.zeros((1, 32, 32), dtype=torch.float32)

    previous_mask = torch.zeros((1, 32, 32), dtype=torch.float32)
    for theta, keep_count in zip(theta_grid, keep_counts):
        mask = build_sampling_mask(clean, trajectory, float(theta), mode="mri")
        new_mask = mask - previous_mask
        assert int(mask[0, 0].sum().item()) == int(keep_count)
        assert int(new_mask[0, 0].sum().item()) == 1
        assert int(new_mask[0, 0, trajectory[int(keep_count) - 1]].item()) == 1
        previous_mask = mask


def test_condition_kwargs_preserves_mri_order_from_checkpoint_config() -> None:
    condition_kwargs = get_condition_kwargs_from_config(
        {
            "condition_mode": "none",
            "physics_mode": "mri",
            "center_fraction": 0.125,
            "mri_order": "low_to_high",
        }
    )

    assert condition_kwargs["physics_kwargs"]["mri_order"] == "low_to_high"


def test_effective_mri_theta_sampling_uses_column_grid() -> None:
    degrader = PhysicsDegradation(
        mode="mri",
        min_theta=1 / 32,
        max_theta=1.0,
        mri_order="low_to_high",
        theta_sampling="effective_mri_columns",
    )

    samples = np.array([degrader.sample_theta() for _ in range(256)], dtype=np.float64)
    keep_counts = samples * 32

    assert np.all(samples >= 1 / 32)
    assert np.all(samples <= 1.0)
    np.testing.assert_allclose(keep_counts, np.rint(keep_counts))

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.append(str(SRC_PATH))

from hv_residuals import compute_keep_counts, compute_mri_next_band_residuals


def test_compute_keep_counts_for_effective_grid() -> None:
    theta_grid = np.array([1 / 4, 2 / 4, 3 / 4, 1.0], dtype=np.float64)

    keep_counts = compute_keep_counts(theta_grid, width=4)

    np.testing.assert_array_equal(keep_counts, np.array([1, 2, 3, 4], dtype=np.int32))


def test_mri_next_band_residual_matches_fft_band_energy() -> None:
    clean = np.zeros((4, 4), dtype=np.float64)
    clean[0, 0] = 1.0
    recon = np.zeros((4, 4, 4), dtype=np.float64)
    trajectory = np.array([0, 1, 2, 3], dtype=np.int64)
    theta_grid = np.array([1 / 4, 2 / 4, 3 / 4, 1.0], dtype=np.float64)

    residuals = compute_mri_next_band_residuals(clean, recon, trajectory, theta_grid)

    # A unit impulse has unit-magnitude orthonormal FFT coefficients with energy 1/16 each.
    expected = np.array([0.0, 4 / 16 / 16, 4 / 16 / 16, 4 / 16 / 16], dtype=np.float32)
    np.testing.assert_allclose(residuals, expected)

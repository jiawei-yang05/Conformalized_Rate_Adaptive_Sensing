from __future__ import annotations

import numpy as np

from scripts.mri.run_m4raw_coras import _horizontal_indices


def test_coras_runner_reconstructs_horizontal_indices() -> None:
    fitted = np.array(
        [
            [0.0, 1.0, 0.2, 0.1, 0.0],
            [0.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    np.testing.assert_array_equal(
        _horizontal_indices(fitted, c_mse=0.11, t0=1),
        np.array([2, 4], dtype=np.int32),
    )

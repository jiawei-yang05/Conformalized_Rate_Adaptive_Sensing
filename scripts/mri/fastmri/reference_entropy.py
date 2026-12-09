"""Reference-image entropy for the fastMRI coverage groups."""

import numpy as np


REFERENCE_ENTROPY_DEFINITION = "16-bin Shannon entropy on [0,1], normalized by log(16), after each ESC image's own P99.5 scaling"


def reference_entropy(image, scale_floor=1e-8):
    scale = max(float(np.quantile(image, .995)), scale_floor)
    normalized = np.clip(image / scale, 0, 1)
    bins = np.minimum((16 * normalized).astype(np.uint8), 15)
    counts = np.bincount(bins.ravel(), minlength=16)
    probs = counts[counts > 0] / bins.size
    return float(-(probs @ np.log(probs)) / np.log(16))

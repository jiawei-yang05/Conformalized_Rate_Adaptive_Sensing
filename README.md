# Conformalized Rate-Adaptive Sensing

CoRAS predicts when to stop acquiring measurements from an early image
reconstruction and calibrates that prediction with full conformal prediction.
The experiments use Fashion-MNIST, M4Raw brain MRI, and NYU fastMRI knee.

This code reproduces the experiments in [arXiv v3](https://arxiv.org/abs/2607.26887v3)
by Jiawei Yang and Yao Zhang. Choose the tag that matches your paper version.

| Paper | Code |
| --- | --- |
| [v3 · December 14, 2026](https://arxiv.org/abs/2607.26887v3) | [`arxiv-v3`](https://github.com/jiawei-yang05/Conformalized_Rate_Adaptive_Sensing/tree/arxiv-v3) |
| [v2 · December 9, 2026](https://arxiv.org/abs/2607.26887v2) | [`arxiv-v2`](https://github.com/jiawei-yang05/Conformalized_Rate_Adaptive_Sensing/tree/arxiv-v2) |

```sh
conda env create -f environment.yml
conda activate coras
```

See [Prepare the inputs and run the experiments](docs/reproduction.md) for
setup and reproduction commands for macOS or Linux.
This repository provides code and experiment configurations. Datasets,
checkpoints, and generated caches are not included.

| Dataset | Paper configuration | Calibration / test per split |
| --- | --- | ---: |
| Fashion-MNIST | `fashion_main` | 6,000 / 3,000 |
| Fashion-MNIST, smaller calibration | `fashion_cal1000` | 1,000 / 3,000 |
| Fashion-MNIST, tighter error target | `fashion_c002` | 6,000 / 3,000 |
| M4Raw | `m4raw_main` | 540 / 1,008 |
| fastMRI knee | `fastmri_main` | 1,000 / 1,000 |

Start with one saved split and use `--query-limit 1` to check your setup
with the full calibration set. Each run produces its sample split, per-image
outcomes for four methods, and summary metrics.

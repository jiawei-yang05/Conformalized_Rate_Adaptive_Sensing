# Conformalized Rate-Adaptive Sensing

This repository contains the code for **Conformalized Rate-Adaptive Sensing
(CoRAS)**. CoRAS predicts an image-specific stopping time from an early
reconstruction path and applies full conformal calibration to choose a sampling
rate with marginal coverage guarantees.

Paper: [Conformalized Rate-Adaptive Sensing](https://arxiv.org/abs/2607.26887)
by Jiawei Yang and Yao Zhang.

The paper experiments use Fashion-MNIST and M4Raw brain MRI. Datasets,
checkpoints, caches, and generated results are not stored in Git.

## Installation

Create the tested Conda environment:

```bash
conda env create -f environment.yml
conda activate coras
pytest -q
```

Alternatively, install the pinned Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

Run all commands from the repository root.

## Datasets

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is
  downloaded automatically by the preparation and training scripts.
- [M4Raw v1.5](https://zenodo.org/records/7998442) provides the raw multi-coil
  MRI data. The dataset project is documented in the
  [official M4Raw repository](https://github.com/mylyu/M4Raw).

Follow each dataset's terms of use. Keep downloaded files under `data/` or
another local path; they are ignored by Git.

The Fashion-MNIST paper split is defined directly by source indices:

- calibration: `train[50000:52000]` and `test[0:4000]`
- test: `test[4000:10000]`

## Repository layout

```text
src/                         reconstruction and CoRAS implementation
scripts/                     Fashion-MNIST pipeline and result plots
scripts/mri/                 M4Raw preparation, training, and evaluation
tests/                       unit and runner tests
environment.yml              tested Conda environment
requirements.txt             pinned pip dependencies
CITATION.cff                 citation metadata
```

## Fashion-MNIST

Prepare the reconstruction trajectories and train the reconstruction model:

```bash
python scripts/prepare_fashion_data.py

python src/train.py \
  --exp_name fashion_reconstruction \
  --mri_order low_to_high \
  --theta_sampling effective_mri_columns
```

Export the trajectory cache and compute the Horizontal prediction:

```bash
python scripts/export_fashion_trajectory_cache.py \
  --output_dir results/fashion_trajectory

python scripts/export_horizontal_residuals.py \
  --cache_dir results/fashion_trajectory/cache

python scripts/fit_horizontal_predictions.py \
  --cache_dir results/fashion_trajectory/cache \
  --output_dir results/fashion_horizontal
```

Run CoRAS and build the paper tables:

```bash
python scripts/run_fashion_coras.py \
  --cache_dir results/fashion_trajectory/cache \
  --horizontal_dir results/fashion_horizontal \
  --output_dir results/fashion_coras

python scripts/build_fashion_results.py \
  --cache_dir results/fashion_trajectory/cache \
  --adaptive_run_dir results/fashion_coras \
  --data_root . \
  --output_dir results/fashion_results
```

Generate the six result figures:

```bash
python scripts/plot_fashion_true_entropy_coverage.py \
  --results_dir results/fashion_results \
  --output_prefix results/fashion_figures/fashion_true_entropy_coverage

python scripts/plot_fashion_true_entropy_sampling.py \
  --results_dir results/fashion_results \
  --output_prefix results/fashion_figures/fashion_true_entropy_sampling

python scripts/plot_fashion_excess_sampling.py \
  --results_dir results/fashion_results \
  --output_dir results/fashion_figures

python scripts/plot_fashion_summary_boxplots.py \
  --results_dir results/fashion_results \
  --output_dir results/fashion_figures
```

## M4Raw

After downloading the official train and validation archives, build the
study-disjoint T101 split and extract the referenced H5 files:

```bash
python scripts/mri/prepare_m4raw_split_manifest.py \
  --train_zip data/m4raw_train.zip \
  --val_zip data/m4raw_val.zip \
  --output_dir manifests/m4raw_all

python scripts/mri/prepare_m4raw_label_manifest.py \
  --input_manifest_dir manifests/m4raw_all \
  --output_dir manifests/m4raw_t101 \
  --acquisition T101

python scripts/mri/prepare_m4raw_h5_cache.py \
  --manifest_dir manifests/m4raw_t101 \
  --output_dir data/m4raw_h5
```

Train the reconstruction model and export the learned and zero-filled caches:

```bash
python scripts/mri/train_m4raw_reconstruction.py \
  --manifest_dir manifests/m4raw_t101 \
  --h5_root data/m4raw_h5 \
  --output_dir experiments

python scripts/mri/export_m4raw_learned_cache.py \
  --manifest_dir manifests/m4raw_t101 \
  --h5_root data/m4raw_h5 \
  --checkpoint experiments/m4raw_t101_reconstruction/checkpoints/checkpoint_epoch15.pth \
  --output_dir results/m4raw_learned

python scripts/mri/export_m4raw_zero_filled_cache.py \
  --manifest_dir manifests/m4raw_t101 \
  --h5_root data/m4raw_h5 \
  --output_dir results/m4raw_zero_filled
```

Run CoRAS and generate the final M4Raw tables and figures:

```bash
python scripts/mri/run_m4raw_coras.py \
  --cache-dir results/m4raw_learned/cache \
  --output-dir results/m4raw_coras

python scripts/mri/build_m4raw_results.py \
  --cache-dir results/m4raw_learned/cache \
  --raw-cache-dir results/m4raw_zero_filled/cache \
  --coras-dir results/m4raw_coras \
  --output-dir results/m4raw_results
```

The command defaults encode the experiment settings reported in the paper.
Use `python <script> --help` to inspect optional smoke-run and device settings.

## Citation

If you use this code, please cite:

```bibtex
@misc{yang2026conformalizedrateadaptivesensing,
      title={Conformalized Rate-Adaptive Sensing},
      author={Jiawei Yang and Yao Zhang},
      year={2026},
      eprint={2607.26887},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2607.26887},
}
```

## License

The code is released under the MIT License. See [LICENSE](LICENSE).

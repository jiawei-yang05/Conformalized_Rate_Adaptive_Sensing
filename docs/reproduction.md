# Reproduce the December 9 experiments

Run the commands from the repository root. The five configurations in
`configs/` contain the ordered paper seeds. Use the same trained checkpoint
for all 50 splits of each dataset. Keep datasets, weights, and generated
caches in local directories.

## Fashion-MNIST

Run `scripts/prepare_fashion_data.py` to prepare the data. Train the
unconditioned U-Net with `src/train.py` for ten epochs on the separate 2,000
images, using low-to-high MRI order and the effective-column rate grid.
Use `scripts/export_fashion_trajectory_cache.py` to export the 32-action
loss trajectories from that checkpoint. The cache rows must be official
train indices 50,000–51,999 followed by official test indices 0–9,999.

```sh
mkdir -p results
cc -O3 -ffp-contract=off -shared -fPIC -o results/vertical_scores.so coras/native/vertical_scores.c
python scripts/prepare_fashion_paper_features.py \
  --cache data/fashion-trajectory/cache --data-root . \
  --checkpoint checkpoints/fashion/checkpoint_epoch10.pth --output data/fashion-features
python scripts/run_fashion_paper.py --config fashion_main --seed 20261118 \
  --cache data/fashion-trajectory/cache --bank data/fashion-features/bank.npz \
  --residuals data/fashion-features/residual_prefixes.npz \
  --native results/vertical_scores.so --query-limit 1 --output results/fashion-check
```

On macOS, build the C library for the same architecture as your Python
environment. If you use Intel Python on Apple silicon, add
`-arch x86_64` to the `cc` command.

All three configurations use the same test draw. The 1,000-calibration
experiment uses the full set of 6,000 calibration images to define entropy
deciles for evaluation.

## M4Raw brain MRI

Prepare the official train and validation archives with
`scripts/mri/prepare_m4raw_split_manifest.py`, then select `T101` with
`scripts/mri/prepare_m4raw_label_manifest.py` using seed `20260723` and
72/30/56 studies. Train the epoch-15 residual U-Net with
`scripts/mri/train_m4raw_reconstruction.py` and use the
`export_m4raw_*_cache.py` scripts for raw and learned trajectories.
Use active-support masks, low-to-high order, and the line counts 16, 20,
24, 28, 32, 36, 40, then 45 to 195 in increments of five. Both exports use
the same ordered manifest and rates equal to the line counts divided by 195.

```sh
python scripts/mri/export_m4raw_coras_features.py \
  --raw-cache data/m4raw-raw/cache --learned-cache data/m4raw-learned/cache \
  --h5-root data/m4raw-h5 --checkpoint checkpoints/m4raw/checkpoint_epoch15.pth \
  --through 17 --output data/m4raw-features
python scripts/mri/run_m4raw_paper.py --cache data/m4raw-features \
  --slice-split-seed 20261118 --query-limit 1 --output results/m4raw-check
```

The stage-17 cache contains prefix features through index 16 and the
full 38-action loss trajectories. The 86 held-out studies form one pool
for the repeated slice-level splits.

## NYU fastMRI knee

Scan the emulated single-coil knee validation data with
`scripts/mri/fastmri/analyze_fastmri_dataset.py`. Pass its `fastmri_files.csv`
to `prepare_fastmri_split_manifest.py` with `--acquisition CORPD_FBK
--group_by_patient --train_frac 0.4 --calibration_frac 0.3 --test_frac 0.3
--seed 20260618`. Confirm 39 training volumes and 61 held-out volumes.
Use the split manifest associated with your checkpoint.

Train using `run_knee_mixed_grid.py stage` with
`--line-grid configs/fastmri_acquisition.json`, then `train` with
`--epochs 15 --seed 20261125 --unet-width 16 --batch-size 4 --lr 0.0001`.

```sh
knee=scripts/mri/fastmri
python "$knee/export_knee_coras_trajectories.py" \
  --h5-root data/singlecoil_val --split data/knee-split \
  --checkpoint checkpoints/knee/model.pth --output data/knee-bank --device cpu
python "$knee/export_knee_horizontal_bands.py" --h5-root data/singlecoil_val \
  --bank data/knee-bank --checkpoint checkpoints/knee/model.pth \
  --output data/knee-bands --device cpu
python "$knee/fit_knee_horizontal.py" --bank data/knee-bank \
  --bands data/knee-bands --output data/knee-forecasts
python "$knee/run_fastmri_paper.py" --bank data/knee-bank \
  --forecasts data/knee-forecasts --seed 2026120401 \
  --query-limit 1 --output results/knee-check
```

The runner matches patients using 24-line features and samples 415 slices
at 1.5 T and 585 at 3 T per role. The terminal action uses each slice's own
full line count.

## Vertical calibration coordinates

The kernel uses distances in the coordinates below. Decision time and
Horizontal prediction are both represented by zero-based action indices.

| Dataset | Decision and prediction coordinates |
| --- | --- |
| Fashion-MNIST | Transform each index `a` to `(a - 5) / 26`. The offset cancels in pairwise differences. |
| M4Raw | Divide differences of action indices by `37 - 3 = 34`, the span from the initial decision action to the terminal action. |
| fastMRI knee | Divide differences of common action indices by the span from the 24-line action to the terminal action. The kernel uses action indices for this coordinate, while the sampling rate uses the actual line count of each slice. |

In all three datasets, divide the pixel surprisal vector by the square root
of the number of pixels. The squared Euclidean distance between scaled
vectors is therefore the mean squared difference across pixels. The
bandwidth grids supply **squared bandwidths** for these scaled coordinates.
The kernel sums the squared coordinate differences divided by the
corresponding squared bandwidths, then exponentiates the negative sum.
CoRAS-fixed has a constant decision time, so the decision-time term is zero.

## Repeated runs and aggregate plots

Pass the same dataset input arguments to `scripts/reproduce_paper.py`.
Omit `--query-limit` for paper plots. Use repeated `--seed SEED` options to
select runs from the manifest.

```sh
python scripts/reproduce_paper.py m4raw_main \
  --cache data/m4raw-features --output results/m4raw-paper
python scripts/plot_paper.py m4raw_main \
  --runs results/m4raw-paper --output results/m4raw-plots
```

The plot command generates coverage, sampling, and excess sampling views
and CSVs. For Fashion it also generates the timing, Horizontal error,
and residual plots.

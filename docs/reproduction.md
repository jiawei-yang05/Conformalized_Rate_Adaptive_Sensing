# Reproduce the arXiv v3 experiments

Run the commands from the repository root. The five configurations in
`configs/` contain the ordered paper seeds. Use the same trained checkpoint
for all 50 splits of each dataset. Keep datasets, weights, and generated
caches in local directories.

Use a fresh output directory for each configuration. The v3 experiments
use the same sample splits, early decisions and Horizontal predictions as
arXiv v2. Generate the calibration results and plots with the same code version.

## Stopping rule

For CoRAS and CoRAS-fixed, each candidate `z` starts with the original
first-hit times for calibration images and the proposed time `z` for the
test image. Use `T - H` for the weighted quantile correction, including
negative residuals when the target was reached before the decision.
Select the bandwidth separately for each candidate by leave-one-out
pinball loss. Rank the corrected residuals using the same first-hit times.

The output arrays use action indices. Only candidates at or after the
decision `R` are eligible. Earlier columns in `pvalues` and `temperature`
are NaN. Each column corresponds to an index in `candidate_support`.
The stop is the largest eligible candidate with p-value strictly above
0.1. If none qualify, the stop is `R` and `empty` is true. If only `R`
qualifies, the stop is also `R` and `empty` is false.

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
deciles for the Horizontal error and Vertical residual plots. Horizontal
absolute error compares H with max(T, 3). The signed residual is T − H.
For a trajectory that never reaches the threshold, T is 31 and
`has_hit` is false. Stopping coverage and actual MSE success are recorded
separately. All four methods measure excess sampling relative to the
learned first-hit time bounded below by action 3.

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
full line count. The arrays `R`, `target` and `stop` use grid indices.
Use `decision_lines`, `target_lines` and `stop_lines` for physical line
counts. The Horizontal forecast `H` is in lines.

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
and CSVs. The performance plots use fixed reference-image entropy intervals
from `plot_edges` in each configuration. The interval means weight the
50 splits equally for Fashion and weight each test appearance equally
for MRI. Error bars show the sample standard deviation across splits.
For Fashion the command also generates timing, Horizontal error and
residual plots. The residual distribution averages the within-decile
probabilities across splits. Performance CSVs report rates as fractions.
The early-resolution CSV reports percentages.

## Check the results

These are the mean stopping coverage and sampling rate over 50 splits,
in percent, using the manuscript checkpoints. Each split has equal weight.
The final column counts empty sets across all test appearances.

| Configuration | CoRAS coverage / sampling | CoRAS-fixed coverage / sampling | Empty sets (CoRAS / CoRAS-fixed) |
| --- | ---: | ---: | ---: |
| `fashion_main` | 91.874 / 43.066 | 92.571 / 44.127 | 116 / 19 |
| `fashion_cal1000` | 93.138 / 45.693 | 92.601 / 45.677 | 54 / 35 |
| `fashion_c002` | 91.762 / 52.441 | 92.101 / 53.531 | 142 / 1 |
| `m4raw_main` | 95.532 / 45.633 | 92.246 / 46.269 | 843 / 32 |
| `fastmri_main` | 90.258 / 52.855 | 89.984 / 59.170 | 635 / 343 |

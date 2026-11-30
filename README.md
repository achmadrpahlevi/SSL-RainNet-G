# SSL-RainNet-G

Code for **SSL-RainNet-G: A Gauge-Conditioned, Self-Supervised Deep Learning Framework for Multi-Source
Hourly Rainfall Field Reconstruction** (A. R. Pahlevi, A. Ghobakhlou and J. Whalley; under review).

SSL-RainNet-G estimates hourly rainfall on a 2 km grid over Auckland, New Zealand, for 2025. It
combines 76 rain gauges, GPM IMERG Late Run V07, six Himawari-9 AHI bands and an SRTM elevation model.
The model is trained by self-supervision: in each training hour, 40% of the available gauges are hidden
and reconstructed from the others. It is evaluated on gauges held out in five spatial folds.

This repository holds the training and evaluation code, the baselines, the station list and fold
assignments, the split dates, the preprocessing scripts and the scripts that produce the paper's tables
and figures.

## Quick start

There are three ways to use this repository.

1. **Read and test the code.** This needs no data. Open `notebooks/00_setup.ipynb` in Google Colab, or
   clone the repository, install the requirements and run `python -m pytest`. The tests build the model
   on synthetic inputs and check the loss, the output stage, the splits, the ablation variants and the
   notebooks.
2. **Reproduce the paper.** Run the notebooks in Google Colab, in order:

   | Notebook | Does |
   |---|---|
   | `00_setup` | clones this repository, installs the missing packages, runs the tests, copies the code and the small files to Drive, and lists the input files still missing |
   | `00a`, `00b` | crop the downloaded satellite data to the Auckland grid (see [Preprocessing](#preprocessing)) |
   | `01` | trains SSL-RainNet-G, one fold per session (about 2.5 h per fold on an NVIDIA L4) |
   | `02a`–`02c` | train the three deep-learning baselines |
   | `03` | scores every method and writes Table 4, Figure 8 and the prediction arrays |
   | `04` | runs the ablation, one variant per session |
   | `05_tables_and_figures` | writes the other tables and figures of the paper to `Result/paper/` |

   The data must be downloaded first (see [Data](#data)).
3. **Apply the model to another region or year.** Build the inputs in the formats given under
   [Input files](#input-files). Then set the grid in `data/processed/grid_2km.json`, the stations, and
   the year and months in `GColabConfig` (`train_g.py`) and `GConfig` (`dataset_g.py`).

## Contents

| Path | What it holds |
|---|---|
| `scripts/` | Model (`model_g.py`, `output_stage.py`, `hourly_scale.py`), backbone (`ssl_rainnet_lib.py`), dataset (`dataset_g.py`), losses (`losses_g.py`), training (`train_g.py`), evaluation, preprocessing, and table and figure scripts |
| `notebooks/` | Google Colab notebooks, from start to end: 00 setup, 00a–00b preprocessing, 01 training, 02a–02c baselines, 03 evaluation, 04 ablation, 05 tables and figures |
| `tools/` | The scripts that write notebooks 00, 01, 04 and 05 (`make_pipeline_notebooks.py`, `make_train_notebook.py`, `make_ablation_notebook.py`); edit these rather than the four notebooks |
| `tests/` | Unit tests (`python -m pytest`) |
| `data/processed/` | Grid, station list (ID, name and location), gauge-to-cell map, fold assignments, split configuration, cropped DEM |

## Requirements

Python 3.13, with the packages in `requirements.txt`. The paper's SSL-RainNet-G runs used PyTorch 2.14.1
and PyKrige 1.7.3 in the Google Colab runtime of November 2026, on NVIDIA L4 GPUs. The baseline and
ablation runs used PyTorch 2.11 in the Colab runtime of October 2026, on NVIDIA L4 and T4 GPUs.

```
git clone https://github.com/achmadrpahlevi/SSL-RainNet-G.git
cd SSL-RainNet-G
pip install -r requirements.txt
python -m pytest
```

To start in Google Colab instead, open
[`notebooks/00_setup.ipynb`](https://colab.research.google.com/github/achmadrpahlevi/SSL-RainNet-G/blob/main/notebooks/00_setup.ipynb).

The tests need no data beyond what is in this repository.

## Data

The input data are openly available from their providers and are not redistributed here; the rain-gauge
records in particular remain the copyright of Auckland Council. Download them from:

| Data | Source | Used as |
|---|---|---|
| Hourly rain-gauge records, 2025 | Auckland Council, Environment Auckland data portal (https://environmentauckland.org.nz), accessed January 2026 | 77 gauges, 76 kept (see Preprocessing) |
| GPM IMERG Late Run V07, half-hourly, 0.1° | NASA GES DISC, https://doi.org/10.5067/GPM/IMERG/3B-HH-L/07 | Hourly rate = mean of the two half-hourly rates, resampled to the 2 km grid by bilinear interpolation |
| Himawari-9 AHI, bands 0.47, 1.6, 6.2, 8.6, 10.4 and 11.2 µm, 10-min full disk | JAXA P-Tree System (https://www.eorc.jaxa.jp/ptree/) and the NOAA Open Data Dissemination Program | Six frames per hour, resampled to the 2 km grid by nearest neighbour (satpy, 5 km radius) |
| SRTM DEM, 1 arc-second | U.S. Geological Survey, https://doi.org/10.5066/F7PR7TFT | Area-weighted average to the 0.02° grid; elevation, slope and the sine and cosine of aspect |

The gauge records may be revised by the provider after January 2026, so a later download can differ
slightly from the one used here.

### Grid and time

- **Grid:** 100 × 112 cells of 0.02° (about 2.2 km north–south and 1.8 km east–west), a crop of the
  701 × 701 New Zealand grid (`data/processed/grid_2km.json`, `grid_coords.npz`).
- **Time:** all data are in UTC. The sample for hour *t* holds the gauge totals for *t* to *t* + 1 h,
  the mean of the IMERG half-hours starting at *t* and *t* + 30 min, and the Himawari frames at *t*,
  *t* + 10, …, *t* + 50 min. Hours with a missing IMERG half-hour, or with no Himawari frame, are left
  out. A missing frame within an hour is set to zero.

### Preprocessing

The preprocessing in this repository starts from the downloaded data, placed in `Dataset/`:

- the gauge export, as `Ground-Observation.xlsx`;
- monthly New Zealand files on the 701 × 701 grid of 0.02° (34–48° S, 165–179° E):
  - `Himawari_2025_MM.npz`, the six bands resampled as in the table above;
  - `GPM_2025_MM.npz`, the half-hourly IMERG fields (the crop notebook sums each pair of half-hours, and
    the code halves the sum to get the hourly mean);
- `DEM_NZ_2km.npz`, the SRTM model averaged to the same grid. It is needed only to rebuild the Auckland
  crop with `define_grid.py`. The crop itself, `data/processed/dem_auckland.npz`, is included and is the
  file the code reads.

The steps that download the satellite and DEM data and resample them to the New Zealand grid are not part
of this repository.

Run in this order:

1. `python scripts/prep_gauges.py`: reads the gauge export and writes `gauges_long.parquet`,
   `stations_metadata.csv` and `gauge_qc_report.md`. Readings below 0 or above 300 mm h⁻¹ are set to
   missing (none occurred). Missing readings are not filled, and zero readings are kept as dry hours.
   Gauges with more than 50% of their hours missing are flagged. One gauge was flagged (648826, 80.1%
   missing), and the dataset leaves it out (`DROP_STATION_IDS` in `dataset_g.py`).
2. `python scripts/define_grid.py` and `python scripts/map_gauges.py`: build the Auckland grid and map
   each gauge to its cell.
3. `python scripts/prep_splits.py`: writes the month split and the station folds.
4. `notebooks/00a_crop_to_auckland.ipynb`, then `notebooks/00b_fix_imerg_orientation.ipynb` (check the
   folders in their configuration cells first). 00a crops the New Zealand monthly Himawari files to the
   Auckland grid. 00b crops the IMERG files. The New Zealand IMERG files do not store latitude in the
   same order every month, so 00b compares both row orders with the gauges, by day, and flips the rows
   where needed. It also sums each pair of half-hours.
   00a crops IMERG too, but its hourly check stops on dry months (February and March 2025). 00b
   rewrites every IMERG crop and keeps any earlier file as `*_pre_orientation_fix.npz`, which can be
   deleted. Run on the downloaded files, 00a and 00b reproduce the paper's crops: the `X`, `mask` and
   `time` arrays of every month are identical.
5. `compute_norm_stats_authoritative(cfg)` in `train_g.py` writes `checkpoints/norm_stats.json`, and
   `python scripts/build_far_field_lut.py --fold k` writes `checkpoints/far_field_lut_fold{k}.json`.
   The last cell of notebook 00 runs both. These files are computed from the gauge records of the
   training months, so they are not part of the release.

   Rebuilt with this code from the paper's inputs, the far-field tables are identical to the paper's.
   The IMERG statistics are identical too, and the other statistics agree to within 0.02%.

The notebooks expect this layout on Google Drive, under `MyDrive/SSL-RainNet-G/` (`DRIVE_ROOT` in
`train_g.py`):

```
Code/          the contents of scripts/ and notebooks/
Dataset/       Himawari_2025_MM_auckland.npz, GPM_2025_MM_auckland.npz
processed/     the files in data/processed/ plus gauges_long.parquet
checkpoints/   norm_stats.json and far_field_lut_fold{k}.json (step 5)
Result/        written by the notebooks
```

### Input files

The training code reads one Himawari file and one IMERG file per month, plus the DEM. All times are UTC.
The grid has 100 × 112 cells (H × W).

| File | Array | Shape and type | Content |
|---|---|---|---|
| `Himawari_2025_MM_auckland.npz` | `X` | (T, 100, 112, 6) float16 | Bands B01, B05, B08, B11, B13 and B14 (0.47, 1.6, 6.2, 8.6, 10.4 and 11.2 µm). B01 and B05 are reflectance as a fraction (0–1), without the Earth–Sun distance correction; the others are brightness temperature in K. |
| | `mask` | (T,) uint8 | 1 where the frame exists, 0 where it is missing |
| | `time`, `time_str` | (T,) datetime64, str `YYYYMMDD_HHMM` | Frame times, every 10 min (`cadence_minutes` = 10) |
| | `channels` | (6,) str | Band names, in the order above |
| `GPM_2025_MM_auckland.npz` | `X` | (T, 100, 112, 2) float16 | Channel 0: the two half-hourly IMERG rates of the hour (each in mm h⁻¹) added together, so twice the hourly mean; the code multiplies it by 0.5. Channel 1: the IMERG precipitation quality index (the lower of the two half-hours). |
| | `mask` | (T,) uint8 | 1 where both half-hours exist |
| | `time`, `time_str` | (T,) | Start of each hour (`cadence_minutes` = 60) |
| `dem_auckland.npz` (in `processed/`, included) | `elevation`, `slope`, `aspect` | (100, 112) float32 | Elevation in m, slope as rise over run (m/m), and aspect in radians (−π to π), on the Auckland grid; `lat` and `lon` give the cell centres. `define_grid.py` cuts it from `DEM_NZ_2km.npz` (701 × 701, the New Zealand 0.02° grid). |
| `gauges_long.parquet` | | one row per station and hour | Written by `prep_gauges.py` from the gauge export |

## Spatial folds and temporal split

**Folds.** The 76 gauges are shuffled with seed 42 and dealt round-robin into five folds of 16, 15, 15,
15 and 15 gauges. `data/processed/station_folds.json` lists the fold of every station. In each fold, the
held-out gauges are scored and the other four folds' gauges are model inputs.

**Split.** 2025 is divided by month and day:

| Subset | Dates (2025) | Valid hours |
|---|---|---|
| Training | All days of Feb, Mar, May, Jun, Aug, Sep, Nov and Dec | 5,805 of 5,808 |
| Validation | 1–10 Jan, Apr, Jul and Oct | 960 |
| Test | 11–31 Jan, 11–30 Apr, 11–31 Jul and 11–31 Oct | 1,969 of 1,992 |

Holding out one month per season puts all four seasons in the test set. Every method is trained on the
same months, chooses its checkpoint on the same validation days (`VAL_MONTHS = (1, 4, 7, 10)` in
`train_g.py`) and is tested on the same hours.

Two other settings name months but do not choose checkpoints. The far-field check (`eval_far_field.py`,
run after training by notebooks 01 and 04) reports on 1–10 January and July, for the model and every
ablation run alike. The Stage 1 backbone library (`ssl_rainnet_lib.py`) keeps the settings the
published backbone was trained with.

## Training and evaluation

| Step | Run | Writes |
|---|---|---|
| SSL-RainNet-G, one fold per session | `notebooks/01_train_folds.ipynb` with `FOLD = 0 … 4` | `Result/model/` |
| Moraux CNN baseline | `notebooks/02a_moraux_cnn.ipynb` | `Result/baselines/moraux/` |
| SSIN (SpaFormer) baseline | `notebooks/02b_ssin.ipynb` | `Result/baselines/ssin/` |
| GeoFNA baseline | `notebooks/02c_geofna.ipynb` | `Result/baselines/geofna/` |
| IDW, ordinary kriging and IMERG; prediction arrays and Figure 8 | `notebooks/03_evaluation.ipynb` | `Result/figures/`, `Result/figures/arrays/` |
| Ablation (fold 0, validation days), one variant per session | `notebooks/04_ablation.ipynb` | `Result/ablation/` |

The model's settings are the defaults of `GColabConfig` in `train_g.py`:

- learning rate 5×10⁻⁵, and 10⁻³ for the output stage; weight decay 10⁻⁵; batch size 8;
- backbone frozen for the first 5 epochs, then up to 30 more, with early stopping after 10 epochs
  without improvement;
- seed 42 for every fold.

The backbone in `scripts/ssl_rainnet_lib.py` is the U-Net and convolutional LSTM of SSL-RainNet, the
authors' earlier gauge-free model. It is included unchanged. SSL-RainNet-G trains it from random
weights.

The baselines are re-implementations from their papers:

- Moraux et al. (2019), Remote Sensing;
- Li et al. (2023), SSIN, ACM SIGMOD;
- Jing et al. (2025), GeoFNA, Water Resources Research.

Each notebook's first cell describes the model and how it was adapted to the Auckland data.

## Tables and figures

Notebook `05_tables_and_figures` runs all of these scripts in Colab and shows their output. To run them
yourself, note that they read the prediction arrays that notebook 03 writes to `Result/figures/arrays`.
Set the environment variable `SSL_RAINNET_ARRAYS` to your copy of that folder. The scripts that take
`--arrays DIR` also accept the folder there.

| Paper item | Script |
|---|---|
| Figure 2 (study area and gauges) | `python scripts/make_methodology_figures.py` |
| Figure 4 (Taylor diagram) | `python scripts/plot_fig_taylor.py` |
| Figures 5–7 | `python scripts/paper_figures.py 5 6 7` |
| Figure 8 (wettest held-out hour) | `notebooks/03_evaluation.ipynb` |
| Figure 9 and the ablation table | `python scripts/aggregate_ablation.py --root Result/ablation` |
| Table 4 (overall performance) | `notebooks/03_evaluation.ipynb`, which writes `Result/figures/tab1_overall_metrics.csv` |
| Table 4 p-values, Table 5 panel (c) and the numbers in the response to reviewers | `python scripts/review_response_numbers.py` |
| Table 5, panels (a) and (b) | `python scripts/make_table5.py` |
| Hyperparameter table, Table 1 "This work" row | `python scripts/make_paper_tables.py` (after notebooks 01 and 03) |

Table 4 scores each method on its own held-out gauge-hours. Table 5 and Figures 4–7 use the gauge-hours
that every method predicts.

## Code version

The paper's five SSL-RainNet-G runs (Tables 1, 4 and 5, Figures 4–8) were trained with this code.
Each run stored the sha256 of every script it ran, and all of them match this release. Notebooks 03 and
05 of this release made those tables and figures.

The ablation runs (Figure 9 and the ablation table) used an earlier copy of this code, which carried
more options. Those options were switched off or given zero weight in the runs, and they were removed
afterwards. The settings the runs used became the defaults. We checked this release against that copy:

- **Settings:** for each ablation variant in the paper, every training setting the two versions share
  has the same value.
- **Loss:** on a fixed batch, the training loss is the same in both versions.
- **Model:** a checkpoint trained with the earlier copy loads with no missing or unexpected weights. On
  a fixed input, it gives exactly the same output with either version.

Notebooks 02a–02c and 04 were run from this release in a short test (fold 0, two epochs) to check that
they work. The baseline and ablation results in the paper come from the earlier runs.

## Licence

MIT, see `LICENSE`. The data keep the terms of their providers.

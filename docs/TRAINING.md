# Training H0

The release reproduces the H0 branch inherited by the Step28 comparison. Step25 produced the ground-heat and dry flux checkpoints. Step26 recalibrated the comparison model P0 after unifying interception timing. That later P0 calibration was never used to initialize H0. Steps 27 and 28 changed statistical comparators and retained the H0 weights.

## Run one fold

After installing the package, run a compact training and reload example on artificial observations:

```bash
python examples/train_synthetic.py --output runs/synthetic-fold0
```

This exercises ground-heat cross-fitting, all five flux stages and evaluation on a separate site. It uses one seed and two updates per fit. Its predicted values have no environmental interpretation.

For a research run with your own prepared data:

```bash
python -m h0_pml.training --stations folds/spatial0/stations.csv \
  --fold 0 --output runs/spatial0 --device cuda
```

The output must be a new directory. A completed fold is published only after its component fits finish. Each outer fold has its own optical priors and its own bundle. Use the corresponding input manifest, fold number and a different output path for each of the ten runs. The defaults use the archived budget and all three seeds. CPU execution is available for functional checks.

## Prepare training and selection data

The manifest contains `site,spatial_group,outer_fold,drivers`. The last field is the path of a prepared half-hour CSV, relative to the manifest (an absolute path is also accepted). Group identifiers must remain strings. All records for a station have one outer-fold assignment, and all nearby stations assigned to one spatial group must share the same outer fold. The CLI consumes assigned groups; it does not cluster locations. The original design contained 167 terrestrial sites in ten proximity-based outer folds. Identical historical cross-validation requires the original assignment and inputs.

For fold $k$, TEST = $k$, SELECT = $(k+1)\bmod 10$, and the remaining eight folds form TRAIN. The fitting routine never loads the TEST files. The Python API accepts a station table and a `load_site(site)` callback for larger or non-CSV collections. Each call returns one location's complete, time-ordered driver frame. TRAIN drivers are opened twice to avoid holding all continuous sites in memory. Encode the same station's time series consistently on each call.

1. Prepare continuous local half-hour forcings with `prepare_drivers` as described in [the input specification](INPUTS.md). Set the station's `role` to `train` or `validation` **before** preparing the drivers. Fit optical fallback statistics using TRAIN site-days only. Retain long enough series to construct rain and soil histories. Carry the returned columns, including `time, Date, code, core_ready, native_safe, rain_day, I_pulse`, the ordered context features, and the original `rain`. The soil-history code needs the continuous time grid, including rows without flux labels.
2. Supply `G_label` (ground heat flux, W m⁻²), `G_QC0` (boolean observation/QC flag), `GPP` (µmol CO₂ m⁻² s⁻¹) and `LE` (W m⁻²). Use NaN for unavailable or failed-QC labels. Encode `G_QC0` as false and `G_label` as NaN at sites without G observations. G cannot be trained without eligible labels somewhere in the training pool. QC0 includes candidate observations from mixed-source archives. Retain their provenance when constructing a research dataset.
3. Flux labels must be actual eligible native half-hour observations. The archive excluded interval issues and nonunique target records and used its target-specific QC/range flags. H0 further masks GPP at night and masks LE when the soil state or the current interception supply is unavailable. Daily interpolation used for evaluation never populates training labels. The function fits on GPP and LE, with ET obtained from predicted LE and air temperature at inference.
4. Held-out labels belong to a separate evaluation pass. For the ten-fold experiment, concatenate each fold's predictions for its own TEST stations. Each station appears once in the pooled out-of-fold evaluation.

## Ground heat flux before flux training

G is a supervised 78 → 32 → 16 → 1 tanh MLP. It predicts standardized ground heat; the saved target mean and standard deviation return estimates to W m⁻². The target standard deviation has a floor of 1. For each training site, year, month and day/night class, take up to 64 daytime and 32 nighttime observations using sample seed 20261120. Eligible observations have finite QC0 G in [−2000, 2000] W m⁻², valid native half-hour support and valid model drivers. Sites have equal total weight in the G loss.

Within each outer TRAIN set, assign each spatial group to one of three inner folds using the archive's deterministic group identifier mapping. Fit four packs: one on the full TRAIN pool and three each excluding the corresponding inner fold. Each pack has its own median imputation, input standardizer, G target scale and three seeds. Use the **group-excluded** seed mean for every continuous TRAIN row, then compute soil-water history from those out-of-fold predictions. SELECT, TEST and new locations use the full-TRAIN seed mean. G stays fixed throughout flux fitting.

## Flux fitting and sequential activation

First stratify each site's eligible flux rows by year, month, rain phase and day/night, retaining up to 48 TRAIN or 24 SELECT rows per stratum with sample seed 20261120. Fit the two context encoders and the two target standard deviations on the sampled **all-weather TRAIN** pool. Each target gets its own scale. A nonfinite standard deviation or one at most 0.01 falls back to 1. Then select the dry-core rows for the loss and selection score: complete local-day precipitation equals zero and the interval follows the last observed rain event by more than 48 h. An unknown rain age does not qualify. Complete coverage of every preceding half hour over 48 h is not a prerequisite. An outer fit needs dry observations in both TRAIN and SELECT.

| Checkpoint prefix | Physics and trainable parameters |
|---|---|
| `P_DRY` | Dry PML initialization with formula G. Train two bounded static parameters for each PFT, for photosynthetic capacity and carbon–conductance coupling. |
| `HV` | Load that seed's selected `P_DRY`. Freeze its PFT baseline. Replace formula G with separately predicted G and activate the conditional monotone VPD response V. |
| `HVC` | Load selected `HV`; fit V and canopy-conductance adjustment C together. |
| `HVCA` | Load selected `HVC`; fit V, C and the photosynthetic-capacity adjustment A together. |
| `H_DRY` | Load selected `HVCA`; fit V, C, A and soil-evaporation adjustment S together. This checkpoint has mode `H_VCAS`. |

For each stage and seed, start a fresh Adam optimizer. Use 1,200 updates, at most 4,096 sampled rows per update (with replacement), and a gradient-norm cap of 5. The static dry calibration uses a learning rate of 0.01; G and the hybrid stages use 0.003. Each run initializes its own sampling generator from seed 20261117, 20261118 or 20261119. No warm-start optimizer state passes between stages.

For each flux target, squared residuals are divided by its TRAIN variance and averaged using **equal total station weight within that target**. The joint data term is the mean of the available GPP and LE terms in the batch. Labels are independently masked. The regularizer adds 0.001 times the sum of five means: squared static logits, squared log-base-two capacity and conductance multipliers, squared soil-fraction adjustments on LE-applicable rows and squared VPD rate-adjustment logits. The fitting modules therefore receive gradients through the physical outputs. Selection uses only the normalized station-weighted joint error on dry SELECT rows, without the regularizer. The initial weights (step zero) are selection candidates. Evaluate again after each 40 updates and retain the first minimum. Ground heat uses a fixed step budget rather than this flux selection criterion.

Dry calibration sets interception LE to zero. The final all-weather prediction adds the fixed 0–12 h interception release to canopy and soil LE. No interception parameters are optimized. The signed available soil energy treatment is the same in training and inference.

## Checkpoint outputs

The fitted bundle copies the supplied PFT parameter table to `pft_parameters.json`; the prediction CLI reads it automatically. Copy any optical gap-fill statistics fitted for this fold into `config/spatialK_input_priors.json` under a top-level `priors` key, or pass them explicitly when predicting. Trained checkpoint files may be large.

Each output bundle contains `models/G/spatialK/{-1,0,1,2}/` and `models/flux/flag/spatialK/`. Each holds portable JSON preprocessing and PyTorch state dictionaries. `-1` denotes the full-TRAIN G ensemble. Flux artifacts include each selected stage/seed checkpoint and its selection trace. `site_roles.csv` records the caller's station assignments; `training_manifest.json` records sample counts, budgets, seeds and selection results. These outputs may contain site identifiers. Keep them separate from a source-only distribution. To reload the final model use `load_fold(output, k, parameters)`; specify the same seeds for reduced-budget examples.

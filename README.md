# Himawari_hourly_hybrid_PML

A PyTorch implementation of the half-hour H0 model for joint estimation of gross primary production (GPP) and evapotranspiration (ET) in terrestrial ecosystems. H0 combines a PML canopy photosynthesis and energy-balance model with five learned processes. The outputs include GPP, latent heat flux (LE), water depth per half hour, and the canopy, soil and interception contributions to LE.

This repository implements the H0 used in the **Step28 five-model comparison**. The original experiment used 167 sites, ten spatial folds and three seeds per fold. Use the saved ensemble for the relevant fold to reproduce its held-out predictions. The study archive has ten fold ensembles and does not designate a single operational regional model.

## Run the examples

From the repository root, using Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/synthetic_prediction.py
python examples/train_synthetic.py --output runs/demo
python -m unittest discover -s tests -v
```

The first example calculates fluxes on artificial forcing with untrained weights. The second fits every training stage on artificial observations, writes a one-seed demo bundle, then reloads it. Both run on CPU. A research fit can use a CUDA-enabled PyTorch installation and the original three-seed training budget. [Training instructions](docs/TRAINING.md)

## How carbon and water are coupled

```mermaid
flowchart LR
    ENV["Weather, AHI LST, LAI, PFT and history"]
    A["A · capacity multiplier"]
    V["V · VPD response"]
    C["C · coupling-slope multiplier"]
    G["G · ground heat flux"]
    S["S · soil evaporation adjustment"]
    PHOTO["PML canopy photosynthesis"]
    GC["Canopy conductance"]
    CAN["Canopy LE"]
    SOIL["Soil LE"]
    RAIN["Rain and LAI"]
    INT["PML interception + fixed 12 h kernel"]
    TOTAL["Total LE → ET"]
    ENV --> A & V & C & G & S
    A --> PHOTO
    V --> PHOTO
    PHOTO --> GPP
    GPP --> GC
    C --> GC
    GC --> CAN
    G --> SOIL
    S --> SOIL
    RAIN --> INT
    CAN --> TOTAL
    SOIL --> TOTAL
    INT --> TOTAL
```

Incoming radiation, LAI and CO₂ drive canopy photosynthesis. A scales photosynthetic capacity and V attenuates the carbon flux under vapor pressure deficit. The resulting GPP enters canopy conductance, where C modifies the coupling slope. The Penman–Monteith canopy term converts conductance and meteorological demand into canopy LE. G enters the soil energy budget; S adjusts the soil evaporation fraction. Rain and LAI determine a daily interception supply, distributed over the original rainy half-hours and a fixed 12-hour release kernel.

During training, G has its own supervised loss against ground heat observations. The dry-canopy stages fit eligible GPP and LE observations with a shared loss through the physical equations. At prediction time the interception term is added to the dry canopy and soil components. [Training sequence, loss and initialization](docs/TRAINING.md)

## Predict with your own forcing and weights

Prepare the nine half-hour forcing fields, the three daily optical quantities and a PFT identifier for each location. Dates refer to local standard time. The previous 32 days, a complete final local day and the fold's optical gap-fill priors help reproduce the archived retrospective water balance. The input dictionary documents units, required history, missing fields and output masks. [Inputs and outputs](docs/INPUTS.md)

With your own full three-seed bundle and qualified forcing in CSV:

```bash
python examples/predict_site.py forcing.csv runs/spatial0 fluxes.csv \
  --fold 0 --pft GRA --latitude -33 --longitude 146 --utc-offset 10
```

To exercise this same CSV entry point using the public examples:

```bash
python examples/synthetic_prediction.py --forcing-output runs/forcing.csv
python examples/predict_site.py runs/forcing.csv runs/demo runs/predictions.csv \
  --fold 0 --seeds 20261117 --pft GRA --latitude 35 --longitude 135 --utc-offset 9
```

For a trusted original project archive, point the second argument to its model root, add `--trusted-legacy`, and retain the matching `config/spatialK_input_priors.json` file. The loader reads it automatically. Use `--optical-priors` for an explicit override. The public trainer writes a JSON preprocessor. The fold loader checks the feature ordering before prediction.

For a grid, call the same site interface on a continuous time series for each supported pixel. Keep its location, PFT, time axis and history together. Default output is the mean within one fold's ensemble. Published spatial cross-validation uses each site's held-out fold. Choosing an ensemble across folds or fitting all stations for a new regional product is a separate deployment decision.

## Code and evidence

| Path | Purpose |
| --- | --- |
| `src/h0_pml/inputs.py`, `water.py` | Input QC and encoding, thermal fallback, local-time histories, soil energy and water supply, interception |
| `src/h0_pml/model.py` | Ground heat MLP, monotone VPD response, carbon and water equations, neural process adjustments |
| `src/h0_pml/training.py` | G cross-fitting, stage-wise training, weighted flux loss and model selection |
| `src/h0_pml/checkpoints.py`, `inference.py` | Fold preprocessing, checkpoint loading, seed averaging and final outputs |
| `src/h0_pml/resources/` | Frozen PFT priors and annual background CO₂ |
| `tools/verify_archive.py` | Numerical replay against the private archived study with public aggregate results |
| `examples/`, `tests/` | Runnable examples and regression tests using artificial data |

All ten fold ensembles were checked against the archived predictions for a two-week window. The report gives the sample design, absolute errors for each flux, mask agreement and reproduction command. [Numerical verification](docs/VALIDATION.md)

The source package and synthetic examples can be shared independently of tower observations and fitted checkpoints. The local release uses GPL-2.0-only for the package and retains the upstream parameter notice. [Scientific references and attribution](docs/SOURCES.md) · [License](LICENSE)

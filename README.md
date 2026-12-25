# Himawari_diurnal_hybrid_PML

Estimate gross primary production (GPP) and evapotranspiration (ET) for a terrestrial site or grid cell at **30-minute resolution**. This PyTorch model combines Himawari AHI land surface temperature, meteorology and satellite vegetation data with a Penman–Monteith–Leuning (PML) model. It returns GPP, ET, total latent heat flux (LE), and separate canopy, soil and interception contributions to LE.

## Quick start

From the repository root, install the package with Python 3.11 or newer. The quick start runs on CPU. Model training and prediction with fitted weights also support NVIDIA GPUs through CUDA.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/synthetic_prediction.py
```

The example prints a few rows of half-hourly fluxes using synthetic weather and untrained weights. To try the full workflow, train a small model on artificial observations and use it to write a prediction CSV. Choose a fresh directory for the training output.

```bash
python examples/train_synthetic.py --output runs/demo
python examples/synthetic_prediction.py --forcing-output runs/weather.csv
python examples/predict_site.py runs/weather.csv runs/demo runs/fluxes.csv \
  --fold 0 --seeds 20261117 --pft GRA --latitude 35 --longitude 135 --utc-offset 9
```

### Run on an NVIDIA GPU

Use a CUDA-enabled PyTorch installation. To check that Python can see the GPU, run `python -c "import torch; print(torch.cuda.is_available())"`. When it prints `True`, add `--device cuda` to the `train_synthetic.py` and `predict_site.py` commands above. The standalone `synthetic_prediction.py` example uses CPU. For training with your own station observations, `python -m h0_pml.training` defaults to CUDA.

## Use your own data

For scientific estimates, supply your own fitted model bundle and its matching preprocessing parameters. The repository includes source code and synthetic examples. To fit a bundle with flux observations, follow the [training guide](docs/TRAINING.md).

Prepare one time-ordered CSV per site or pixel. Each timestamp marks the **start** of a half hour in local standard time.

| Frequency | Required inputs |
| --- | --- |
| Every 30 minutes | Air temperature and dew point at 2 m, surface pressure, wind speed at 10 m, downwelling shortwave and longwave radiation, AHI land surface temperature, reanalysis skin temperature, and precipitation accumulated over the interval |
| Daily | Leaf area index, shortwave black-sky albedo, and broadband surface emissivity |
| Per location | Plant functional type (PFT), latitude, longitude, and UTC offset in hours |

The package supplies the PFT parameters and annual background CO₂ for 2015–2025. For another year, provide its background concentration with `--annual-co2`. For retrospective ET, include the preceding 32 days of forcing where available and continue through the end of the final local day. Soil evaporation uses antecedent water supply, and interception depends on the local day's total rain. [CSV column names, units and missing-data handling](docs/INPUTS.md)

Use the same prediction command with your forcing CSV, bundle directory and output filename. Set the fold and seeds to match the fitted bundle. For regional estimates, process each pixel's time series with its own PFT, coordinates and local time. In the output, `GPP` is in µmol CO₂ m⁻² s⁻¹, `LE` is in W m⁻², and `ET_mm_30min` is the water depth in mm over the interval.

## How the model couples carbon and water

Canopy photosynthesis supplies both the GPP estimate and the carbon flux used to calculate canopy conductance. Conductance then controls the canopy contribution to LE. Ground heat flux and soil water availability constrain soil evaporation. A fixed 12-hour kernel distributes evaporation of intercepted rainfall.

```mermaid
flowchart LR
    A["Learned photosynthetic capacity adjustment"] --> PHOTO["Canopy photosynthesis"]
    V["Learned vapor pressure deficit response"] --> PHOTO
    PHOTO --> GPP["GPP"]
    GPP --> GC["Canopy conductance"]
    C["Learned conductance adjustment"] --> GC
    GC --> CAN["Canopy LE"]
    G["Learned ground heat flux"] --> SOIL["Soil LE"]
    S["Learned soil evaporation adjustment"] --> SOIL
    RAIN["Rain and leaf area index"] --> INT["Interception LE"]
    CAN --> TOTAL["Total LE → ET"]
    SOIL --> TOTAL
    INT --> TOTAL
```

[Scientific references and attribution](docs/SOURCES.md) · [Numerical validation](docs/VALIDATION.md) · [License](LICENSE)

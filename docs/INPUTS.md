# Input contract for half-hourly H0

The calculation consumes one ordered time series per site or grid cell. Use
the same geographic grid, half-hour boundaries and local-day definition for
all fields. One call evaluates one outer fold and its three trained seeds.
The public Python interface accepts a pandas DataFrame. It can be called per
pixel after an external reader aligns and samples raster arrays.

## Dynamic fields

Each row starts at local standard time `time` (a timezone-naive datetime at
:00 or :30 with a fixed UTC offset). Consecutive rows normally span 30 min.
Gaps are allowed and reset subdaily context and interception convolution.
A supplied boolean `night` denotes a fully dark half-hour. Otherwise supply
latitude, longitude (east positive) and the UTC offset. The code evaluates
geometric solar zenith at both endpoints and at five-minute intervals. All seven
samples must reach 90.833° for the interval to qualify as full night.

| Column | Quantity | Input units | Historical forcing and treatment |
| --- | --- | --- | --- |
| `Ta` | 2 m air temperature | °C | Reanalysis |
| `Td` | 2 m dew point | °C | Reanalysis, used to derive VPD |
| `Pa` | Surface atmospheric pressure | kPa | Divide pressure in Pa by 1000 before import |
| `WS10` | Wind speed at 10 m | m s⁻¹ | Reanalysis, converted to wind speed at 2 m |
| `Rs` | Downwelling surface shortwave radiation | W m⁻² | Himawari AHI interval mean. Fill missing confirmed full-night values with zero |
| `Rln` | Downwelling surface longwave radiation | W m⁻² | Reanalysis interval flux, positive downward |
| `LST` | Himawari AHI land surface temperature | °C | 30-minute mean of qualified AHI observations |
| `Tskin` | Reanalysis skin temperature | °C | Fallback radiative temperature |
| `rain` | Precipitation during the interval | mm per 30 min | MSWEP interval accumulation, nonnegative; preserve unknown precipitation as missing |

Temperatures in kelvin, cumulative radiation counters and precipitation rates
must be converted before use. To apply the archived AHI sample checks in this
interface, supply both `LSTn` (valid count ≥2) and `LSToffset` (mean offset from
window midpoint, absolute value ≤10 minutes). Supply `rain_coverage` as a
fraction to apply the ≥0.99 coverage rule. When these QC columns are absent,
the caller supplies already qualified values. Numeric screening ranges are in
`h0_pml.inputs.RANGES`.

## Slow and background fields

| Field | Definition | Use |
| --- | --- | --- |
| `LAI` | Leaf area index, m² m⁻², [0, 15] | MCD15 canopy leaf area |
| `Albedo` | Broadband shortwave black-sky albedo, [0, 1] | MCD43 reflected shortwave |
| `Emiss` | Broadband surface emissivity, [0.8, 1] | MOD21-derived outgoing longwave |
| `pft` | One merged PFT label per location | Index into ten parameter rows; determines effective canopy height |
| `annual_co2` | Integer year → global background CO₂, ppm | Broadcast NOAA annual value over locations and half-hours |

Pass the three optical columns on the half-hour frame. Values are averaged on
each local day within each role. Raw MODIS LAI can also supply the `lai_qc` byte:
good MODLAND flag, clear cloud state and main-algorithm SCF 0 or 1. Optical
gaps of up to 32 **consecutive internal days** are linearly interpolated. Other
gaps use the matching fold's training-only median by PFT and month, followed by
month and overall median when necessary. The fold loader automatically reads
`config/spatialN_input_priors.json` when present. An explicit `optical_priors`
argument overrides the loaded values. When neither is available, gaps left after
interpolation remain missing.
Historically, the NOAA table covers 2015–2025. Supply an explicit background
value for every prediction year.

The parameter row order is ENF, EBF, DNF, DBF, MF, SHR, SAV, GRA, WET and CRO.
CSH/OSH map to SHR, WSA/BSV to SAV and CVM to CRO. The five forest types have
effective height 10 m. Heights are 1 m for SHR, 5 m for SAV, 0.2 m for GRA,
1 m for WET and 0.5 m for CRO. Mask all other land-cover types before making
a regional map. FPAR, NDVI, EVI2 and soil moisture are absent from H0.
Site measurements of G, GPP and LE are training or evaluation labels.

## Computed features and cold starts

The neural networks use the order declared in `COMMON_FEATURES` and
`VPD_FEATURES`. The A, C, S and G networks receive 34 predictors, 34 paired
missing flags and 10 one-hot PFT coordinates. V receives current VPD directly
and a separate context of eight predictors, eight flags and ten PFT coordinates.
Each network uses preprocessing saved with its fold. The public encoder checks
the feature order and uses the saved train medians, means and scales.

- Net radiation uses the shortwave balance and thermal emission with reflected
  longwave. The radiative-temperature priority is AHI LST, reanalysis skin,
  then air temperature. The AHI input itself remains missing when unavailable;
  both its absence and the temperature source remain visible to H0.
- Three-hour means of temperature, VPD, shortwave and net radiation, and wind
  exclude the current half-hour. Precipitation totals for 3, 6, 24 and 48 h
  also exclude the current interval. Other features include elapsed time since
  the latest recorded rain, coverage during the current and preceding 48 h,
  local day-of-year and the half-hour midpoint on the diurnal cycle.
- The 32-day previous-rain sum uses earlier days. Soil-state history includes
  the **current** local day and uses paired half-hour supply and demand samples
  over a 32-calendar-day window. Coverage can be partial. Negative available
  soil energy is retained. The final dry-canopy model uses learned G and the
  resulting soil fraction.
- PML first computes interception from the **complete local day's** precipitation
  and mean LAI. It allocates its daily depth in proportion to the rain in each wet
  half-hour. The fixed kernel redistributes each pulse over lag 0 through lag 12 h.
  Total LE requires known pulse inputs at all 25 half-hours of that kernel.
  Missing rain for one day can therefore affect ET on the following day.
- For retrospective maps, prepend at least 32 calendar days where available,
  retain the end of the final local day, and trim requested dates only after
  inference. A single instantaneous map omits short- and long-term model state.
  Longer back-history can establish the most recent positive rain following a
  prolonged dry period. The first 24 intervals after a gap lack kernel support.
  A `role` column (e.g. train/validation/test) isolates split-specific histories.
- An optional `native_safe` flag records whether **training/validation labels**
  truly represent an original 30-minute measurement. Apply upstream quality and
  interval screening to observations before supplying training labels. Prediction
  of a satellite-driven site series uses physical input and water-history masks.

## Outputs from predict_site

| Field | Meaning | Units |
| --- | --- | --- |
| `GPP` | Gross primary production rate | µmol CO₂ m⁻² s⁻¹ |
| `Ghat` | Ground heat flux from the three G network members | W m⁻² |
| `LEc`, `LEs`, `LEi` | Canopy transpiration, soil evaporation and intercepted-water evaporation, in energy units | W m⁻² |
| `LE` | Ensemble dry latent heat plus the fixed-kernel interception flux | W m⁻² |
| `ET_mm_30min` | Water depth from LE using recipient-time air temperature | mm per interval |
| `Ei_fixed12_mm` | Redistributed intercepted-water depth | mm per interval |
| `core_ready`, `H0_LE_applicable` | Available instantaneous inputs and available final latent-heat state, respectively | Boolean |
| `As`, `Gc`, `Ga`, `sf`, `fVPD`, `capacity_ratio`, `m_ratio` | Soil available energy, canopy and aerodynamic conductances, soil supply factor, VPD response, photosynthetic and conductance multipliers | W m⁻², m s⁻¹ for conductances, remaining quantities dimensionless |

Ensemble components are averaged over seeds. `LEc + LEs + LEi` reproduces
`LE` to floating-point precision on supported intervals. GPP may be available
when missing soil history or interception inputs prevent ET estimation. Each
half-hour's `ET_mm_30min` equals `LE × 1800 / [(2500 − 2.2 × Ta) × 1000]`.
Use time integration with appropriate units when reporting daily GPP or ET.

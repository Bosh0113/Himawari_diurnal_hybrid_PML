# Numerical verification

## Frozen-weight replay

We evaluated June 1–14, 2020 (local standard time) at one independently held-out site per fold. The ten sites span all ten merged PFTs. The test uses the first alphabetical site within each prescribed fold/PFT pair. Each run starts with 90 days of forcing before the evaluation window and uses all three original G and dry-flux seeds. There are 6,720 half-hours in the comparison. Each site had at least one recorded precipitation event.

The replay starts from qualified V3 half-hour meteorology, AHI data and precipitation, together with the archived daily optical forcing. The new code calculates solar geometry, all input histories, G, the instantaneous carbon/energy equations, soil moisture supply and the 12-hour interception release. The reference for each flux is the saved Step28 series. The reference VPD response comes from running the original Step25 PyTorch layer with its original feature preprocessing. The validation reads the private local archive; only aggregate statistics are included here.

Finite-output masks, physical input availability and final LE applicability matched at every target interval. Validity for G can extend beyond the flux domain because its MLP can encode missing inputs. Numeric comparisons use absolute tolerances and zero relative tolerance.

| Variable | Unit | Finite pairs | Maximum absolute difference | Tolerance |
| --- | --- | ---: | ---: | ---: |
| GPP | µmol CO₂ m⁻² s⁻¹ | 6,646 | 9.139e-06 | 0.0002 |
| LE | W m⁻² | 6,646 | 5.086e-05 | 0.002 |
| LEc | W m⁻² | 6,646 | 5.086e-05 | 0.002 |
| LEs | W m⁻² | 6,646 | 4.323e-05 | 0.002 |
| LEi | W m⁻² | 6,646 | 1.667e-05 | 0.002 |
| Ghat | W m⁻² | 6,720 | 7.629e-06 | 0.002 |
| ET_mm_30min | mm / half-hour | 6,646 | 3.737e-08 | 2e-06 |
| fVPD | dimensionless | 6,646 | 5.96e-08 | 5e-06 |

Environment: Python 3.14.4, NumPy 2.5.5, pandas 3.1.1, PyTorch 2.14.1+cu130, NVIDIA GeForce RTX 5090. The independent examples and public functional tests also run on CPU. These tests establish numerical agreement for the sampled periods. The replay is distinct from refitting the full study or assessing the predictive skill against field observations.

## Training objective and public tests

An additional check loaded each of the five saved training stages for one seed and evaluated its own joint GPP–LE objective on 512 dry training rows. The reference and public objectives agreed exactly on these samples. The maximum absolute differences in clipped gradients and in parameters following one Adam update were 5.59 × 10⁻⁹ and 2.78 × 10⁻⁶, respectively. This checks an optimization step; training the complete original ten-fold experiment again was outside the scope of this release.

The public tests exercise missing thermal inputs, night-only shortwave filling, missing interception supply, the 12-hour kernel, signed soil energy, monotone VPD attenuation, site-balanced loss and the base-2 multiplier penalty. The public synthetic training example also checks that fitting never reads the held-out station and that the new checkpoint format reloads.

## Reproduce the check with the local archive

Run the script with the original study directory and the separately archived V3 half-hour input directory. The original Python implementation and GPU, plus its own environment with XGBoost and the zstandard codec, are needed for this research-only check. Install the public package before running it.

```bash
python tools/verify_archive.py --design path/to/experiment-design \
  --raw path/to/v3/data/raw --output replay-summary.json
```

All ten fold counts, measured differences and tolerances are in the [machine-readable result](validation_summary.json).

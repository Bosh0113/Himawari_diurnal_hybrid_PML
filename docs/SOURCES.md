# Sources, attribution and distribution

## Model and parameters

The half-hour H0 experiment combines the carbon–conductance coupling checked against the supplied PML-V2.2 R/C++ core with PFT priors from the Google Earth Engine PML model v0.1.5. H0 adds trainable process functions, measured-ground-heat supervision, and a particular half-hour interception timing. Results refer to this research implementation.

Zhang, Y., Kong, D., Gan, R., Chiew, F. H. S., McVicar, T. R., Zhang, Q., & Yang, Y. (2019). Coupled estimation of 500 m and 8-day resolution global evapotranspiration and gross primary production in 2002–2017. *Remote Sensing of Environment*, 222, 165–182. [Publisher and DOI](https://doi.org/10.1016/j.rse.2018.12.031)

The parameter resource preserves the selected numeric entries and identifies the representative upstream class for each of the ten merged PFTs. The checked source was the stable archive, file `src/pkg_PMLV2_v0.1.5.js`. Its header credits Dongdong Kong (2019) under MIT. The upstream archive also contains a GPL v2 license at its root. This release retains the file-level notice and GPL text. [Upstream GEE PML repository](https://github.com/gee-hydro/gee_PML) · [Parameter-source notice](../licenses/gee_PML-MIT.txt) · [License](../LICENSE)

The supplied PML-V2.2 archive contained two R files and a C++ file, and no standalone license. These upstream files are outside this distribution. The new Python implementation and numerical checks are provided here.

## Forcing and observations

The bundled annual table preserves the 2015–2025 background CO₂ values used when the checkpoints were fitted. Revised monitoring estimates can differ from a frozen training table. Credit NOAA Global Monitoring Laboratory when using this resource. [NOAA global atmospheric CO₂ trends](https://gml.noaa.gov/ccgg/trends/global.html)

For a new dataset, cite the products actually used, including meteorology, satellite radiation and LST, MODIS vegetation and surface properties, precipitation, land cover, and the relevant flux tower networks and site investigators. Obtain station observations under their original data agreements. All observation-level data, private split assignments, and fitted project weights remain external. The public examples generate their own data.

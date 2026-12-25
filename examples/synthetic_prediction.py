"""Run a public end-to-end smoke example on artificial forcing and untrained weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from h0_pml.checkpoints import FoldEnsemble
from h0_pml.inference import predict_site
from h0_pml.inputs import COMMON_FEATURES, VPD_FEATURES, fit_context, prepare_drivers
from h0_pml.model import GroundHeatNet, HybridFluxModel
from h0_pml.settings import load_annual_co2, load_parameters


def synthetic_forcing(days=40):
    time = pd.date_range("2020-06-01", periods=48 * days, freq="30min")
    hour = time.hour.to_numpy() + (time.minute.to_numpy() + 15) / 60
    daylight = np.maximum(0, np.sin(np.pi * (hour - 6) / 12))
    air = 19 + 8 * np.sin(2 * np.pi * (hour - 8) / 24)
    sample = np.arange(len(time))
    lst = air + 4 * daylight
    lst[sample % 11 == 0] = np.nan
    return pd.DataFrame({"time": time, "Ta": air, "Td": air - 4.5, "Pa": 101.0,
                         "Rs": 760 * daylight, "Rln": 335 + .3 * air, "WS10": 2.4,
                         "LST": lst, "Tskin": air + 2.5 * daylight,
                         "rain": np.where(sample % 181 == 3, 2., 0.),
                         "LAI": 2.4, "Albedo": .18, "Emiss": .97})


def run(forcing=None):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if forcing is None:
        forcing = synthetic_forcing()
    options = dict(pft="GRA", parameters=load_parameters(), annual_co2=load_annual_co2(),
                   latitude=35., longitude=135., utc_offset_hours=9.)
    drivers = prepare_drivers(forcing, **options)
    # Use this artificial series only to illustrate the required shapes and metadata.
    common = fit_context(drivers, COMMON_FEATURES)
    vpd = fit_context(drivers, VPD_FEATURES)
    toy = FoldEnsemble(ground_models=[GroundHeatNet()], flux_models=[HybridFluxModel(options["parameters"])],
                       ground_preprocessing={**common, "target_mean": 0., "target_std": 1.},
                       flux_preprocessing={"X": common, "V": vpd}, device="cpu")
    result = predict_site(forcing, toy, **options)
    usable = result.dropna(subset=["LE", "GPP"])
    if usable.empty or not usable.GPP.gt(0).any():
        raise RuntimeError("The example should produce finite daytime fluxes.")
    np.testing.assert_allclose(usable.LE, usable.LEc + usable.LEs + usable.LEi, atol=.002)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional output CSV")
    parser.add_argument("--forcing-output", type=Path, help="Optional synthetic raw forcing CSV")
    args = parser.parse_args()
    forcing = synthetic_forcing()
    result = run(forcing)
    if args.forcing_output:
        forcing.to_csv(args.forcing_output, index=False)
    if args.output:
        result.to_csv(args.output, index=False)
    print(f"Artificial example: {len(result)} intervals, {result.LE.notna().sum()} valid total LE values.")
    print(result.loc[result.GPP.gt(0) & result.LE.notna(), ["time", "GPP", "LE", "ET_mm_30min"]]
          .head(3).to_string(index=False))

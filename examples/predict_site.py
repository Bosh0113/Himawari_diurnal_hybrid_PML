"""Estimate GPP and ET for one location using a fitted outer-fold ensemble."""
import argparse
import json
from pathlib import Path

import pandas as pd

from h0_pml.checkpoints import load_fold
from h0_pml.inference import predict_site
from h0_pml.settings import load_annual_co2, load_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forcing", type=Path, help="CSV matching the input dictionary")
    parser.add_argument("archive", type=Path, help="Fold bundle root containing models/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", required=True, type=int, choices=range(10))
    parser.add_argument("--pft", required=True)
    parser.add_argument("--latitude", required=True, type=float)
    parser.add_argument("--longitude", required=True, type=float)
    parser.add_argument("--utc-offset", required=True, type=float, help="Fixed local standard offset in hours")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261117, 20261118, 20261119])
    parser.add_argument("--optical-priors", type=Path, help="Optical gap-fill parameters for this fold")
    parser.add_argument("--annual-co2", type=Path, help="Optional replacement CSV with year,co2_ppm")
    parser.add_argument("--trusted-legacy", action="store_true", help="Accept original project checkpoint format")
    args = parser.parse_args()

    parameters = load_parameters()
    saved_parameters = args.archive / "pft_parameters.json"
    if saved_parameters.is_file():
        table = json.loads(saved_parameters.read_text(encoding="utf-8"))
        parameters = table.get("parameters", table)
    concentrations = load_annual_co2()
    if args.annual_co2:
        table = pd.read_csv(args.annual_co2).set_index("year", verify_integrity=True)
        concentrations = table.co2_ppm.to_dict()
    priors = None
    if args.optical_priors:
        priors = json.loads(args.optical_priors.read_text(encoding="utf-8"))
    ensemble = load_fold(args.archive, args.fold, parameters, device=args.device,
                         seeds=args.seeds, trusted_legacy=args.trusted_legacy)
    result = predict_site(pd.read_csv(args.forcing), ensemble, pft=args.pft, parameters=parameters,
                          annual_co2=concentrations, latitude=args.latitude, longitude=args.longitude,
                          utc_offset_hours=args.utc_offset, optical_priors=priors)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

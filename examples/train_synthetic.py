"""Fit, reload and exercise a small H0 fold with artificial observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from h0_pml.checkpoints import load_fold
from h0_pml.inputs import prepare_drivers
from h0_pml.settings import load_annual_co2, load_parameters
from h0_pml.training import TrainingSchedule, inner_fold, train_fold
from h0_pml.water import prepare_water_state


def artificial_series(site, role, parameters):
    time = pd.date_range("2020-06-01", periods=48 * 8, freq="30min")
    hour = time.hour.to_numpy() + time.minute.to_numpy() / 60 + 0.25
    sunshine = np.maximum(0.0, np.sin((hour - 6) * np.pi / 12))
    offset = 0.3 * int(site[-1])
    rain = np.zeros(len(time))
    rain[8:11] = 2.0
    data = pd.DataFrame({
        "time": time, "site": site, "role": role, "night": sunshine == 0,
        "Ta": 19 + offset + 6 * sunshine, "Td": 15 + offset, "Pa": 99.0,
        "Rs": 750 * sunshine, "Rln": 335.0, "WS10": 2 + sunshine,
        "Tskin": 19 + 9 * sunshine, "LST": 19 + 10 * sunshine,
        "rain": rain, "LAI": 3.0, "Albedo": 0.17, "Emiss": 0.98,
        "G_label": -12 + 50 * sunshine, "G_QC0": True,
        "GPP": (12 + offset) * sunshine, "LE": 8 + 120 * sunshine,
    })
    data.loc[data.index % 17 == 0, "GPP"] = np.nan
    data.loc[data.index % 19 == 0, "LE"] = np.nan
    return prepare_drivers(data, pft="GRA", parameters=parameters,
                           annual_co2=load_annual_co2(), utc_offset_hours=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New bundle directory")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    params = load_parameters()
    # Use distinct group IDs in all three G folds so the smoke tests cross-fitting.
    groups = {}
    for i in range(100):
        group = f"synthetic-group-{i}"
        groups.setdefault(inner_fold(group), group)
        if len(groups) == 3:
            break
    stations = pd.DataFrame({
        "site": [f"demo-{i}" for i in range(5)],
        "spatial_group": [groups[i] for i in range(3)] + ["select", "heldout"],
        "outer_fold": [2, 3, 4, 1, 0],
    })

    def load_site(site):
        if site == "demo-4":
            raise AssertionError("The training API opened a held-out station")
        return artificial_series(site, "validation" if site == "demo-3" else "train", params)

    schedule = TrainingSchedule(seeds=(20261117,), ground_steps=2, flux_steps=2,
                                batch_size=32, evaluate_every=1)
    train_fold(stations, load_site, params, args.output, fold=0,
               device=args.device, schedule=schedule)
    manifest = json.loads((args.output / "training_manifest.json").read_text())
    assert len(manifest["selection"]) == 5
    model = load_fold(args.output, 0, params, device=args.device, seeds=schedule.seeds)
    test = artificial_series("demo-4", "test", params)
    state = prepare_water_state(test, model.predict_ground_heat(test), params)
    predicted = model.predict_dry_fluxes(state)
    assert np.isfinite(predicted.loc[state.LE_applicable, ["GPP", "LE", "G"]]).all().all()
    print(f"Fit five stages, reloaded the bundle, and predicted {len(test)} synthetic rows. "
          f"Files: {args.output}")


if __name__ == "__main__":
    main()

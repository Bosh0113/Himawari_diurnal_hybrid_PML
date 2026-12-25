"""Replay a fixed held-out window across ten folds using a local, trusted research archive.

The output contains aggregate differences only. Historical datasets and weights stay local.
Run from the project root after installing h0-pml. See docs/VALIDATION.md.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from h0_pml.checkpoints import load_fold
from h0_pml.inference import predict_site
from h0_pml.settings import load_annual_co2, load_parameters

# One unique terrestrial PFT per outer test fold; first site alphabetically within each cell.
FOLD_PFT = "CRO DBF EBF DNF ENF GRA MF SAV SHR WET".split()
SEEDS = (20261117, 20261118, 20261119)
TARGET_START = pd.Timestamp("2020-06-01")
TARGET_END = pd.Timestamp("2020-06-15")
WARMUP_DAYS = 90
# Fluxes / ground heat in W/m2, carbon in micromoles/m2/s, ET in mm/half-hour.
ABSOLUTE_TOLERANCE = {
    "GPP": 2e-4, "LE": 2e-3, "LEc": 2e-3, "LEs": 2e-3, "LEi": 2e-3,
    "Ghat": 2e-3, "fVPD": 5e-6, "ET_mm_30min": 2e-6,
}


def offset_hours(label):
    digits = label.removeprefix("UTC")
    hours, minutes = digits[1:].split(":")
    return (int(hours) + int(minutes) / 60) * (1 if digits[0] == "+" else -1)


@torch.no_grad()
def legacy_vpd(source, split, drivers):
    """Execute the original VPD layer with the archived weights and original preprocessing."""
    from feature_runtime import context_matrix
    from model import Physics, VFEATURES
    from features import F

    folder = source / "models" / "flux" / "flag" / split
    with (folder / "preprocessing.pkl").open("rb") as fin:
        scaling = pickle.load(fin)  # caller-owned archive
    active = drivers.loc[drivers.core_ready]
    full = torch.tensor(context_matrix(active, F, scaling["X"]), device="cuda")
    point = torch.tensor(context_matrix(active, VFEATURES, scaling["V"]), device="cuda")
    deficit = torch.tensor(active.D.to_numpy(np.float32), device="cuda")
    pft = torch.tensor(active.code.to_numpy(np.int64), device="cuda")
    results = []
    for seed in SEEDS:
        record = torch.load(folder / f"H_DRY_{seed}.pt", map_location="cpu", weights_only=False)
        model = Physics(full.shape[1], point.shape[1], record["mode"], g_kind="learned").cuda()
        model.load_state_dict(record["state_dict"])
        results.append(model.vpd(deficit, point, pft).cpu().numpy())
    out = np.full(len(drivers), np.nan)
    out[drivers.core_ready] = np.mean(results, axis=0, dtype="float64")
    return out


def check(name, reference, public, store):
    old, new = np.asarray(reference, dtype=float), np.asarray(public, dtype=float)
    if old.shape != new.shape or not np.array_equal(np.isfinite(old), np.isfinite(new)):
        raise AssertionError(f"{name}: output shape or finite-value mask differs")
    valid = np.isfinite(old)
    if not valid.any():
        raise AssertionError(f"{name}: no finite reference values in this fold")
    difference = np.abs(old[valid] - new[valid])
    np.testing.assert_allclose(new[valid], old[valid], rtol=0, atol=ABSOLUTE_TOLERANCE[name],
                               err_msg=name)
    store[name].extend(difference.tolist())


def replay(design, raw_folder):
    source = design / "step25_relaxed_history_daily80"
    release = design / "step28_R0_from_previous_B1"
    sys.path.insert(0, str(source / "src"))
    stations = pd.read_csv(release / "config/spatial_folds.csv")
    parameters, co2 = load_parameters(), load_annual_co2()
    differences = defaultdict(list)
    summaries = []
    for fold, vegetation in enumerate(FOLD_PFT):
        split = f"spatial{fold}"
        metadata = stations[(stations.v2_fold == fold) & (stations.IGBP == vegetation)]
        row = metadata.sort_values("SITE_NAME").iloc[0]
        site = row.SITE_NAME
        raw = pd.read_pickle(raw_folder / f"{site}.pkl")
        raw = raw.loc[(raw.time >= TARGET_START - pd.Timedelta(days=WARMUP_DAYS))
                      & (raw.time < TARGET_END)].copy()
        slow = pd.read_pickle(source / f"data/slow/{split}/{site}.pkl")
        raw = raw.merge(slow[["Date", "LAI", "Albedo", "Emiss"]], on="Date", validate="many_to_one")
        raw = raw[["time", "Ta", "Td", "Pa", "Rs", "Rln", "WS10", "rain", "LST", "Tskin",
                   "LSTn", "LSToffset", "LAI", "Albedo", "Emiss"]]
        bundle = load_fold(release, split, parameters, device="cuda", trusted_legacy=True)
        output = predict_site(raw, bundle, pft=vegetation, parameters=parameters, annual_co2=co2,
                              utc_offset_hours=offset_hours(row.TIMEZONE),
                              latitude=row.LOCATION_LAT, longitude=row.LOCATION_LONG)
        output = output.loc[output.time >= TARGET_START].reset_index(drop=True)
        official = pd.read_pickle(release / f"predictions/{split}/{site}.pkl.gz")
        official = official.loc[(official.time >= TARGET_START) & (official.time < TARGET_END)]
        official = official.reset_index(drop=True)
        np.testing.assert_array_equal(official.time.to_numpy(), output.time.to_numpy())
        for mask in ("core_ready", "H0_LE_applicable"):
            np.testing.assert_array_equal(official[mask].to_numpy(), output[mask].to_numpy())
        target_names = {"GPP": "H0_GPP", "LE": "H0_LE", "LEc": "H0_LEc", "LEs": "H0_LEs",
                        "LEi": "LEi_fixed12", "Ghat": "Ghat"}
        for key, name in target_names.items():
            check(key, official[name], output[key], differences)
        et = official.H0_LE * 1800 / (1000 * (2500 - 2.2 * official.Ta.to_numpy(float)))
        check("ET_mm_30min", et, output.ET_mm_30min, differences)
        drivers = pd.read_pickle(source / f"data/drivers/{split}/{site}.pkl.zst")
        drivers = drivers.loc[(drivers.time >= TARGET_START) & (drivers.time < TARGET_END)]
        check("fVPD", legacy_vpd(source, split, drivers), output.fVPD, differences)
        summaries.append(dict(fold=fold, pft=vegetation, intervals=len(official),
                              finite_LE=int(official.H0_LE.notna().sum()),
                              rainy_intervals=int(official.rain.gt(0).sum())))
        print(f"Passed {split} ({vegetation})", flush=True)
    return {"period_local": ["2020-06-01", "2020-06-14"], "warmup_days": WARMUP_DAYS,
            "folds": summaries, "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "variables": {key: {"count": len(values), "max_absolute_difference": max(values),
                                "mean_absolute_difference": float(np.mean(values)),
                                "absolute_tolerance": ABSOLUTE_TOLERANCE[key]}
                          for key, values in differences.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path, help="Private experiment design directory")
    parser.add_argument("--raw", required=True, type=Path, help="Archived v3 subdaily data/raw directory")
    parser.add_argument("--output", required=True, type=Path, help="Output aggregate JSON")
    args = parser.parse_args()
    result = replay(args.design.resolve(), args.raw.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

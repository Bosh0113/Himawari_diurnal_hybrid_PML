"""Half-hour drivers and fold-specific neural-network encodings for H0."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .settings import PFT_NAMES
from .settings import PFT_NAMES
from .water import add_interception_supply, saturation_vapour_pressure


PFT_CLASSES = PFT_NAMES
PFT_MERGES = {"CSH": "SHR", "OSH": "SHR", "WSA": "SAV", "BSV": "SAV", "CVM": "CRO"}

# The order is part of the checkpoint format.
COMMON_FEATURES = (
    "Ta", "D", "Pa", "Rs", "Rln", "Rn", "U2", "LAI", "Albedo", "Emiss", "co2", "hc",
    "LST", "LST_Ta", "thermal_source", "ahi_fraction", "rain_rate",
    "doy_sin", "doy_cos", "hour_sin", "hour_cos", "night", "Ta_prev3h", "D_prev3h",
    "Rs_prev3h", "Rn_prev3h", "U2_prev3h", "rain_prev3h_mm", "rain_prev24h_mm",
    "rain_prev32d_mm", "rain_prev6h_mm", "rain_prev48h_mm", "rain_age_h", "rain_memory_known48h",
)
VPD_FEATURES = (
    "Ta", "LAI", "doy_sin", "doy_cos", "rain_prev24h_mm", "rain_prev32d_mm",
    "D_prev3h", "Rs_prev3h",
)
OPTICAL = ("LAI", "Albedo", "Emiss")
RANGES = {
    "Ta": (-70, 65), "Td": (-90, 65), "Pa": (40, 115), "WS10": (0, 70),
    "Rs": (0, 1500), "Rln": (0, 800), "LST": (-80, 85), "Tskin": (-80, 85),
    "LAI": (0, 15), "Albedo": (0, 1), "Emiss": (0.8, 1),
}


def merge_pft(pft):
    """Return the archive's merged PFT label; fail for water or other out-of-domain land."""
    name = PFT_MERGES.get(pft, pft)
    if name not in PFT_CLASSES:
        raise ValueError(f"Unsupported PFT {pft!r}. Model classes: {', '.join(PFT_CLASSES)}")
    return name


def _numeric_context(frame, features):
    data = frame.loc[:, list(features)].to_numpy(dtype=np.float32, copy=True)
    data[~np.isfinite(data)] = np.nan
    return data


def fit_context(frame, features):
    """Fit training-only medians and post-imputation moments, using the archive's float32 order."""
    if frame.empty:
        raise ValueError("Context fitting requires at least one training row.")
    data = _numeric_context(frame, features)
    median = np.array([np.nanmedian(col) if np.isfinite(col).any() else 0 for col in data.T],
                      dtype=np.float32)
    filled = np.where(np.isnan(data), median, data)
    std = filled.std(axis=0)
    std[std < 1e-6] = 1
    return dict(features=list(features), median=median, mean=filled.mean(axis=0), std=std)


def encode_context(frame, features, preprocessing):
    """Order: standardized predictors, matching missing flags, then ten one-hot PFTs."""
    if tuple(preprocessing["features"]) != tuple(features):
        raise ValueError("Feature order differs from the fitted preprocessing.")
    code = frame["code"].to_numpy()
    if not np.isin(code, np.arange(len(PFT_CLASSES))).all():
        raise ValueError("Every PFT code must be an integer from 0 to 9.")
    data = _numeric_context(frame, features)
    missing = np.isnan(data)
    filled = np.where(missing, np.asarray(preprocessing["median"], dtype=np.float32), data)
    z = (filled - np.asarray(preprocessing["mean"], dtype=np.float32)) / np.asarray(
        preprocessing["std"], dtype=np.float32
    )
    pft = np.eye(len(PFT_CLASSES), dtype=np.float32)[code.astype(int)]
    return np.column_stack((z, missing, pft)).astype(np.float32, copy=False)


def fit_optical_priors(raw_daily):
    """Fit TRAIN-only medians from one raw observation per site and day, before filling."""
    days = raw_daily.copy()
    if "role" in days and not days["role"].eq("train").all():
        raise ValueError("Pass only training site-days to fit_optical_priors().")
    days["PFT"] = days["PFT"].map(merge_pft)
    days["month"] = pd.to_datetime(days["Date"]).dt.month
    if "site" in days and days.duplicated(["site", "Date"]).any():
        raise ValueError("Expected at most one raw optical observation per site and date.")
    priors = {}
    for key in OPTICAL:
        global_median = days[key].median()
        if not np.isfinite(global_median):
            raise ValueError(f"No finite training observation of {key}.")
        pft_month = days.groupby(["PFT", "month"])[key].median()
        month = days.groupby("month")[key].median()
        priors[key] = {
            "PFT_month": {f"{pft}|{m}": float(v) if np.isfinite(v) else float(global_median)
                          for (pft, m), v in pft_month.items()},
            "month": {str(m): float(v) for m, v in month.dropna().items()},
            "median": float(global_median),
        }
    return priors


def _fill_daily_optics(frame, pft, priors):
    """Bounded interpolation within local daily sequences, followed by archived priors."""
    daily = frame.groupby(["role", "Date"], sort=False)[list(OPTICAL)].mean().reset_index()
    priors = (priors or {}).get("priors", priors or {})
    for _, day_indices in daily.groupby("role", sort=False).groups.items():
        partition = daily.loc[day_indices]
        blocks = partition.Date.diff().ne(pd.Timedelta(days=1)).cumsum()
        for _, block in partition.groupby(blocks, sort=False):
            for key in OPTICAL:
                values = block[key]
                missing = values.isna()
                runs = missing.ne(missing.shift()).cumsum()
                lengths = missing.groupby(runs).transform("sum")
                inside = values.interpolate(method="linear", limit_area="inside")
                daily.loc[block.index, key] = values.where(~(missing & lengths.le(32)), inside)
    for key in OPTICAL:
        if key in priors:
            source = priors[key]
            fallback = [source["PFT_month"].get(f"{pft}|{m}",
                        source["month"].get(str(m), source["median"])) for m in daily.Date.dt.month]
            daily[key] = daily[key].fillna(pd.Series(fallback, index=daily.index))
    return frame.drop(columns=list(OPTICAL)).merge(daily, on=["role", "Date"], how="left",
                                                  validate="many_to_one", sort=False)


def _solar_zenith(utc, latitude, longitude):
    """Solar-centre geometric zenith (degrees), following NOAA's solar-calculator equations."""
    minutes = utc.hour * 60 + utc.minute + utc.second / 60
    centuries = (utc.to_julian_date().to_numpy() - 2451545.0) / 36525.0
    rad = np.radians
    longitude_mean = rad((280.46646 + centuries * (36000.76983 + 0.0003032 * centuries)) % 360)
    anomaly = rad(357.52911 + centuries * (35999.05029 - 0.0001537 * centuries))
    eccentricity = 0.016708634 - centuries * (0.000042037 + 0.0000001267 * centuries)
    correction = ((1.914602 - centuries * (0.004817 + 0.000014 * centuries)) * np.sin(anomaly)
                  + (0.019993 - 0.000101 * centuries) * np.sin(2 * anomaly)
                  + 0.000289 * np.sin(3 * anomaly))
    node = rad(125.04 - 1934.136 * centuries)
    longitude_app = longitude_mean + rad(correction - 0.00569 - 0.00478 * np.sin(node))
    tilt_seconds = 21.448 - centuries * (46.815 + centuries * (0.00059 - 0.001813 * centuries))
    tilt = rad(23 + (26 + tilt_seconds / 60) / 60 + 0.00256 * np.cos(node))
    declination = np.arcsin(np.sin(tilt) * np.sin(longitude_app))
    y = np.tan(tilt / 2) ** 2
    equation = 4 * np.degrees(
        y * np.sin(2 * longitude_mean) - 2 * eccentricity * np.sin(anomaly)
        + 4 * eccentricity * y * np.sin(anomaly) * np.cos(2 * longitude_mean)
        - 0.5 * y**2 * np.sin(4 * longitude_mean) - 1.25 * eccentricity**2 * np.sin(2 * anomaly)
    )
    hour_angle = rad((minutes + equation + 4 * longitude) % 1440 / 4 - 180)
    cosine = (np.sin(rad(latitude)) * np.sin(declination)
              + np.cos(rad(latitude)) * np.cos(declination) * np.cos(hour_angle))
    return np.asarray(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def _full_night(local_time, offset_hours, latitude, longitude):
    if latitude is None or longitude is None or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Supply valid latitude and longitude, or the precomputed boolean 'night'.")
    utc = pd.DatetimeIndex(local_time) - pd.Timedelta(hours=offset_hours)
    samples = [_solar_zenith(utc + pd.Timedelta(minutes=m), latitude, longitude)
               for m in range(0, 31, 5)]
    return np.min(samples, axis=0) >= 90.833


def _time_history(frame):
    blocks = (frame.role.ne(frame.role.shift()) | frame.time.diff().ne(pd.Timedelta(minutes=30))).cumsum()
    frame["block_pos"] = frame.groupby(blocks).cumcount()
    for _, block in frame.groupby(blocks, sort=False):
        indices = block.index
        for name in ("Ta", "D", "Rs", "Rn", "U2"):
            frame.loc[indices, f"{name}_prev3h"] = block[name].shift().rolling(6).mean()
        previous_rain = block.rain.shift()
        for hours in (3, 6, 24, 48):
            frame.loc[indices, f"rain_prev{hours}h_mm"] = previous_rain.rolling(hours * 2).sum()
        position = np.arange(len(block))
        last_wet = np.maximum.accumulate(np.where(block.rain.gt(0), position, -1))
        frame.loc[indices, "rain_age_h"] = np.where(last_wet >= 0,
                                                    np.minimum((position - last_wet) / 2, 1e4), np.nan)
        frame.loc[indices, "rain_memory_known48h"] = block.rain.notna().rolling(97).sum().eq(97)
    frame["rain_memory_known48h"] = frame["rain_memory_known48h"].astype(bool)
    return frame


def prepare_drivers(frame, *, pft, parameters, annual_co2, utc_offset_hours, latitude=None,
                    longitude=None, optical_priors=None):
    """Prepare one ordered native half-hour location series; see docs/INPUTS.md for units and QC.

    time is a naive local standard time at interval start. annual_co2 maps integer years to
    ppm. parameters accepts either the parameter mapping or its archive JSON wrapper.
    Optional upstream QC columns: LSTn, LSToffset, rain_coverage and lai_qc.
    A supplied night column overrides computation from latitude/longitude.
    """
    if frame.empty:
        raise ValueError("An empty location time series cannot initialize the model.")
    required = {"time", "rain", *RANGES}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing forcing columns: {sorted(missing)}")
    if not np.isfinite(utc_offset_hours) or abs(utc_offset_hours) > 14:
        raise ValueError("Use a fixed local-standard-time offset in hours from UTC, within ±14.")
    a = frame.reset_index(drop=True).copy()
    if "site" in a and a.site.nunique(dropna=False) != 1:
        raise ValueError("prepare_drivers accepts one site or pixel at a time.")
    a["time"] = pd.to_datetime(a["time"], errors="raise")
    t = a.time.dt
    if t.tz is not None or a.time.isna().any() or not a.time.is_monotonic_increasing or a.time.duplicated().any():
        raise ValueError("time must be unique, ordered, timezone-naive local standard time.")
    if not (t.minute.isin([0, 30]) & a.time.eq(t.floor("min"))).all():
        raise ValueError("time must mark the start of a native :00 or :30 local interval.")
    a["Date"] = t.normalize()
    a["role"] = a.get("role", "predict")
    if a.role.isna().any():
        raise ValueError("Missing partition role.")
    a["native_safe"] = a.get("native_safe", True)
    if "night" in a:
        if not a.night.isin([True, False]).all():
            raise ValueError("night must contain known boolean values.")
        a["night"] = a.night.astype(bool)
    else:
        a["night"] = _full_night(a.time, utc_offset_hours, latitude, longitude)
    for key, (lower, upper) in RANGES.items():
        values = pd.to_numeric(a[key], errors="raise")
        a[key] = values.where(values.between(lower, upper))
        if key not in OPTICAL:
            a[key] = a[key].astype("float32")
    if ("LSTn" in a) != ("LSToffset" in a):
        raise ValueError("Provide LSTn and LSToffset together, or use prequalified AHI LST.")
    if "LSTn" in a:
        a["LST"] = a.LST.where(a.LSTn.ge(2) & a.LSToffset.abs().le(10))
    a["rain"] = pd.to_numeric(a.rain, errors="raise").astype("float32")
    a["rain"] = a.rain.where(np.isfinite(a.rain) & a.rain.ge(0))
    if "rain_coverage" in a:
        a["rain"] = a.rain.where(a.rain_coverage.ge(0.99))
    if "lai_qc" in a:
        bits = a.lai_qc.fillna(255).to_numpy(dtype=int)
        a["LAI"] = a.LAI.where(((bits & 1) == 0) & (((bits >> 3) & 3) == 0)
                               & (((bits >> 5) & 7) <= 1))
    pft = merge_pft(pft)
    a = _fill_daily_optics(a, pft, optical_priors)
    a["code"] = PFT_CLASSES.index(pft)
    if not isinstance(parameters, Mapping):
        raise TypeError("parameters must be a mapping of PFT parameter vectors.")
    parameters = parameters.get("parameters", parameters)
    a["hc"] = parameters["hc"][PFT_CLASSES.index(pft)]
    a["co2"] = a.time.dt.year.map({int(k): float(v) for k, v in annual_co2.items()})
    if a.co2.isna().any():
        years = sorted(a.loc[a.co2.isna(), "time"].dt.year.unique().tolist())
        raise ValueError(f"Annual CO2 lookup missing for: {years}")
    a.loc[a.night & a.Rs.isna(), "Rs"] = 0
    ahi = a.LST.notna()
    radiative_temp = a.LST.fillna(a.Tskin).fillna(a.Ta)
    upwelling_lw = (a.Emiss * 5.670374419e-8 * (radiative_temp + 273.15) ** 4
                    + (1 - a.Emiss) * a.Rln)
    a["Rn"] = (1 - a.Albedo) * a.Rs + a.Rln - upwelling_lw
    a["D"] = (saturation_vapour_pressure(a.Ta) - saturation_vapour_pressure(a.Td)).clip(lower=0.001)
    a["U2"] = a.WS10 * 4.87 / np.log(67.8 * 10 - 5.42)
    a["thermal_source"] = np.where(ahi, 0, np.where(a.Tskin.notna(), 1, 2))
    a["ahi_fraction"] = ahi.astype("float32")
    a["LST_Ta"] = a.LST - a.Ta
    a["rain_rate"] = a.rain * 2
    mid_hour = a.time.dt.hour + a.time.dt.minute / 60 + 0.25
    for name, angle in (("hour", 2 * np.pi * mid_hour / 24),
                        ("doy", 2 * np.pi * a.time.dt.day_of_year / 365.25)):
        a[f"{name}_sin"], a[f"{name}_cos"] = np.sin(angle), np.cos(angle)
    a = _time_history(a)
    a = add_interception_supply(a, parameters)
    a["rain_phase"] = np.select([a.rain.gt(0), a.rain_age_h.le(48), a.rain_age_h.notna()],
                                ["rain", "postrain", "dry"], default="unknown")
    core = ["Ta", "D", "Pa", "Rs", "Rln", "Rn", "U2", "LAI", "Albedo", "Emiss", "co2", "hc"]
    a["core_ready"] = np.isfinite(a[core]).all(axis=1) & a.LAI.ge(0) & a.hc.gt(0) & a.hc.lt(15)
    a["terrestrial"] = True
    if "GPP" in a:
        a["GPP"] = a.GPP.where(~a.night)
    for col in a.select_dtypes(include="float64"):
        a[col] = a[col].astype("float32")
    return a

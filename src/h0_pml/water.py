"""PML interception supply, matched soil-water history and fixed 12-hour redistribution."""

import numpy as np
import pandas as pd


def saturation_vapour_pressure(temperature):
    """Saturation vapour pressure (kPa) at air or dewpoint temperature in degrees Celsius."""
    return 0.6108 * np.exp(17.27 * temperature / (temperature + 237.3))


def add_interception_supply(drivers, parameters):
    """Translate a local day's rain and LAI into PML interception pulses, in millimetres."""
    out = drivers.copy()
    code = int(out.code.iloc[0])
    storage = parameters["S_sls"][code]
    wet_fraction = parameters["fER0"][code]
    for _, group in out.groupby("role", sort=False):
        daily = group.groupby("Date").agg(rain=("rain", lambda x: x.sum(min_count=48)),
                                           LAI=("LAI", "mean"))
        dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(dates)
        cover = 1 - np.exp(-daily.LAI / 5)
        if wet_fraction > 0:
            scale = -np.log1p(-wet_fraction) / wet_fraction
            threshold = scale * storage * daily.LAI / cover.where(cover.gt(0))
            interception = np.where(daily.rain < threshold, cover * daily.rain,
                                    cover * threshold + cover * wet_fraction * (daily.rain - threshold))
            interception = np.where(daily.LAI.eq(0), 0, interception)
        else:
            interception = np.where(daily.LAI.notna(), 0, np.nan)
        daily["Ei_day"] = np.where(daily.rain.notna(), interception, np.nan)
        share = daily.Ei_day.div(daily.rain.where(daily.rain.gt(0))).fillna(0)
        pulse = group.rain * group.Date.map(share)
        previous_rain = daily.rain.shift().rolling(32, min_periods=1).sum()
        out.loc[group.index, "rain_day"] = group.Date.map(daily.rain)
        out.loc[group.index, "Ei_day"] = group.Date.map(daily.Ei_day)
        out.loc[group.index, "I_pulse"] = pulse.where(group.Date.map(daily.Ei_day).notna())
        out.loc[group.index, "rain_prev32d_mm"] = group.Date.map(previous_rain)
    return out


def _daily_soil_fraction(group, demand_col):
    """Sum supply and demand on the same valid half-hours, across 32 calendar days."""
    supply = group.rain - group.I_pulse
    demand = group[demand_col]
    paired = group.core_ready & np.isfinite(supply) & np.isfinite(demand)
    values = pd.DataFrame({"water": supply.where(paired), "demand": demand.where(paired),
                           "pairs": paired.astype(int), "Date": group.Date})
    daily = values.groupby("Date").sum(min_count=1)
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    totals = daily.reindex(calendar).rolling(32, min_periods=1).sum()
    fraction = (totals.water / totals.demand.clip(lower=1e-20)).clip(0, 1)
    return group.Date.map(fraction.where(totals.pairs.gt(0))), group.Date.map(totals.pairs)


def prepare_water_state(drivers, ground_heat, parameters):
    """Add signed available soil energy, matched supply and dry-canopy training fields.

    Parameters
    ----------
    drivers : DataFrame
        Entire ordered series for one site or pixel from prepare_drivers().
    ground_heat : array
        W/m²; an OOF estimate on TRAIN and a full-TRAIN estimate elsewhere.
    parameters : mapping
        Frozen parameter vectors. Their order must match the ten merged PFT classes.
    """
    out = drivers.copy()
    ground_heat = np.asarray(ground_heat)
    if ground_heat.shape != (len(out),):
        raise ValueError("Expected one G estimate for each driver row.")
    parameters = parameters.get("parameters", parameters)
    out["Ghat"] = ground_heat
    net = out.Rn.clip(lower=0)
    if out.code.nunique() != 1:
        raise ValueError("prepare_water_state expects one PFT/site at a time.")
    extinction = parameters["kA"][int(out.code.iloc[0])]
    soil_radiation = net * np.exp(-float(extinction) * out.LAI)
    out["G_formula"] = net * (0.05 + 0.265 * np.exp(-0.5 * out.LAI))
    latent_heat = 2500 - 2.2 * out.Ta  # kJ per kg
    slope = 4098 * saturation_vapour_pressure(out.Ta) / (out.Ta + 237.3) ** 2
    psychrometric = 1.0164 * out.Pa / (0.622 * latent_heat)
    for suffix, heat in (("Ghat", out.Ghat), ("formula", out.G_formula)):
        energy = soil_radiation - heat
        demand_col = f"potential_{suffix}"
        out[f"As_{suffix}"] = energy
        out[demand_col] = slope / (slope + psychrometric) * energy * 1800 / (latent_heat * 1000)
        for _, part in out.groupby("role", sort=False):
            fraction, pairs = _daily_soil_fraction(part, demand_col)
            out.loc[part.index, f"sf_{suffix}"] = fraction
            out.loc[part.index, f"soil_history_pairs_{suffix}"] = pairs

    out["LE_applicable"] = (out.core_ready & np.isfinite(out.I_pulse)
                            & np.isfinite(out[["sf_Ghat", "sf_formula"]]).all(axis=1))
    out["dry_core"] = out.rain_day.eq(0) & out.rain_age_h.gt(48)
    out["LEi"] = out.I_pulse * latent_heat * 1000 / 1800  # pulse supply, before redistribution
    return out


def fixed12_kernel():
    """Unit-mass half-hour weights at lags 0 through 12 h, inclusive."""
    hours = np.arange(25) / 2
    immediate = np.zeros_like(hours)
    immediate[0] = 1
    basis = np.array([immediate, np.exp(-hours), (hours + 0.25) * np.exp(-hours / 6),
                      (hours + 0.25) * np.exp(-hours / 24)])
    basis /= basis.sum(axis=1, keepdims=True)
    mixture = np.exp([2.0, 0.0, 0.0, 0.0])
    return (mixture / mixture.sum()) @ basis


def interception_release(frame):
    """Distribute known rain pulses; return interval depth and recipient-time LEi.

    The first 24 half-hours after a series break have incomplete kernel support.
    Within a block, a missing active pulse invalidates that recipient interval.
    """
    kernel = fixed12_kernel()
    result = pd.DataFrame(index=frame.index)
    result["Ei_fixed12_mm"] = np.nan
    result["interception_input_valid"] = False
    reset = (frame.block_pos.diff().ne(1) | frame.time.diff().ne(pd.Timedelta(minutes=30))
             | frame.role.ne(frame.role.shift())).cumsum()
    for _, block in frame.groupby(reset, sort=False):
        pulse = block.I_pulse.to_numpy(dtype=float)
        known = block.I_pulse.notna().rolling(len(kernel)).sum().eq(len(kernel)) & block.core_ready
        release = np.convolve(np.nan_to_num(pulse, nan=0.0), kernel)[:len(block)]
        result.loc[block.index, "Ei_fixed12_mm"] = np.where(known, release, np.nan)
        result.loc[block.index, "interception_input_valid"] = known
    result["LEi"] = result.Ei_fixed12_mm * ((2500 - 2.2 * frame.Ta.astype(float)) * 1000 / 1800)
    return result

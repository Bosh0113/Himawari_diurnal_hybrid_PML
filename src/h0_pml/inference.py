"""Run one archived outer fold on a complete half-hour site or pixel series."""

import numpy as np

from .inputs import prepare_drivers
from .water import interception_release, prepare_water_state


def predict_site(frame, fold, *, pft, parameters, annual_co2, utc_offset_hours,
                 latitude=None, longitude=None, optical_priors=None):
    """Prepare one ordered site, evaluate the three-seed ensemble, then release canopy water.

    An absent history can make ET unavailable while instantaneous GPP remains computable.
    See docs/INPUTS.md for variables, prerequisites, time partitions and output units.
    """
    if optical_priors is None:
        optical_priors = getattr(fold, "optical_priors", None)
    drivers = prepare_drivers(frame, pft=pft, parameters=parameters, annual_co2=annual_co2,
                              utc_offset_hours=utc_offset_hours, latitude=latitude,
                              longitude=longitude, optical_priors=optical_priors)
    ground_heat = fold.predict_ground_heat(drivers)
    state = prepare_water_state(drivers, ground_heat, parameters)
    wet = interception_release(state)
    result = state[["time", "core_ready", "Ghat"]].copy()
    valid = state.core_ready
    if valid.any():
        calculated = fold.predict_dry_fluxes(state.loc[valid])
        for key in calculated:
            result.loc[valid, key] = np.asarray(calculated[key])
    else:
        for key in ("GPP", "LEc", "LEs", "LE", "G", "As", "Ga", "Gc", "sf", "fVPD",
                    "capacity_ratio", "m_ratio"):
            result[key] = np.nan
    result["Ei_fixed12_mm"] = wet.Ei_fixed12_mm
    result["LEi"] = wet.LEi
    result["H0_LE_applicable"] = state.LE_applicable & wet.interception_input_valid
    # Average the three seed-wise dry totals first, matching the archived prediction routine.
    result["LE"] = (result.LE + wet.LEi).where(result.H0_LE_applicable)
    result["ET_mm_30min"] = result.LE * 1800 / ((2500 - 2.2 * state.Ta.astype(float)) * 1000)
    return result

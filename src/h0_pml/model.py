"""Differentiable H0 carbon, conductance, energy and soil equations.

All scalar inputs have shape [N]. Neural contexts have shape [N, features].
Columns and output names follow the research archive so its weights can be reused.
GPP is in µmol CO₂ m⁻² s⁻¹, latent and ground heat fluxes are in W m⁻².
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn


def _network(widths: Sequence[int], *, zero_output: bool) -> nn.Sequential:
    """Build a tanh MLP; flux corrections start at zero relative to their priors."""
    layers: list[nn.Module] = []
    for left, right in zip(widths[:-1], widths[1:]):
        if layers:
            layers.append(nn.Tanh())
        layers.append(nn.Linear(left, right))
    if zero_output:
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class GroundHeatNet(nn.Module):
    """Estimate standardized ground heat flux from the broad input context."""

    def __init__(self, input_dim: int = 78):
        super().__init__()
        self.net = _network([input_dim, 32, 16, 1], zero_output=False)

    def forward(self, context: Tensor) -> Tensor:
        return self.net(context).squeeze(-1)


def _vpd_prior(lower: Sequence[float], upper: Sequence[float]) -> tuple[Tensor, Tensor]:
    """Discretize each PFT's prior attenuation, with finer knots near its threshold."""
    fractions = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .975, .99, .995, 1.])
    edges, rates = [], []
    for onset, limit in zip(lower, upper):
        if not 0 < onset < limit:
            raise ValueError("Each PFT requires 0 < VPDmin < VPDmax in kPa.")
        knots = np.r_[0., onset / 2, onset, onset + (limit - onset) * fractions,
                      limit + 1, limit + 3]
        response = np.clip((limit - knots) / (limit - onset), .001, 1.)
        attenuation = np.maximum(np.diff(-np.log(response)) / np.diff(knots), 1e-4)
        attenuation[knots[:-1] >= limit] = 1.
        edges.append(knots)
        rates.append(attenuation)
    return (torch.tensor(np.stack(edges), dtype=torch.float32),
            torch.tensor(np.stack(rates), dtype=torch.float32))


class MonotoneVPD(nn.Module):
    """Survival-type response exp(-integrated attenuation) for fixed context.

    A plant-type adjustment and a context MLP modify the positive rate in each
    interval. The final interval's rate continues above the last knot.
    """

    def __init__(self, onset: Sequence[float], limit: Sequence[float], context_dim: int):
        super().__init__()
        edges, rates = _vpd_prior(onset, limit)
        self.register_buffer("edges", edges)
        self.register_buffer("prior_rates", rates)
        self.delta = nn.Parameter(torch.zeros_like(rates))
        self.net = _network([context_dim, 16, 8, rates.shape[1]], zero_output=True)

    def forward(self, deficit: Tensor, context: Tensor, code: Tensor) -> Tensor:
        knots = self.edges[code]
        widths = knots[:, 1:] - knots[:, :-1]
        covered = (deficit.clamp_min(0)[:, None] - knots[:, :-1]).clamp_min(0)
        length = torch.minimum(covered, widths)
        tail = (deficit - knots[:, -1]).clamp_min(0)
        length = torch.cat([length[:, :-1], length[:, -1:] + tail[:, None]], dim=1)
        shift = 4 * torch.tanh(self.delta[code]) + 2 * torch.tanh(self.net(context))
        rate = self.prior_rates[code] * torch.exp(shift)
        return torch.exp(-(rate * length).sum(dim=1))


def _canopy_assimilation(capacity: Tensor, photons: Tensor, carbon: Tensor, lai: Tensor,
                        alpha: Tensor, theta: Tensor, extinction: Tensor) -> Tensor:
    """Analytic canopy integral of the PML light response, before VPD stress.

    alpha and theta are the PFT-specific photon and carbon response factors.
    The intermediate products keep the original float32 order for replay.
    """
    combined = capacity * alpha * theta * photons
    light = capacity * alpha * photons
    co2 = capacity * theta * carbon
    interaction = alpha * theta * photons * carbon
    top = (light + co2 + interaction).clamp_min(1e-20)
    bottom = (light + co2 * torch.exp(extinction * lai) + interaction).clamp_min(1e-20)
    scale = carbon * combined / (light * extinction + interaction * extinction).clamp_min(1e-20)
    canopy = scale * (extinction * lai + torch.log(top / bottom))
    return torch.where((photons == 0) | (lai == 0), torch.zeros_like(canopy), canopy)


class HybridFluxModel(nn.Module):
    """One member of the H0 ensemble, or one of its trainable precursor stages.

    P0 here denotes the formula-G precursor used to initialize the dry H0 chain;
    reproducing the independent published P0 baseline requires its own calibration.
    H0 uses H_VCAS. Fixed interception is applied by the time-series inference
    layer after the dry fluxes are averaged across seeds.
    """

    STAGES = {"P0": "", "H_V": "V", "H_VC": "VC", "H_VCA": "VCA", "H_VCAS": "VCAS"}
    PARAMETER_NAMES = ("Alpha", "Thelta", "kQ", "kA", "m", "Am_25", "VPDmin", "VPDmax")

    def __init__(self, parameters: Mapping, *, stage: str = "H_VCAS",
                 context_dim: int = 78, vpd_dim: int = 26):
        super().__init__()
        if stage not in self.STAGES:
            raise ValueError(f"Unknown H0 training stage: {stage!r}.")
        self.stage = stage
        self.active = self.STAGES[stage]
        table = parameters.get("parameters", parameters)
        for name in self.PARAMETER_NAMES:
            values = torch.as_tensor(table[name], dtype=torch.float32)
            if values.shape != (10,) or not torch.isfinite(values).all():
                raise ValueError(f"{name} requires ten finite PFT-specific parameters.")
            self.register_buffer("pft_" + name, values, persistent=False)
        # These attribute names are part of the published checkpoint layout.
        self.base = nn.Parameter(torch.zeros(10, 2), requires_grad=(stage == "P0"))
        self.vpd = MonotoneVPD(table["VPDmin"], table["VPDmax"], vpd_dim)
        self.conductance = _network([context_dim, 32, 16, 1], zero_output=True)
        self.capacity = _network([context_dim, 32, 16, 1], zero_output=True)
        self.soil = _network([context_dim, 32, 16, 1], zero_output=True)
        for symbol, module in zip("VCAS", (self.vpd, self.conductance, self.capacity, self.soil)):
            module.requires_grad_(symbol in self.active)

    def forward(self, drivers: Mapping[str, Tensor], context: Tensor, vpd_context: Tensor,
                pft_code: Tensor) -> dict[str, Tensor]:
        """Evaluate the continuous flux equations on a batch of pixel-times.

        Ta (°C), D (kPa), Pa (kPa), co2 (ppm), LAI, Rs and Rn (W m⁻²),
        U2 (m s⁻¹), hc (m), Ghat (W m⁻²), sf_Ghat [0,1], and LEi (W m⁻²)
        are needed for H0. P0 uses G_formula and sf_formula in place of Ghat
        and sf_Ghat. LEi is zero for the dry fitting/prediction pass.
        """
        pft = {key: getattr(self, "pft_" + key)[pft_code] for key in self.PARAMETER_NAMES}
        air_temp, deficit = drivers["Ta"], drivers["D"]
        pressure, carbon, lai = drivers["Pa"], drivers["co2"], drivers["LAI"]
        photons = (.45 * drivers["Rs"]).clamp_min(0) * 4.57
        base = (math.log(4) * self.base[pft_code].tanh()).exp()
        temperature_response = (
            (.031 * (air_temp - 25)).exp() / (1 + (.115 * (air_temp - 41)).exp())
        ).clamp_max(1)
        if "V" in self.active:
            stress = self.vpd(deficit, vpd_context, pft_code)
        else:
            stress = ((pft["VPDmax"] - deficit) / (pft["VPDmax"] - pft["VPDmin"])).clamp(0, 1)
        capacity_ratio = torch.ones_like(deficit)
        slope_ratio = torch.ones_like(deficit)
        if "A" in self.active:
            capacity_ratio = (math.log(2) * self.capacity(context).squeeze(-1).tanh()).exp()
        if "C" in self.active:
            slope_ratio = (math.log(2) * self.conductance(context).squeeze(-1).tanh()).exp()
        capacity = pft["Am_25"] * base[:, 0] * temperature_response * capacity_ratio
        gpp = stress * _canopy_assimilation(
            capacity, photons, carbon, lai, pft["Alpha"], pft["Thelta"], pft["kQ"]
        )

        # Photosynthesis and transpiration share GPP through canopy conductance.
        canopy_conductance = (
            pft["m"] * base[:, 1] * slope_ratio / carbon * gpp * 1.6 * .01
            / (.446 * (273 / (273 + air_temp)) * (pressure / 101.3))
        ).clamp_min(1e-6)
        height = drivers["hc"]
        wind_factor = math.log(67.8 * 15 - 5.42) / 4.87
        aerodynamic = ((wind_factor * drivers["U2"]) * .16
                       / (((15 - .64 * height) / (.13 * height)).log()
                          * ((15 - .64 * height) / (.013 * height)).log()))

        vapor_pressure = .6108 * (17.27 * air_temp / (air_temp + 237.3)).exp()
        slope = 4098 * vapor_pressure / (air_temp + 237.3).square()
        latent_heat = 2500 - 2.2 * air_temp
        psychrometric = 1.0164 * pressure / (.622 * latent_heat)
        air_density = 3846 * pressure / (air_temp + 273.15)
        net_radiation = drivers["Rn"].clamp_min(0)
        transmission = (-pft["kA"] * lai).exp()
        precursor = self.stage == "P0"
        ground = drivers["G_formula" if precursor else "Ghat"]
        soil_energy = net_radiation * transmission - ground
        soil_potential = slope / (slope + psychrometric) * soil_energy
        ratio = slope / psychrometric
        canopy_le = (
            ratio * net_radiation * (1 - transmission)
            + air_density * 1.0164 * aerodynamic * deficit / psychrometric
        ) / (ratio + 1 + aerodynamic / canopy_conductance)
        soil_fraction = drivers["sf_formula" if precursor else "sf_Ghat"]
        if "S" in self.active:
            soil_fraction = (soil_fraction + .75 * self.soil(context).squeeze(-1).tanh()).clamp(0, 1)
        soil_le = soil_fraction * soil_potential
        interception_le = drivers["LEi"]
        return {
            "GPP": gpp, "LE": canopy_le + soil_le + interception_le,
            "LEc": canopy_le, "LEs": soil_le, "LEi": interception_le,
            "G": ground, "As": soil_energy, "Gc": canopy_conductance,
            "Ga": aerodynamic, "sf": soil_fraction, "fVPD": stress,
            "capacity_ratio": capacity_ratio, "m_ratio": slope_ratio,
        }

    def penalty(self, drivers: Mapping[str, Tensor], outputs: Mapping[str, Tensor]) -> Tensor:
        """Stage-training regularizer used alongside the site-balanced joint flux loss."""
        valid = drivers.get("LE_applicable", torch.ones_like(outputs["sf"]))
        prior = drivers["sf_formula" if self.stage == "P0" else "sf_Ghat"]
        soil_shift = ((outputs["sf"] - prior).square() * valid).sum() / valid.sum().clamp_min(1)
        # One doubling or halving counts as one unit on either multiplier's scale.
        capacity_shift = outputs["capacity_ratio"].log() / math.log(2)
        slope_shift = outputs["m_ratio"].log() / math.log(2)
        return .001 * (self.base.square().mean() + capacity_shift.square().mean()
                       + slope_shift.square().mean() + soil_shift + self.vpd.delta.square().mean())

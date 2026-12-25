"""Regression checks on public artificial data for the half-hour input contract."""
import unittest

import numpy as np
import pandas as pd
import torch

from h0_pml.inputs import prepare_drivers
from h0_pml.model import HybridFluxModel
from h0_pml.settings import load_annual_co2, load_parameters
from h0_pml.water import fixed12_kernel, interception_release


def forcing(days=4):
    time = pd.date_range("2020-06-01", periods=48 * days, freq="30min")
    day = (time.hour >= 6) & (time.hour < 18)
    return pd.DataFrame(dict(time=time, Ta=20., Td=15., Pa=100., WS10=2., Rs=np.where(day, 500., 0.),
                             Rln=325., LST=24., Tskin=22., rain=0., LAI=3., Albedo=.16,
                             Emiss=.97, night=~day))


def prepare(frame):
    return prepare_drivers(frame, pft="GRA", annual_co2=load_annual_co2(),
                           parameters=load_parameters(), utc_offset_hours=9.)


class InputAndPhysicsTests(unittest.TestCase):
    def test_remote_temperature_fallback_and_missing_shortwave(self):
        raw = forcing()
        raw.loc[[0, 13], "Rs"] = np.nan
        raw.loc[[2, 3], "LST"] = np.nan
        raw.loc[3, "Tskin"] = np.nan
        d = prepare(raw)
        self.assertEqual(d.loc[0, "Rs"], 0.)
        self.assertTrue(np.isnan(d.loc[13, "Rs"]))
        self.assertFalse(d.loc[13, "core_ready"])
        self.assertEqual(d.loc[1:3, "thermal_source"].tolist(), [0, 1, 2])
        self.assertTrue(d.loc[[2, 3], "LST"].isna().all())
        self.assertTrue(d.loc[[2, 3], "Rn"].notna().all())

    def test_rain_missingness_and_kernel_support(self):
        raw = forcing()
        raw.loc[60, "rain"] = 4.
        d = prepare(raw)
        released = interception_release(d)
        np.testing.assert_allclose(fixed12_kernel().sum(), 1., atol=1e-12)
        self.assertTrue(released.Ei_fixed12_mm.iloc[:24].isna().all())
        self.assertGreater(d.I_pulse.iloc[60], 0.)
        np.testing.assert_allclose(released.Ei_fixed12_mm.iloc[60:85],
                                   d.I_pulse.iloc[60] * fixed12_kernel(), rtol=1e-6)
        self.assertEqual(released.Ei_fixed12_mm.iloc[85], 0.)
        raw.loc[48, "rain"] = np.nan
        unknown = prepare(raw)
        self.assertTrue(unknown.I_pulse.iloc[48:96].isna().all())
        self.assertFalse(interception_release(unknown).interception_input_valid.iloc[48:120].any())

    def test_interception_memory_restarts_after_a_timestamp_gap(self):
        raw = forcing().drop(index=48).reset_index(drop=True)
        d = prepare(raw)
        released = interception_release(d)
        start_of_next_complete_day = d.index[d.time.eq(pd.Timestamp("2020-06-03"))][0]
        self.assertFalse(released.interception_input_valid.iloc[start_of_next_complete_day])
        self.assertTrue(released.interception_input_valid.iloc[start_of_next_complete_day + 24])

    def test_pft_and_annual_background_contract(self):
        d = prepare(forcing(1))
        self.assertEqual(float(d.co2.iat[0]), float(np.float32(load_annual_co2()[2020])))
        self.assertAlmostEqual(float(d.hc.iat[0]), .2, places=6)
        with self.assertRaisesRegex(ValueError, "Annual CO2"):
            prepare_drivers(forcing(1), pft="GRA", parameters=load_parameters(),
                            annual_co2={}, utc_offset_hours=9.)
        with self.assertRaisesRegex(ValueError, "Unsupported PFT"):
            prepare_drivers(forcing(1), pft="WAT", parameters=load_parameters(),
                            annual_co2=load_annual_co2(), utc_offset_hours=9.)

    def test_vpd_response_decreases_with_deficit_at_fixed_context(self):
        m = HybridFluxModel(load_parameters())
        x = torch.linspace(0, 8, 81)
        context = torch.zeros((len(x), 26))
        for code in range(10):
            with torch.no_grad():
                response = m.vpd(x, context, torch.full((len(x),), code))
            self.assertEqual(float(response[0]), 1.)
            self.assertTrue((response.diff() <= 0).all())
            self.assertTrue((response >= 0).all())


if __name__ == "__main__":
    unittest.main()

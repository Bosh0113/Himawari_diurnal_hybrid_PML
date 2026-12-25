"""Small forcing cases covering the historical hydrologic and thermal input policies."""

import unittest

import numpy as np
import pandas as pd

from h0_pml.inputs import prepare_drivers
from h0_pml.settings import load_parameters
from h0_pml.water import interception_release, prepare_water_state


class InputHistoryTest(unittest.TestCase):
    def setUp(self):
        self.parameters = load_parameters()
        times = pd.date_range("2020-03-20", periods=3 * 48, freq="30min")
        self.forcing = pd.DataFrame({
            "time": times, "Ta": 20.0, "Td": 15.0, "Pa": 100.0, "WS10": 2.0,
            "Rs": 400.0, "Rln": 320.0, "LST": 24.0, "Tskin": 21.0, "rain": 0.0,
            "LAI": 2.0, "Albedo": 0.18, "Emiss": 0.98,
        })

    def drivers(self):
        return prepare_drivers(self.forcing, pft="CRO", parameters=self.parameters,
                               annual_co2={2020: 412.45}, utc_offset_hours=0,
                               longitude=0, latitude=0)

    def test_missing_midnight_and_noon_radiation(self):
        self.forcing.loc[[0, 24], ["Rs", "LST"]] = np.nan
        self.forcing.loc[24, "Tskin"] = np.nan
        data = self.drivers()
        self.assertTrue(data.night.iloc[0])
        self.assertFalse(data.night.iloc[24])
        self.assertEqual(data.Rs.iloc[0], 0)
        self.assertTrue(np.isnan(data.Rs.iloc[24]))
        np.testing.assert_array_equal(data.thermal_source.iloc[[0, 24]], [1, 2])
        self.assertTrue(data.LST_Ta.iloc[[0, 24]].isna().all())

    def test_unknown_daily_supply_propagates_to_active_kernel_lags(self):
        self.forcing.loc[5, "rain"] = np.nan
        self.forcing.loc[75, "rain"] = 12.0
        data = self.drivers()
        release = interception_release(data)
        self.assertTrue(data.I_pulse.iloc[:48].isna().all())
        self.assertTrue(release.Ei_fixed12_mm.iloc[:72].isna().all())
        self.assertTrue(release.Ei_fixed12_mm.iloc[72:].notna().all())
        self.assertGreater(data.I_pulse.iloc[75], 0)
        self.assertAlmostEqual(release.Ei_fixed12_mm.sum(), data.I_pulse.sum(), places=6)

    def test_partial_soil_history_and_signed_energy(self):
        data = self.drivers()
        state = prepare_water_state(data, np.full(len(data), 1000.0), self.parameters)
        self.assertTrue(state.As_Ghat.lt(0).all())
        self.assertTrue(state.potential_Ghat.lt(0).all())
        self.assertTrue(state.LE_applicable.all())
        self.assertEqual(state.soil_history_pairs_Ghat.iat[-1], len(state))


if __name__ == "__main__":
    unittest.main()

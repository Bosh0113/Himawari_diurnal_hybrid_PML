"""Regression tests for the archived objective and its missing-label behavior."""
import unittest

import numpy as np
import pandas as pd
import torch

from h0_pml.model import HybridFluxModel
from h0_pml.settings import load_parameters
from h0_pml.training import _station_weights


class TrainingObjectiveTest(unittest.TestCase):
    def test_target_weights_balance_each_observed_site_independently(self):
        observations = pd.DataFrame({
            "site": ["a", "a", "b", "c"],
            "GPP": [1.0, 2.0, 3.0, np.nan],
            "LE": [np.nan, 10.0, np.nan, 20.0],
        })
        weights = _station_weights(observations, ["GPP", "LE"])
        np.testing.assert_allclose(weights, [[.25, 0], [.25, .5], [.5, 0], [0, .5]])

    def test_doubling_and_halving_multipliers_have_unit_squared_log2_penalty(self):
        model = HybridFluxModel(load_parameters())
        output = {"sf": torch.tensor([0.6, 0.8]),
                  "capacity_ratio": torch.tensor([2.0, 0.5]),
                  "m_ratio": torch.tensor([0.5, 2.0])}
        drivers = {"sf_Ghat": torch.tensor([0.4, 0.3]),
                   "LE_applicable": torch.tensor([1.0, 0.0])}
        # Both multiplier terms contribute one. Only the first soil shift is valid.
        expected = torch.tensor(0.001 * (1.0 + 1.0 + 0.2**2))
        torch.testing.assert_close(model.penalty(drivers, output), expected)

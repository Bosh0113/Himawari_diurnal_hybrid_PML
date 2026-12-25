"""Load one outer fold and replay the seed ensemble on prepared half-hour rows.

The ground model uses the full outer-training fit ('-1') for independent or
held-out rows. Inner-fold ground models are only needed to construct training
features. Each saved normalizer belongs to a particular fold and model.
"""
from __future__ import annotations

import importlib
import json
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .inputs import COMMON_FEATURES, VPD_FEATURES
from .inputs import encode_context as _encode_context
from .model import GroundHeatNet, HybridFluxModel

SEEDS = (20261117, 20261118, 20261119)
DRIVER_COLUMNS = ("Ta", "D", "Pa", "co2", "LAI", "Rs", "U2", "hc", "Rn", "Ghat", "sf_Ghat")
OUTPUT_COLUMNS = (
    "GPP", "LE", "LEc", "LEs", "LEi", "G", "As", "Gc", "Ga",
    "sf", "fVPD", "capacity_ratio", "m_ratio",
)


def encode_context(frame: pd.DataFrame, preprocessing: Mapping) -> np.ndarray:
    """Apply a fitted normalizer in its stored variable order."""
    return _encode_context(frame, preprocessing["features"], preprocessing)


def _numpy_array_helpers():
    # NumPy 2 moved array reconstruction helpers when it renamed its core module.
    prefix = "numpy._core" if int(np.__version__.split(".")[0]) >= 2 else "numpy.core"
    reconstruct = importlib.import_module(prefix + ".multiarray")._reconstruct
    frombuffer = importlib.import_module(prefix + ".numeric")._frombuffer
    return reconstruct, frombuffer


class _ArrayUnpickler(pickle.Unpickler):
    """Read old numeric preprocessing arrays without arbitrary Python imports."""

    def find_class(self, module, name):
        _reconstruct, _frombuffer = _numpy_array_helpers()

        permitted = {
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy._core.numeric", "_frombuffer"): _frombuffer,
            ("numpy.core.numeric", "_frombuffer"): _frombuffer,
            ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
        }
        if (module, name) not in permitted:
            raise pickle.UnpicklingError(f"Unexpected preprocessing type {module}.{name}")
        return permitted[module, name]


def _read_preprocessing(directory: Path, trusted_legacy: bool) -> dict:
    json_path = directory / "preprocessing.json"
    if json_path.is_file():
        with json_path.open(encoding="utf-8") as stream:
            return json.load(stream)
    if not trusted_legacy:
        raise ValueError(f"No preprocessing.json in {directory}. For a trusted historical archive, "
                         "pass trusted_legacy=True to read its numeric preprocessing.pkl.")
    with (directory / "preprocessing.pkl").open("rb") as stream:
        return _ArrayUnpickler(stream).load()


def _read_checkpoint(path: Path, trusted_legacy: bool) -> dict:
    """The original flux archives include a float32 NumPy target-scale array."""
    if not trusted_legacy:
        return torch.load(path, map_location="cpu", weights_only=True)
    reconstruct, _ = _numpy_array_helpers()
    native = reconstruct.__module__ + "." + reconstruct.__name__
    aliases = {"numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct"}
    allowed = [np.ndarray, np.dtype, type(np.dtype("float32")), reconstruct]
    allowed.extend((reconstruct, alias) for alias in aliases if alias != native)
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


class FoldEnsemble:
    """Evaluation models and their fitted context statistics for one outer fold.

    Use load_fold for research checkpoints. The explicit constructor is also
    useful for a small synthetic example with independently initialized models.
    """

    def __init__(self, ground_models: Sequence[GroundHeatNet], flux_models: Sequence[HybridFluxModel],
                 ground_preprocessing: Mapping, flux_preprocessing: Mapping, *,
                 device: str | torch.device = "cpu", batch_size: int = 65536,
                 optical_priors: Mapping | None = None):
        if not ground_models or len(ground_models) != len(flux_models):
            raise ValueError("Supply matching, nonempty ensembles of ground and flux models.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        for expected, fitted in ((COMMON_FEATURES, ground_preprocessing),
                                 (COMMON_FEATURES, flux_preprocessing["X"]),
                                 (VPD_FEATURES, flux_preprocessing["V"])):
            if tuple(fitted["features"]) != tuple(expected):
                raise ValueError("Stored feature order does not match this version of H0.")
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.ground_models = [model.to(self.device).eval() for model in ground_models]
        self.flux_models = [model.to(self.device).eval() for model in flux_models]
        self.ground_preprocessing = ground_preprocessing
        self.flux_preprocessing = flux_preprocessing
        self.optical_priors = optical_priors

    def _batches(self, frame: pd.DataFrame):
        for start in range(0, len(frame), self.batch_size):
            yield frame.iloc[start:start + self.batch_size]

    def _matrix(self, frame: pd.DataFrame, preprocessing: Mapping) -> torch.Tensor:
        return torch.as_tensor(encode_context(frame, preprocessing), dtype=torch.float32,
                               device=self.device)

    @torch.no_grad()
    def predict_ground_heat(self, frame: pd.DataFrame) -> np.ndarray:
        """Return ensemble G in W m⁻² for continuous rows before soil-state construction."""
        prep = self.ground_preprocessing
        scale, center = float(prep["target_std"]), float(prep["target_mean"])
        result = []
        for batch in self._batches(frame):
            context = self._matrix(batch, prep)
            members = [(net(context) * scale + center).cpu().numpy() for net in self.ground_models]
            result.append(np.mean(members, axis=0, dtype=np.float32))
        return np.concatenate(result) if result else np.empty(0, np.float32)

    @torch.no_grad()
    def predict_dry_fluxes(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return seed means on prepared rows, including diagnostic process outputs.

        Ghat and sf_Ghat must already be calculated on continuous history. This
        method inserts a zero interception term, as during dry-core training.
        Final LE/ET and domain masks are applied by the time-series interface.
        """
        batches = []
        for batch in self._batches(frame):
            common = self._matrix(batch, self.flux_preprocessing["X"])
            vpd = self._matrix(batch, self.flux_preprocessing["V"])
            codes = torch.as_tensor(batch["code"].to_numpy(dtype=np.int64, copy=True), device=self.device)
            drivers = {col: torch.as_tensor(batch[col].to_numpy(dtype=np.float32, copy=True),
                                            device=self.device) for col in DRIVER_COLUMNS}
            drivers["LEi"] = torch.zeros_like(drivers["Ta"])
            members = []
            for net in self.flux_models:
                outputs = net(drivers, common, vpd, codes)
                members.append(torch.stack([outputs[k] for k in OUTPUT_COLUMNS], dim=1).cpu().numpy())
            batches.append(np.mean(members, axis=0, dtype=np.float64))
        data = np.concatenate(batches) if batches else np.empty((0, len(OUTPUT_COLUMNS)))
        return pd.DataFrame(data, columns=OUTPUT_COLUMNS, index=frame.index)


def load_fold(archive: str | Path, fold: str | int, parameters: Mapping, *,
              device: str | torch.device = "cpu", seeds: Sequence[int] = SEEDS,
              batch_size: int = 65536, trusted_legacy: bool = False) -> FoldEnsemble:
    """Load H_DRY (H_VCAS) and the associated full-training ground heat models.

    archive is a directory containing models/G and models/flux/flag. fold may
    be the integer 0..9 or 'spatial0'..'spatial9'. Original NumPy preprocessors
    require trusted_legacy=True. New public bundles use JSON and tensor weights.
    """
    fold_name = f"spatial{fold}" if isinstance(fold, int) else fold
    if fold_name not in {f"spatial{i}" for i in range(10)}:
        raise ValueError("fold must specify one of the ten spatial folds.")
    root = Path(archive)
    ground_dir = root / "models" / "G" / fold_name / "-1"
    flux_dir = root / "models" / "flux" / "flag" / fold_name
    ground_prep = _read_preprocessing(ground_dir, trusted_legacy)
    flux_prep = _read_preprocessing(flux_dir, trusted_legacy)
    prior_path = root / "config" / f"{fold_name}_input_priors.json"
    optical_priors = None
    if prior_path.is_file():
        with prior_path.open(encoding="utf-8") as stream:
            optical_priors = json.load(stream)["priors"]
    ground_models, flux_models = [], []
    for seed in seeds:
        ground = _read_checkpoint(ground_dir / f"{seed}.pt", trusted_legacy)
        flux = _read_checkpoint(flux_dir / f"H_DRY_{seed}.pt", trusted_legacy)
        if ground.get("seed") != seed or flux.get("seed") != seed:
            raise ValueError(f"Checkpoint header does not match seed {seed}.")
        if (flux["mode"] != "H_VCAS" or flux["g_kind"] != "learned"
                or flux.get("energy_boundary", "flag") != "flag"):
            raise ValueError("Expected the released, signed-energy H0 flux checkpoint.")
        gnet = GroundHeatNet(ground["dim"])
        gnet.load_state_dict(ground["state_dict"])
        fluxnet = HybridFluxModel(parameters)
        fluxnet.load_state_dict(flux["state_dict"])
        ground_models.append(gnet)
        flux_models.append(fluxnet)
    return FoldEnsemble(ground_models, flux_models, ground_prep, flux_prep,
                        device=device, batch_size=batch_size, optical_priors=optical_priors)

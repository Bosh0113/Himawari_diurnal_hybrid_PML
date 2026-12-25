"""Train one spatial outer fold of the archived H0 experiment.

Each pass loads one site's continuous, preprocessed drivers. Only small,
stratified samples from those series are pooled for gradient updates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .inputs import COMMON_FEATURES, VPD_FEATURES, encode_context, fit_context
from .model import GroundHeatNet, HybridFluxModel
from .settings import load_parameters
from .water import prepare_water_state


@dataclass(frozen=True)
class TrainingSchedule:
    """Defaults are the archived budgets. Small values are useful for smoke tests."""

    seeds: tuple[int, ...] = (20261117, 20261118, 20261119)
    ground_steps: int = 1200
    flux_steps: int = 1200
    batch_size: int = 4096
    evaluate_every: int = 40

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must contain distinct integers")
        if min(self.ground_steps, self.flux_steps, self.batch_size, self.evaluate_every) < 1:
            raise ValueError("training budgets and intervals must be positive")
        if self.flux_steps % self.evaluate_every:
            raise ValueError("flux_steps must be a multiple of evaluate_every")


STAGES = (
    ("P_DRY", "P0"),
    ("HV", "H_V"),
    ("HVC", "H_VC"),
    ("HVCA", "H_VCA"),
    ("H_DRY", "H_VCAS"),
)
TARGETS = ["GPP", "LE"]
SAMPLE_SEED = 20261120
FLUX_FIELDS = (
    "Ta", "D", "Pa", "Rs", "Rn", "U2", "LAI", "co2", "hc",
    "G_formula", "Ghat", "sf_formula", "sf_Ghat", "LE_applicable",
)


def _write_json(path: Path, value) -> None:
    def serialize(item):
        if isinstance(item, (np.ndarray, np.generic)):
            return item.tolist()
        raise TypeError(f"Unexpected JSON value {type(item).__name__}")
    path.write_text(json.dumps(value, indent=2, default=serialize, allow_nan=False) + "\n")


def _model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def inner_fold(group: str) -> int:
    """Stable assignment of a spatial-group ID to one of the three G folds."""
    digest = hashlib.sha256(str(group).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % 3


def _outer_roles(stations: pd.DataFrame, fold: int) -> pd.DataFrame:
    if not 0 <= fold < 10:
        raise ValueError("fold must be in 0..9")
    meta = stations.loc[:, ["site", "spatial_group", "outer_fold"]].copy()
    if meta.isna().any().any() or meta.site.duplicated().any():
        raise ValueError("Each site must have one spatial group and outer-fold assignment")
    if not meta.outer_fold.isin(range(10)).all():
        raise ValueError("outer_fold values must be integers in 0..9")
    if meta.groupby("spatial_group").outer_fold.nunique().max() != 1:
        raise ValueError("A spatial group crosses outer folds")
    meta["role"] = np.select(
        [meta.outer_fold.eq(fold), meta.outer_fold.eq((fold + 1) % 10)],
        ["test", "validation"], default="train",
    )
    if not {"train", "validation", "test"}.issubset(meta.role.unique()):
        raise ValueError("Supply at least one site for each TRAIN, SELECT and TEST role")
    return meta.sort_values("site", kind="stable")


def _site_frame(load_site, site: str, role: str) -> pd.DataFrame:
    frame = load_site(site).copy()
    if "site" in frame and not frame.site.eq(site).all():
        raise ValueError(f"{site}: driver table contains another site")
    if "role" in frame and not frame.role.eq(role).all():
        raise ValueError(f"{site}: drivers prepared for another outer-fold role")
    frame["site"] = site
    frame["role"] = role
    frame["time"] = pd.to_datetime(frame.time)
    if frame.time.isna().any() or frame.time.duplicated().any():
        raise ValueError(f"{site}: missing or repeated local timestamps")
    return frame.sort_values("time", kind="stable").reset_index(drop=True)


def _sample_rows(frame: pd.DataFrame, role: str, ground: bool) -> pd.DataFrame:
    strata = [frame.site, frame.time.dt.year, frame.time.dt.month]
    if not ground:
        strata.append(frame.rain_phase)
    strata.append(frame.night)
    pieces = []
    for _, block in frame.groupby(strata, sort=True, observed=True):
        if ground:
            cap = 32 if bool(block.night.iloc[0]) else 64
        else:
            cap = 48 if role == "train" else 24
        pieces.append(block.sample(n=min(cap, len(block)), random_state=SAMPLE_SEED))
    return pd.concat(pieces, ignore_index=True) if pieces else frame.iloc[:0]


def _station_weights(frame: pd.DataFrame, targets: Sequence[str]) -> np.ndarray:
    """For each target separately, each observed station has equal total weight."""
    result = np.zeros((len(frame), len(targets)), dtype=np.float32)
    for j, target in enumerate(targets):
        valid = np.isfinite(frame[target])
        sites = frame.loc[valid, "site"]
        counts = sites.value_counts()
        if len(counts):
            result[valid, j] = 1.0 / (len(counts) * sites.map(counts).to_numpy())
    return result


def _optimize(model, optimizer, loss):
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training objective; inspect labels and physical inputs")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    optimizer.step()


def _fit_ground(frame, run_path, schedule, device):
    """Each returned pack is fit exclusively on the frame passed to it."""
    if frame.empty:
        raise ValueError("No eligible G observations in an inner training split")
    run_path.mkdir(parents=True)
    pre = fit_context(frame, COMMON_FEATURES)
    features = torch.as_tensor(encode_context(frame, COMMON_FEATURES, pre), device=device)
    observed = frame.G_label.to_numpy(dtype=np.float32)
    center, scale = float(observed.mean()), max(float(observed.std()), 1.0)
    pre.update(target_mean=center, target_std=scale)
    _write_json(run_path / "preprocessing.json", pre)
    targets = torch.as_tensor((observed - center) / scale, device=device)
    weights = _station_weights(frame, ["G_label"])[:, 0]
    weights = torch.as_tensor(weights / weights.mean(), device=device)
    members = []
    for seed in schedule.seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = GroundHeatNet(features.shape[1]).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
        for _ in range(schedule.ground_steps):
            index = rng.integers(len(frame), size=min(schedule.batch_size, len(frame)))
            index = torch.as_tensor(index, device=device)
            residual = net(features[index]) - targets[index]
            loss = (residual.square() * weights[index]).sum() / weights[index].sum()
            _optimize(net, optimizer, loss)
        torch.save({"state_dict": _model_state(net), "dim": features.shape[1], "seed": seed,
                    "steps": schedule.ground_steps}, run_path / f"{seed}.pt")
        members.append(net.eval())
    return pre, members


@torch.no_grad()
def _predict_ground(frame, pack, device):
    pre, models = pack
    features = encode_context(frame, COMMON_FEATURES, pre)
    chunks = []
    for start in range(0, len(frame), 65536):
        x = torch.as_tensor(features[start:start + 65536], device=device)
        preds = [m(x).cpu().numpy() * pre["target_std"] + pre["target_mean"] for m in models]
        chunks.append(np.mean(preds, axis=0))
    return np.concatenate(chunks)


@dataclass
class FluxBatch:
    drivers: dict[str, Tensor]
    context: Tensor
    vpd_context: Tensor
    code: Tensor
    targets: Tensor
    weights: Tensor

    @classmethod
    def from_frame(cls, frame, pre, device):
        def tensor(array):
            return torch.as_tensor(np.asarray(array).copy(), device=device)
        x = {k: tensor(frame[k].to_numpy(dtype=np.float32)) for k in FLUX_FIELDS}
        # LEi was zero during dry fitting. Only the fixed kernel adds it on replay.
        x["LEi"] = torch.zeros_like(x["Ghat"])
        invalid = x["LE_applicable"].eq(0)
        for key in ("sf_formula", "sf_Ghat"):
            x[key] = torch.where(invalid & ~torch.isfinite(x[key]), 0.0, x[key])
        return cls(x, tensor(encode_context(frame, COMMON_FEATURES, pre["X"])),
                   tensor(encode_context(frame, VPD_FEATURES, pre["V"])),
                   tensor(frame.code.to_numpy(dtype=np.int64)),
                   tensor(frame[TARGETS].fillna(0).to_numpy(dtype=np.float32)),
                   tensor(_station_weights(frame, TARGETS)))

    def take(self, index) -> FluxBatch:
        return FluxBatch({k: v[index] for k, v in self.drivers.items()},
                         self.context[index], self.vpd_context[index], self.code[index],
                         self.targets[index], self.weights[index])


def _errors(model, batch, scale):
    output = model(batch.drivers, batch.context, batch.vpd_context, batch.code)
    pred = torch.stack([output[name] for name in TARGETS], dim=1)
    return ((pred - batch.targets) / scale).square() * batch.weights, output


def _joint_mean(sse, weight_sum) -> Tensor:
    available = weight_sum > 0
    if not available.any():
        raise ValueError("No valid GPP or LE labels in this sample")
    return (sse[available] / weight_sum[available]).mean()


@torch.no_grad()
def _score(model, batch, scale):
    model.eval()
    sse = torch.zeros_like(scale)
    for lo in range(0, len(batch.code), 65536):
        errors, _ = _errors(model, batch.take(slice(lo, lo + 65536)), scale)
        sse += errors.sum(dim=0)
    score = float(_joint_mean(sse, batch.weights.sum(dim=0)).item())
    if not np.isfinite(score):
        raise ValueError("Nonfinite selection loss")
    return score


def _fit_flux(train, select, parameters, run_path, schedule, device):
    run_path.mkdir(parents=True)
    target_scale = train[TARGETS].to_numpy(dtype=np.float32)
    scale = np.nanstd(target_scale, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 0.01), scale, 1.0)
    pre = {"X": fit_context(train, COMMON_FEATURES),
           "V": fit_context(train, VPD_FEATURES), "target_std": scale}
    _write_json(run_path / "preprocessing.json", pre)
    scale = torch.as_tensor(scale, device=device)
    if not train.dry_core.any() or not select.dry_core.any():
        raise ValueError("No dry-core flux samples in TRAIN or SELECT; check rain and history")
    train = FluxBatch.from_frame(train.loc[train.dry_core], pre, device)
    select = FluxBatch.from_frame(select.loc[select.dry_core], pre, device)
    records = []
    for seed in schedule.seeds:
        parent_state = None
        for file_prefix, stage in STAGES:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = HybridFluxModel(parameters, stage=stage).to(device)
            if parent_state is not None:
                model.load_state_dict(parent_state)
            optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                         lr=0.01 if stage == "P0" else 0.003)
            best_score = _score(model, select, scale)
            best_step, best_state = 0, _model_state(model)
            trace = [{"step": 0, "select_joint_MSE": best_score}]
            for step in range(1, schedule.flux_steps + 1):
                model.train()
                ix = rng.integers(len(train.code), size=min(schedule.batch_size, len(train.code)))
                batch = train.take(torch.as_tensor(ix, device=device))
                errors, output = _errors(model, batch, scale)
                loss = _joint_mean(errors.sum(dim=0), batch.weights.sum(dim=0))
                _optimize(model, optimizer, loss + model.penalty(batch.drivers, output))
                if step % schedule.evaluate_every == 0:
                    score = _score(model, select, scale)
                    trace.append({"step": step, "select_joint_MSE": score})
                    if score < best_score:
                        best_step, best_score, best_state = step, score, _model_state(model)
            log = {"selected_step": best_step, "select_joint_MSE": best_score,
                   "steps": schedule.flux_steps, "trace": trace}
            torch.save({"state_dict": best_state, "mode": stage,
                        "g_kind": "formula" if stage == "P0" else "learned",
                        "energy_boundary": "flag", "seed": seed, "log": log},
                       run_path / f"{file_prefix}_{seed}.pt")
            parent_state = best_state
            records.append(dict(stage=file_prefix, seed=seed, selected_step=best_step,
                                select_joint_MSE=best_score))
    return records


def train_fold(stations: pd.DataFrame, load_site: Callable[[str], pd.DataFrame],
               parameters: Mapping, output: str | Path, *, fold: int,
               schedule: TrainingSchedule = TrainingSchedule(), device: str = "cuda") -> Path:
    """Fit G and H0 for one outer fold and write a reloadable checkpoint bundle.

    stations contains site, spatial_group and outer_fold. load_site(site) returns
    that site's continuous half-hourly drivers prepared for this fold, with QC
    labels G_label, G_QC0, GPP and LE. TEST tables are never opened here.
    """
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use device='cpu' for small tests.")
    roles = _outer_roles(stations, fold)
    active = roles.loc[roles.role.ne("test")]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".h0-fit-") as temporary:
        bundle = Path(temporary) / "bundle"
        split = f"spatial{fold}"
        ground_samples = []
        for row in active.loc[active.role.eq("train")].itertuples():
            data = _site_frame(load_site, row.site, row.role)
            valid = (data.G_QC0.eq(True) & data.core_ready & data.native_safe
                     & data.G_label.between(-2000, 2000))
            subset = _sample_rows(data.loc[valid], row.role, ground=True).copy()
            subset["inner_fold"] = inner_fold(row.spatial_group)
            ground_samples.append(subset)
        ground = pd.concat(ground_samples, ignore_index=True)
        ground_packs = {}
        for excluded in (-1, 0, 1, 2):
            source = ground if excluded == -1 else ground.loc[ground.inner_fold.ne(excluded)]
            folder = bundle / "models" / "G" / split / str(excluded)
            ground_packs[excluded] = _fit_ground(source, folder, schedule, device)
        samples = {"train": [], "validation": []}
        for row in active.itertuples():
            data = _site_frame(load_site, row.site, row.role)
            pack_index = inner_fold(row.spatial_group) if row.role == "train" else -1
            ground_heat = _predict_ground(data, ground_packs[pack_index], device)
            data = prepare_water_state(data, ground_heat, parameters)
            # Labels are independently screened. A night row may still supervise LE.
            data.loc[data.night, "GPP"] = np.nan
            data.loc[~data.LE_applicable, "LE"] = np.nan
            eligible = data.core_ready & data.native_safe & data[TARGETS].notna().any(axis=1)
            samples[row.role].append(_sample_rows(data.loc[eligible], row.role, ground=False))
        train, select = [pd.concat(samples[r], ignore_index=True) for r in ("train", "validation")]
        if train.empty or select.empty:
            raise ValueError("No eligible flux labels in TRAIN or SELECT")
        records = _fit_flux(train, select, parameters, bundle / "models" / "flux" / "flag" / split,
                            schedule, device)
        _write_json(bundle / "pft_parameters.json", parameters.get("parameters", parameters))
        _write_json(bundle / "training_manifest.json", {
            "outer_fold": fold, "selection_fold": (fold + 1) % 10,
            "sites_per_role": roles.role.value_counts().to_dict(),
            "sampled_G_labels": len(ground), "sampled_flux_rows": len(train),
            "sampled_selection_rows": len(select), "dry_train_rows": int(train.dry_core.sum()),
            "dry_selection_rows": int(select.dry_core.sum()), "schedule": asdict(schedule),
            "device": str(device), "selection": records,
        })
        roles.to_csv(bundle / "site_roles.csv", index=False)
        # Commit only a complete fold. Concurrent writers cannot replace a finished bundle.
        bundle.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, required=True,
                        help="CSV with site, spatial_group, outer_fold, drivers")
    parser.add_argument("--parameters", type=Path,
                        help="PFT parameter JSON; defaults to the packaged table")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New checkpoint bundle directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    stations = pd.read_csv(args.stations, dtype={"site": str, "spatial_group": str})
    paths = stations.set_index("site")["drivers"]

    def load_site(site):
        path = args.stations.parent / paths.at[site]
        frame = pd.read_csv(path, parse_dates=["time", "Date"])
        for name in ("night", "core_ready", "native_safe", "G_QC0"):
            if name in frame and frame[name].dtype != bool:
                frame[name] = frame[name].map({0: False, 1: True, "True": True, "False": False})
                if frame[name].isna().any():
                    raise ValueError(f"{site}: invalid boolean encoding in {name}")
                frame[name] = frame[name].astype(bool)
        return frame

    if args.parameters:
        raw = json.loads(args.parameters.read_text())
        parameters = raw.get("parameters", raw)
    else:
        parameters = load_parameters()
    train_fold(stations, load_site, parameters, args.output, fold=args.fold, device=args.device)
    print(f"Saved fold {args.fold} to {args.output}")


if __name__ == "__main__":
    main()

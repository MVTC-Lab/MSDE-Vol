"""Shared refitting routines used by the historical 65-asset runner.

The caller supplies the horizon, seed and support. The published replay uses
the selected checkpoints through evaluation/reproduce.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from baselines import LogHAR, QLIKEHAR
from publication_benchmark.easy_batch import (
    DLinearAdapter, DLinearConfig, GARCHAdapter, GARCHForecastRequest,
    HARQAdapter, HARQForecastRequest, HARQTrainingBatch, LSTMAdapter,
    SequenceBatch, XGBoostAdapter, XGBoostConfig,
)
from publication_benchmark.framework import (
    BenchmarkContractError, PredictionKey, canonical_metrics,
    ITransformerAdapter, PatchTSTAdapter, TransformerBatch, TB_CONFIG,
    seed_everything, time_marks, load_checkpoint,
    save_cache, save_checkpoint,
)


# Panel records and baseline history lengths


MODEL_PARAMETERS = {"log_har": 4, "harq": 5, "qlike_har": 4, "garch": 0, "xgboost": 0, "lstm": 6833,
              "dlinear": 46, "timebridge": 117909, "c0": 5617, "itransformer": 6355969, "patchtst": 6325763}


@dataclass(frozen=True)
class DevelopmentRows:
    asset: str
    market: str
    dates: np.ndarray
    target_dates: np.ndarray
    target_end_dates: np.ndarray
    values: np.ndarray
    target: np.ndarray
    target_rv: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    read_audit: dict[str, Any]

    @property
    def q0(self) -> np.ndarray:
        return 0.5 * np.log(self.values[:, 13]) - self.values[:, 14]


FEATURE_COLUMNS = ("daily_return", "high_low_log_range", "log_volume", "log_activity", "activity_available", "taker_buy_ratio", "orderflow_available", "log_har_rv_w", "log_har_rv_m", "upside_rv", "downside_rv", "bipower_variation", "jump_variation", "realized_quarticity", "current_log_rv")


# Equal-asset fitting and TimeBridge inputs


H1 = "H1"


PILOT_SEED = 2026


TB_HISTORY = 24


class PilotBlocked(RuntimeError):
    pass


@dataclass
class AssetData:
    asset: str
    market: str
    path: str
    dates: np.ndarray
    target_dates: np.ndarray
    values: np.ndarray
    target: np.ndarray
    target_rv: np.ndarray
    train_for_scaler: np.ndarray
    train: np.ndarray
    validation: np.ndarray

    @property
    def q0(self) -> np.ndarray:
        return 0.5 * np.log(self.values[:, 13]) - self.values[:, 14]


@dataclass(frozen=True)
class C0Statistics:
    """Frozen C0 per-asset eligible-TRAIN scaler state."""

    feature_mean: np.ndarray
    feature_std: np.ndarray
    q0_mean: float
    q0_std: float
    target_mean: float
    target_std: float


def canonical_c0_statistics(data: AssetData) -> C0Statistics:
    """Implement the C0 authority's raw eligible-TRAIN statistic formula."""
    values = np.asarray(data.values[data.train], dtype=np.float64)
    q0 = np.asarray(data.q0[data.train], dtype=np.float64)
    target = np.asarray(data.target[data.train], dtype=np.float64)
    if values.size == 0 or q0.size == 0 or target.size == 0:
        raise PilotBlocked(f"{data.asset}: no eligible C0 TRAIN origins")
    feature_std = values.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    q0_std = max(float(q0.std()), 1e-8)
    target_std = float(target.std())
    if not np.isfinite(target_std) or target_std <= 0.0:
        raise PilotBlocked(f"{data.asset}: invalid canonical C0 target scale")
    return C0Statistics(
        feature_mean=values.mean(axis=0), feature_std=feature_std,
        q0_mean=float(q0.mean()), q0_std=q0_std,
        target_mean=float(target.mean()), target_std=target_std,
    )


def equal_asset_weight_audit(asset_train_counts: dict[str, int], batch_size: int = 64) -> dict[str, Any]:
    """Audit sum(MSE_batch * batch_n/(47 * asset_train_n)) per epoch."""
    if len(asset_train_counts) != 47 or any(count <= 0 for count in asset_train_counts.values()):
        raise PilotBlocked("C0 equal-asset audit requires exactly 47 positive asset train counts")
    weights = {
        asset: sum(min(batch_size, count - start) / (47 * count) for start in range(0, count, batch_size))
        for asset, count in sorted(asset_train_counts.items())
    }
    per_asset_target = 1.0 / 47.0
    total = sum(weights.values())
    error = max([abs(value - per_asset_target) for value in weights.values()] + [abs(total - 1.0)])
    if error > 1e-12:
        raise PilotBlocked(f"C0 equal-asset objective weight identity failed: {error}")
    return {
        "formula": "mean_batch_loss * batch_n / (47 * asset_train_n)",
        "asset_count": 47,
        "per_asset_target_weight": per_asset_target,
        "total_effective_weight": total,
        "max_weight_error": error,
        "pass": True,
    }


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def keys(data: AssetData, indices: np.ndarray) -> tuple[PredictionKey, ...]:
    return tuple(PredictionKey(data.asset, H1, str(data.target_dates[index])) for index in indices)


class C0Adapter:
    """Thin C0 trainer; model body remains models.MSDE_Vol.C0 unchanged."""

    model_id = "c0"
    seed = PILOT_SEED

    def __init__(self, statistics: dict[str, C0Statistics]) -> None:
        from models.MSDE_Vol import C0

        self._model_cls = C0
        self.model: nn.Module | None = None
        self.statistics = dict(statistics)
        self.selected_epoch: int | None = None
        self.equal_asset_weight_audit: dict[str, Any] | None = None

    @staticmethod
    def _groups(batch: SequenceBatch) -> dict[str, np.ndarray]:
        return LSTMAdapter._asset_indices(batch)

    def _tensors(self, batch: SequenceBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x = np.asarray(batch.x_history, dtype=np.float32).copy()
        q = np.asarray(batch.terminal_q0, dtype=np.float32).copy()
        y = None if batch.target_log_rv is None else np.asarray(batch.target_log_rv, dtype=np.float32).copy()
        for asset, indices in self._groups(batch).items():
            if asset not in self.statistics:
                raise BenchmarkContractError(f"C0 has no TRAIN statistics for {asset}")
            state = self.statistics[asset]
            x[indices] = (x[indices] - state.feature_mean) / state.feature_std
            q[indices] = (q[indices] - state.q0_mean) / state.q0_std
        return torch.tensor(x), torch.tensor(q), None if y is None else torch.tensor(y).reshape(-1, 1)

    def _raw(self, standardized: torch.Tensor, batch: SequenceBatch, positions: np.ndarray | None = None) -> torch.Tensor:
        result = standardized.clone()
        source_positions = np.arange(len(batch.keys), dtype=np.int64) if positions is None else np.asarray(positions, dtype=np.int64)
        for asset, indices in self._groups(batch).items():
            local = np.flatnonzero(np.isin(source_positions, indices))
            if local.size:
                state = self.statistics[asset]
                result[torch.tensor(local)] = state.target_mean + state.target_std * result[torch.tensor(local)]
        return result

    def fit(self, train: SequenceBatch, select: SequenceBatch) -> "C0Adapter":
        if train.split != "TRAIN" or select.split != "VAL_SELECT" or train.target_log_rv is None or select.target_log_rv is None:
            raise BenchmarkContractError("C0 requires TRAIN and VAL_SELECT batches with targets")
        if set(self._groups(train)) != set(self.statistics):
            raise BenchmarkContractError("C0 fixed statistics/assets do not match the TRAIN batch")
        self.equal_asset_weight_audit = equal_asset_weight_audit({asset: len(indices) for asset, indices in self._groups(train).items()})
        train_x, train_q, train_y = self._tensors(train)
        select_x, select_q, select_y = self._tensors(select)
        seed_everything(self.seed)
        self.model = self._model_cls()
        if sum(parameter.numel() for parameter in self.model.parameters()) != 5617:
            raise PilotBlocked("C0 parameter identity mismatch")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.0001)
        groups = self._groups(train)
        best_state, best_loss, stale = None, float("inf"), 0
        for epoch in range(30):
            self.model.train()
            for asset_number, asset in enumerate(sorted(groups)):
                indices = groups[asset]
                order = np.random.default_rng(self.seed + epoch * 1009 + asset_number).permutation(indices)
                for start in range(0, order.size, 64):
                    current = order[start:start + 64]
                    prediction = self._raw(self.model(train_x[current], train_q[current]), train, current)
                    loss = F.mse_loss(prediction, train_y[current], reduction="mean") * (current.size / (len(groups) * indices.size))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
            self.model.eval()
            with torch.no_grad():
                prediction = self._raw(self.model(select_x, select_q), select)
                validation_loss = float(np.mean([F.mse_loss(prediction[ix], select_y[ix]).item() for ix in self._groups(select).values()]))
            if validation_loss < best_loss:
                best_loss, stale, self.selected_epoch = validation_loss, 0, epoch + 1
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
            else:
                stale += 1
                if stale >= 6:
                    break
        if best_state is None:
            raise PilotBlocked("C0 selection failed")
        self.model.load_state_dict(best_state, strict=True)
        self.model.eval()
        return self

    def predict(self, evaluation: SequenceBatch) -> tuple[tuple[PredictionKey, ...], np.ndarray]:
        if self.model is None or evaluation.split != "VAL_EVAL":
            raise BenchmarkContractError("C0 requires a selected model and VAL_EVAL")
        x, q, _ = self._tensors(evaluation)
        with torch.no_grad():
            prediction = self._raw(self.model(x, q), evaluation).reshape(-1).numpy().astype(np.float64)
        return evaluation.keys, prediction


def make_timebridge_model() -> nn.Module:
    from baselines.timebridge import Model

    config = SimpleNamespace(**TB_CONFIG)
    return Model(config)


def timebridge_data(data: AssetData, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    mean = data.values[data.train_for_scaler].mean(axis=0)
    std = data.values[data.train_for_scaler].std(axis=0)
    std[std < 1e-8] = 1.0
    scaled = (data.values - mean) / std
    target_mean, target_std = float(mean[-1]), float(std[-1])
    marks = time_marks(data.dates)
    x = np.stack([scaled[index - TB_HISTORY + 1:index + 1] for index in indices]).astype(np.float32)
    x_mark = np.stack([marks[index - TB_HISTORY + 1:index + 1] for index in indices]).astype(np.float32)
    y = ((data.target[indices] - target_mean) / target_std).astype(np.float32)
    return x, x_mark, y, target_mean, target_std


def _tb_forward(model: nn.Module, x: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
    return model(x, marks, None, None)[:, -1, -1:]


def timebridge_fit_predict(
    data: AssetData,
    train_ix: np.ndarray,
    select_ix: np.ndarray,
    eval_ix: np.ndarray,
    checkpoint: Path,
    gpu: int,
    seed: int = PILOT_SEED,
    fit_only: bool = False,
) -> dict[str, Any]:
    """Fit the frozen TimeBridge contract, optionally deferring inference.

    ``seed=PILOT_SEED`` and ``fit_only=False`` preserve the historical call exactly.
    The continuation runner supplies a preregistered seed and uses ``fit_only``
    so every selected checkpoint exists before any VAL_EVAL inference starts.
    """
    seed_everything(seed)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    model = make_timebridge_model().to(device)
    tx, tm, ty, target_mean, target_std = timebridge_data(data, train_ix)
    sx, sm, sy, _, _ = timebridge_data(data, select_ix)
    ex, em, _, _, _ = timebridge_data(data, eval_ix)
    optimizer = torch.optim.Adam(model.parameters(), lr=TB_CONFIG["learning_rate"])
    generator = torch.Generator().manual_seed(seed)
    best, best_loss, stale, selected_epoch = None, float("inf"), 0, None
    for epoch in range(TB_CONFIG["train_epochs"]):
        model.train()
        for current in torch.randperm(len(tx), generator=generator).split(TB_CONFIG["batch_size"]):
            # NumPy squeezes a dimension when indexed by a one-element
            # torch.Tensor (the final TRAIN batch for some assets).  Convert
            # the permutation chunk to an ndarray index first so singleton
            # batches retain the canonical [B, history, channels] shape.
            batch_indices = current.detach().cpu().numpy()
            batch_x = torch.tensor(tx[batch_indices], device=device)
            batch_m = torch.tensor(tm[batch_indices], device=device)
            batch_y = torch.tensor(ty[batch_indices, None], device=device)
            prediction = _tb_forward(model, batch_x, batch_m)
            # Source TimeBridge time_freq_mae; for pred_len=1 both terms are identical absolute loss.
            loss = (prediction - batch_y).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            select_prediction = _tb_forward(model, torch.tensor(sx, device=device), torch.tensor(sm, device=device))
            select_loss = float(F.mse_loss(select_prediction, torch.tensor(sy[:, None], device=device)))
        if select_loss < best_loss:
            best_loss, stale, selected_epoch = select_loss, 0, epoch + 1
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= TB_CONFIG["patience"]:
                break
        if epoch + 1 >= 3:
            lr = TB_CONFIG["learning_rate"] * (0.9 ** (epoch + 1 - 3))
            for group in optimizer.param_groups:
                group["lr"] = lr
    if best is None:
        raise PilotBlocked(f"{data.asset}: TimeBridge selection failed")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=checkpoint.parent, prefix=f".{checkpoint.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({"state_dict": best, "selected_epoch": selected_epoch, "config": TB_CONFIG}, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, checkpoint)
    finally:
        if temporary.exists():
            temporary.unlink()
    if fit_only:
        return {
            "asset": data.asset,
            "selected_epoch": selected_epoch,
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha(checkpoint),
            "device": str(device),
            "seed": seed,
            "inference_performed": False,
        }
    model.load_state_dict(best, strict=True)
    model.eval()
    with torch.no_grad():
        prediction = _tb_forward(model, torch.tensor(ex, device=device), torch.tensor(em, device=device)).reshape(-1).cpu().numpy()
    return {
        "asset": data.asset,
        "keys": keys(data, eval_ix),
        "prediction": (target_mean + target_std * prediction).astype(np.float64),
        "selected_epoch": selected_epoch,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "device": str(device),
    }


# Selected TimeBridge checkpoint replay


def timebridge_checkpoint_replay(
    data: AssetData,
    eval_ix: np.ndarray,
    checkpoint: Path,
    gpu: int,
) -> dict[str, object]:
    """Strict-load one frozen selected checkpoint and replay VAL_EVAL only."""
    if not checkpoint.is_file():
        raise PilotBlocked(f"{data.asset}: missing frozen TimeBridge checkpoint")
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (RuntimeError, ValueError, TypeError) as error:
        raise PilotBlocked(f"{data.asset}: unreadable frozen TimeBridge checkpoint") from error
    if not isinstance(saved, dict) or set(saved) != {"state_dict", "selected_epoch", "config"}:
        raise PilotBlocked(f"{data.asset}: TimeBridge checkpoint container identity")
    if saved["config"] != TB_CONFIG:
        raise PilotBlocked(f"{data.asset}: TimeBridge checkpoint config identity")
    epoch = saved["selected_epoch"]
    if not isinstance(epoch, int) or not 1 <= epoch <= TB_CONFIG["train_epochs"]:
        raise PilotBlocked(f"{data.asset}: TimeBridge selected epoch identity")
    state = saved["state_dict"]
    if not isinstance(state, dict) or not state or any(not torch.isfinite(value).all() for value in state.values() if isinstance(value, torch.Tensor)):
        raise PilotBlocked(f"{data.asset}: TimeBridge checkpoint tensor identity")
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    model = make_timebridge_model().to(device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise PilotBlocked(f"{data.asset}: TimeBridge strict-load failed") from error
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    if parameter_count != 117909:
        raise PilotBlocked(f"{data.asset}: TimeBridge parameter identity")
    ex, em, _, target_mean, target_std = timebridge_data(data, eval_ix)
    model.eval()
    with torch.no_grad():
        prediction = _tb_forward(
            model, torch.tensor(ex, device=device), torch.tensor(em, device=device)
        ).reshape(-1).cpu().numpy()
    return {
        "asset": data.asset,
        "keys": keys(data, eval_ix),
        "prediction": (target_mean + target_std * prediction).astype(np.float64),
        "selected_epoch": epoch,
        "parameter_count": parameter_count,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": _sha(checkpoint),
        "strict_load": True,
        "device": str(device),
    }


# Direct-horizon fitting, caching and evaluation


ROOT = Path(__file__).resolve().parents[2]


HORIZON = "H5_POINT"


DATASET = "H5_POINT"


TARGET = "log(RV[t+5])"


SEED = 2026


ASSET_COUNT = 47


VAL_SELECT_COUNT = 6317


VAL_EVAL_COUNT = 6324


SUPPORT_SHA = "5cb9ff89abe15a31716c48ea69475c27c34b2c01123cc6858eb38a252655d1e2"


DETERMINISTIC = {"log_har", "harq", "qlike_har", "garch"}


POOLED = {"lstm", "dlinear", "c0", "itransformer", "patchtst"}


PARAMETERS = MODEL_PARAMETERS


@dataclass(frozen=True)
class H5Context:
    paths: Mapping[str, Path]
    data: Mapping[str, DevelopmentRows]
    pilot_data: Mapping[str, AssetData]
    indices: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    support: Mapping[str, Mapping[str, Any]]
    support_sha: str


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_obj(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)
    return _sha(path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> str:
    return _atomic_bytes(path, (json.dumps(dict(value), indent=2, sort_keys=True, default=str) + "\n").encode())


def _keys(item: DevelopmentRows, positions: np.ndarray) -> tuple[PredictionKey, ...]:
    return tuple(PredictionKey(item.asset, DATASET, str(item.target_dates[int(i)])) for i in positions)


def _seq_batch(context: H5Context, split: str, part: int) -> SequenceBatch:
    batches = []
    for asset in sorted(context.data):
        item = context.data[asset]
        positions = context.indices[asset][part]
        x = np.stack([item.values[i - 22 + 1:i + 1] for i in positions]).astype(np.float32)
        batches.append(SequenceBatch(_keys(item, positions), x, item.q0[positions, None].astype(np.float32), split, item.target[positions].astype(np.float32)))
    return SequenceBatch(tuple(k for batch in batches for k in batch.keys), np.concatenate([b.x_history for b in batches]), np.concatenate([b.terminal_q0 for b in batches]), split, np.concatenate([b.target_log_rv for b in batches]))


def _transformer_batch(context: H5Context, split: str, part: int) -> TransformerBatch:
    keys: list[PredictionKey] = []
    values: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for asset in sorted(context.data):
        item = context.data[asset]
        original_positions = context.indices[asset][part]
        positions = original_positions[original_positions >= 95]
        if split == "VAL_EVAL" and len(positions) != len(original_positions):
            raise BenchmarkContractError("H5_TRANSFORMER_SUPPORT_FILTER_BLOCKED")
        keys.extend(_keys(item, positions))
        values.append(np.stack([item.values[i - 95:i + 1] for i in positions]).astype(np.float32))
        targets.append(item.target[positions].astype(np.float32))
    if not values:
        raise BenchmarkContractError("H5_TRANSFORMER_SUPPORT_BLOCKED")
    return TransformerBatch(tuple(keys), np.concatenate(values), split, np.concatenate(targets))


def _history_origin_counts(context: H5Context) -> dict[str, Any]:
    """Report mechanical history eligibility without reading performance."""
    parts = {"TRAIN": 0, "VAL_SELECT": 1, "VAL_EVAL": 2}
    base = {split: sum(len(context.indices[asset][part]) for asset in context.data) for split, part in parts.items()}
    history24 = {split: sum(int(np.count_nonzero(context.indices[asset][part] >= TB_HISTORY - 1)) for asset in context.data) for split, part in parts.items()}
    history96 = {split: sum(int(np.count_nonzero(context.indices[asset][part] >= 95)) for asset in context.data) for split, part in parts.items()}
    if base["VAL_SELECT"] != VAL_SELECT_COUNT or base["VAL_EVAL"] != VAL_EVAL_COUNT:
        raise BenchmarkContractError("H5_BASE_SUPPORT_COUNT_BLOCKED")
    if history24["VAL_SELECT"] != base["VAL_SELECT"] or history24["VAL_EVAL"] != base["VAL_EVAL"]:
        raise BenchmarkContractError("H5_TIMEBRIDGE_SUPPORT_FILTER_BLOCKED")
    if history96["VAL_SELECT"] != base["VAL_SELECT"] or history96["VAL_EVAL"] != base["VAL_EVAL"]:
        raise BenchmarkContractError("H5_TRANSFORMER_SUPPORT_FILTER_BLOCKED")
    return {
        "history22_base": base,
        "history24_timebridge": history24,
        "history96_transformer": history96,
        "filtered": {
            "history24": {split: base[split] - history24[split] for split in parts},
            "history96": {split: base[split] - history96[split] for split in parts},
        },
    }


def _config_identity(model: str) -> dict[str, Any]:
    if model == "xgboost": return {"model": model, "config": vars(XGBoostConfig(random_state=SEED))}
    if model == "lstm": return {"model": model, "config": vars(__import__("publication_benchmark.easy_batch", fromlist=["LSTMConfig"]).LSTMConfig(seed=SEED))}
    if model == "dlinear": return {"model": model, "config": vars(DLinearConfig(seed=SEED))}
    if model == "timebridge": return {"model": model, "config": TB_CONFIG}
    if model == "c0": return {"model": model, "config": "C0 frozen 5617 pooled equal-asset AdamW"}
    if model in {"itransformer", "patchtst"}:
        from publication_benchmark.framework import model_config
        return {"model": model, "config": vars(model_config(model))}
    return {"model": model, "config": "frozen deterministic direct-H contract"}


def _config_sha(model: str) -> str:
    return _sha_obj(_config_identity(model))


def _model_dir(root: Path, model: str) -> Path:
    return root / model


def _cache_path(root: Path, model: str, asset: str) -> Path:
    return _model_dir(root, model) / "prediction_cache" / f"{asset}.npz"


def _cache_metadata(context: H5Context, model: str, asset: str) -> dict[str, Any]:
    return {"asset": asset, "model": model, "seed": SEED, "horizon": HORIZON, "target": TARGET,
            "target_dates": [x["forecast_date"] for x in context.support[asset]["forecast_keys"]],
            "support_sha": context.support[asset]["support_sha256"], "common_support_sha": context.support_sha,
            "config_sha": _config_sha(model)}


def _write_cache(context: H5Context, root: Path, model: str, asset: str, prediction: np.ndarray) -> str:
    expected = context.support[asset]
    values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if values.size != int(expected["origin_count"]) or not np.isfinite(values).all():
        raise BenchmarkContractError("H5_CACHE_PAYLOAD_BLOCKED")
    path = _cache_path(root, model, asset)
    record = save_cache(path, _cache_metadata(context, model, asset), values)
    return record["file_sha256"]


def _load_cache(context: H5Context, root: Path, model: str, asset: str) -> tuple[np.ndarray, str] | None:
    path = _cache_path(root, model, asset)
    if not path.exists():
        return None
    from publication_benchmark.framework import load_cache
    loaded = load_cache(path, _cache_metadata(context, model, asset))
    values = np.asarray(loaded["prediction"], dtype=np.float64).reshape(-1)
    if values.size != int(context.support[asset]["origin_count"]) or not np.isfinite(values).all():
        raise BenchmarkContractError("H5_CACHE_IDENTITY_BLOCKED")
    return values, loaded["file_sha256"]


def _save_pickle(path: Path, value: Any) -> str:
    return _atomic_bytes(path, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))


def _deterministic_fit(context: H5Context, model: str, checkpoint: Path) -> dict[str, Any]:
    if checkpoint.exists():
        record = pickle.loads(checkpoint.read_bytes())
        if record.get("model") != model or record.get("horizon") != HORIZON or record.get("support_sha") != context.support_sha:
            raise BenchmarkContractError("H5_DETERMINISTIC_CHECKPOINT_CONFLICT")
        return record
    if list(checkpoint.parent.parent.glob("prediction_cache/*.npz")):
        raise BenchmarkContractError("H5_CACHE_WITHOUT_CHECKPOINT_BLOCKED")
    fitted: dict[str, Any] = {}
    for asset in sorted(context.data):
        item = context.data[asset]
        train, _, _ = context.indices[asset]
        frame = pd.DataFrame(item.values, columns=FEATURE_COLUMNS)
        frame["target"] = item.target
        if model in {"log_har", "qlike_har"}:
            adapter = (LogHAR if model == "log_har" else QLIKEHAR)().fit(frame, train, target_column="target")
        elif model == "harq":
            batch = HARQTrainingBatch(asset, np.exp(np.stack([item.values[i - 22 + 1:i + 1, 14] for i in train])), np.stack([item.values[i - 22 + 1:i + 1, 13] for i in train]), item.target_rv[train])
            adapter = HARQAdapter().fit((batch,))
        else:
            mask = np.asarray(context.pilot_data[asset].train_for_scaler, dtype=bool)
            if mask.shape != (len(item.values),) or not mask.any():
                raise BenchmarkContractError("H5_GARCH_TRAIN_PREFIX_IDENTITY_BLOCKED")
            adapter = GARCHAdapter().fit({asset: item.values[mask, 0]})
        fitted[asset] = adapter
    record = {"model": model, "horizon": HORIZON, "seed": "", "support_sha": context.support_sha, "config_sha": _config_sha(model), "fitted": fitted}
    _save_pickle(checkpoint, record)
    # Re-open the durable container before any inference.
    return pickle.loads(checkpoint.read_bytes())


def _deterministic_predict(context: H5Context, model: str, record: Mapping[str, Any], asset: str) -> np.ndarray:
    item = context.data[asset]
    _, _, evaluate = context.indices[asset]
    adapter = record["fitted"][asset]
    if model in {"log_har", "qlike_har"}:
        frame = pd.DataFrame(item.values, columns=FEATURE_COLUMNS)
        frame["target"] = item.target
        return np.asarray(adapter.predict(frame, evaluate), dtype=np.float64)
    if model == "harq":
        requests = (HARQForecastRequest(k, np.exp(item.values[i - 22 + 1:i + 1, 14]), item.values[i - 22 + 1:i + 1, 13]) for k, i in zip(_keys(item, evaluate), evaluate))
    else:
        requests = (GARCHForecastRequest(k, item.values[:int(i) + 1, 0]) for k, i in zip(_keys(item, evaluate), evaluate))
    records = adapter.predict(requests)
    if model == "harq":
        disclosure = dict(adapter.last_audit.get(asset, {}))
        if "replacement_count" not in disclosure:
            raise BenchmarkContractError("H5_HARQ_DISCLOSURE_BLOCKED")
        disclosure["published_bpq_replacement_policy"] = HARQAdapter.specification["domain_policy"]
        record.setdefault("harq_disclosure", {})[asset] = disclosure
    return np.asarray([r.y_pred_log_rv for r in records], dtype=np.float64)


def _shared_adapter(context: H5Context, model: str) -> Any:
    train = _seq_batch(context, "TRAIN", 0)
    stats = {asset: canonical_c0_statistics(context.pilot_data[asset]) for asset in context.data}
    if model == "xgboost": return XGBoostAdapter(XGBoostConfig(random_state=SEED))
    if model == "lstm":
        from publication_benchmark.easy_batch import LSTMConfig
        return LSTMAdapter(LSTMConfig(seed=SEED))
    if model == "dlinear": return DLinearAdapter(DLinearConfig(seed=SEED))
    if model == "c0":
        # C0Adapter carries the H1 class default (2026); inject the tranche
        # seed exactly as the H1 stochastic continuation path does.
        adapter = C0Adapter(stats)
        adapter.seed = SEED
        return adapter
    if model == "itransformer": return ITransformerAdapter(stats, seed=SEED, device="cuda" if torch.cuda.is_available() else "cpu")
    if model == "patchtst": return PatchTSTAdapter(stats, seed=SEED, device="cuda" if torch.cuda.is_available() else "cpu")
    raise BenchmarkContractError("H5_UNKNOWN_SHARED_MODEL")


def _fit_shared(context: H5Context, model: str, checkpoint: Path) -> Any:
    train = _seq_batch(context, "TRAIN", 0) if model not in {"itransformer", "patchtst"} else _transformer_batch(context, "TRAIN", 0)
    select = _seq_batch(context, "VAL_SELECT", 1) if model not in {"itransformer", "patchtst"} else _transformer_batch(context, "VAL_SELECT", 1)
    adapter = _shared_adapter(context, model)
    if model == "xgboost":
        adapter.fit(train, select)
        if len(adapter._models) != ASSET_COUNT: raise BenchmarkContractError("H5_XGBOOST_FIT_INCOMPLETE")
        _save_pickle(checkpoint, {"model": model, "horizon": HORIZON, "support_sha": context.support_sha, "config_sha": _config_sha(model), "adapter": adapter})
    else:
        adapter.fit(train, select)
        if getattr(adapter, "model", None) is None or getattr(adapter, "selected_epoch", None) is None:
            raise BenchmarkContractError("H5_SHARED_SELECTION_BLOCKED")
        save_checkpoint(checkpoint, adapter.model, {"model": model, "horizon": HORIZON, "seed": SEED, "support_sha": context.support_sha, "config_sha": _config_sha(model), "selected_epoch": int(adapter.selected_epoch)})
    return adapter


def _restore_shared(context: H5Context, model: str, checkpoint: Path) -> Any:
    if not checkpoint.exists():
        if list(checkpoint.parent.parent.glob("prediction_cache/*.npz")):
            raise BenchmarkContractError("H5_CACHE_WITHOUT_CHECKPOINT_BLOCKED")
        _fit_shared(context, model, checkpoint)
        return _restore_shared(context, model, checkpoint)
    if model == "xgboost":
        record = pickle.loads(checkpoint.read_bytes())
        if record.get("model") != model or record.get("horizon") != HORIZON or record.get("support_sha") != context.support_sha or record.get("config_sha") != _config_sha(model):
            raise BenchmarkContractError("H5_XGBOOST_CHECKPOINT_CONFLICT")
        adapter = record.get("adapter")
        if not isinstance(adapter, XGBoostAdapter) or len(adapter._models) != ASSET_COUNT:
            raise BenchmarkContractError("H5_XGBOOST_CHECKPOINT_INVALID")
        return adapter
    train = _seq_batch(context, "TRAIN", 0) if model not in {"itransformer", "patchtst"} else _transformer_batch(context, "TRAIN", 0)
    adapter = _shared_adapter(context, model)
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=True).get("metadata", {})
    expected = {"model": model, "horizon": HORIZON, "seed": SEED, "support_sha": context.support_sha, "config_sha": _config_sha(model), "selected_epoch": metadata.get("selected_epoch")}
    if metadata != expected or not isinstance(metadata["selected_epoch"], int): raise BenchmarkContractError("H5_SHARED_CHECKPOINT_CONFLICT")
    if model == "lstm":
        from publication_benchmark.easy_batch import _LSTMHead
        adapter._fit_statistics(train); adapter.model = _LSTMHead(adapter.config)
    elif model == "dlinear":
        from publication_benchmark.easy_batch import _DLinear
        adapter._fit_statistics(train); adapter.model = _DLinear(adapter.config)
    elif model == "c0": adapter.model = adapter._model_cls()
    load_checkpoint(checkpoint, adapter.model, expected)
    adapter.selected_epoch = metadata["selected_epoch"]
    adapter.model.eval()
    return adapter


def _timebridge_checkpoint(context: H5Context, root: Path, asset: str) -> Path:
    path = _model_dir(root, "timebridge") / "checkpoint" / f"{asset}_seed{SEED}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if set(saved) != {"state_dict", "selected_epoch", "config"} or saved["config"] != TB_CONFIG:
            raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_CONFLICT")
        model = make_timebridge_model(); model.load_state_dict(saved["state_dict"], strict=True)
        return path
    train, select, evaluate = context.indices[asset]
    train = train[train >= TB_HISTORY - 1]
    select = select[select >= TB_HISTORY - 1]
    if len(evaluate) != int(context.support[asset]["origin_count"]):
        raise BenchmarkContractError("H5_TIMEBRIDGE_VAL_EVAL_FILTER_BLOCKED")
    timebridge_fit_predict(context.pilot_data[asset], train, select, evaluate, path, 0, seed=SEED, fit_only=True)
    return path


def _validate_timebridge_checkpoints(context: H5Context, root: Path) -> dict[str, str]:
    checkpoint_dir = _model_dir(root, "timebridge") / "checkpoint"
    expected = {f"{asset}_seed{SEED}.pt" for asset in context.data}
    observed = {path.name for path in checkpoint_dir.glob("*.pt")}
    if len(expected) != ASSET_COUNT or observed != expected:
        raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_INVENTORY_BLOCKED")
    hashes: dict[str, str] = {}
    for asset in sorted(context.data):
        path = checkpoint_dir / f"{asset}_seed{SEED}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if set(saved) != {"state_dict", "selected_epoch", "config"} or saved["config"] != TB_CONFIG:
            raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_CONFLICT")
        if not isinstance(saved["selected_epoch"], int) or not 1 <= saved["selected_epoch"] <= TB_CONFIG["train_epochs"]:
            raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_CONFLICT")
        state = saved["state_dict"]
        if not isinstance(state, dict) or not state or any(not torch.isfinite(value).all() for value in state.values() if isinstance(value, torch.Tensor)):
            raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_CONFLICT")
        model = make_timebridge_model()
        model.load_state_dict(state, strict=True)
        if sum(parameter.numel() for parameter in model.parameters()) != PARAMETERS["timebridge"]:
            raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_CONFLICT")
        hashes[asset] = _sha(path)
    return hashes


def _timebridge_predict(item: AssetData, evaluate: np.ndarray, checkpoint: Path) -> np.ndarray:
    """Replay the H1 checkpoint; support disposable paths as well as repo paths."""
    if checkpoint.is_relative_to(ROOT):
        return np.asarray(timebridge_checkpoint_replay(item, evaluate, checkpoint, 0)["prediction"], dtype=np.float64)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(saved) != {"state_dict", "selected_epoch", "config"} or saved["config"] != TB_CONFIG:
        raise BenchmarkContractError("H5_TIMEBRIDGE_CHECKPOINT_CONFLICT")
    model = make_timebridge_model()
    model.load_state_dict(saved["state_dict"], strict=True)
    ex, em, _, target_mean, target_std = timebridge_data(item, evaluate)
    model.eval()
    with torch.no_grad():
        raw = _tb_forward(model, torch.tensor(ex), torch.tensor(em)).reshape(-1).numpy()
    return (target_mean + target_std * raw).astype(np.float64)


def _predict_shared(context: H5Context, model: str, adapter: Any, asset: str) -> np.ndarray:
    evaluate = context.indices[asset][2]
    if model in {"itransformer", "patchtst"}:
        batch = _transformer_batch(context, "VAL_EVAL", 2)
    else:
        batch = _seq_batch(context, "VAL_EVAL", 2)
    positions = np.asarray([i for i, key in enumerate(batch.keys) if key.asset == asset], dtype=np.int64)
    if model == "c0":
        _, values = adapter.predict(SequenceBatch(tuple(batch.keys[i] for i in positions), batch.x_history[positions], batch.terminal_q0[positions], "VAL_EVAL", batch.target_log_rv[positions]))
        return np.asarray(values, dtype=np.float64)
    subset = (TransformerBatch(tuple(batch.keys[i] for i in positions), batch.x_history[positions], "VAL_EVAL", batch.target_log_rv[positions]) if model in {"itransformer", "patchtst"} else SequenceBatch(tuple(batch.keys[i] for i in positions), batch.x_history[positions], batch.terminal_q0[positions], "VAL_EVAL", batch.target_log_rv[positions]))
    if model in {"itransformer", "patchtst"}:
        return np.asarray(adapter.predict(subset), dtype=np.float64)
    records = adapter.predict(subset)
    return np.asarray([r.y_pred_log_rv for r in records], dtype=np.float64)


def _audit_metrics(context: H5Context, root: Path, model: str) -> dict[str, Any]:
    rows, cache_hashes = [], {}
    for asset in sorted(context.data):
        loaded = _load_cache(context, root, model, asset)
        if loaded is None: raise BenchmarkContractError("H5_METRICS_CACHE_INCOMPLETE")
        pred, cache_hashes[asset] = loaded
        evaluate = context.indices[asset][2]
        metric = canonical_metrics(pred, context.data[asset].target[evaluate])
        rows.append({"asset": asset, "model": model, "horizon": HORIZON, "seed": SEED, "origin_count": len(evaluate), **metric})
    if len(rows) != ASSET_COUNT or sum(r["origin_count"] for r in rows) != VAL_EVAL_COUNT:
        raise BenchmarkContractError("H5_METRICS_SUPPORT_BLOCKED")
    aggregate = {name: float(np.mean([row[name] for row in rows])) for name in ("log_mse", "qlike", "log_mae")}
    aggregate["log_rmse"] = float(np.sqrt(aggregate["log_mse"]))
    return {"model": model, "horizon": HORIZON, "seed": SEED, "support_sha": context.support_sha, "asset_rows": rows, "aggregate_metrics": aggregate, "cache_sha256": cache_hashes, "config_sha": _config_sha(model)}


def _run_model(context: H5Context, root: Path, model: str) -> dict[str, Any]:
    directory = _model_dir(root, model); directory.mkdir(parents=True, exist_ok=True)
    complete_path = directory / "complete.json"
    metrics_path = directory / "metrics.json"
    checkpoint = directory / "checkpoint" / ("fitted.pkl" if model in DETERMINISTIC or model == "xgboost" else "fitted.pt")
    if complete_path.exists() and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        complete = json.loads(complete_path.read_text())
        audit_path = directory / "model_audit.json"
        checkpoint_valid = bool(_validate_timebridge_checkpoints(context, root)) if model == "timebridge" else checkpoint.exists()
        if (metrics.get("support_sha") != context.support_sha or len(metrics.get("asset_rows", [])) != ASSET_COUNT
                or complete.get("status") != "MODEL_COMPLETE" or complete.get("metrics_sha256") != _sha(metrics_path)
                or not checkpoint_valid or not audit_path.exists() or complete.get("model_audit_sha256") != _sha(audit_path)):
            raise BenchmarkContractError("H5_COMPLETE_IDENTITY_CONFLICT")
        for asset in context.data: _load_cache(context, root, model, asset)
        return {"model": model, "status": "MODEL_REUSE_COMPLETE", "cache_count": ASSET_COUNT}
    if model in DETERMINISTIC:
        fitted = _deterministic_fit(context, model, checkpoint)
        for asset in sorted(context.data):
            if _load_cache(context, root, model, asset) is None:
                prediction = _deterministic_predict(context, model, fitted, asset)
                if model == "harq":
                    _save_pickle(checkpoint, fitted)
                _write_cache(context, root, model, asset, prediction)
        if model == "harq":
            for asset in sorted(context.data):
                if asset not in fitted.get("harq_disclosure", {}):
                    _deterministic_predict(context, model, fitted, asset)
            if len(fitted.get("harq_disclosure", {})) != ASSET_COUNT:
                raise BenchmarkContractError("H5_HARQ_DISCLOSURE_BLOCKED")
            _save_pickle(checkpoint, fitted)
            _atomic_json(directory / "harq_disclosure.json", {"model": model, "policy": HARQAdapter.specification["domain_policy"], "assets": fitted["harq_disclosure"]})
        topology = "per-asset deterministic"
    elif model == "timebridge":
        for asset in sorted(context.data):
            _timebridge_checkpoint(context, root, asset)
            if _load_cache(context, root, model, asset) is None:
                _write_cache(context, root, model, asset, _timebridge_predict(context.pilot_data[asset], context.indices[asset][2], _timebridge_checkpoint(context, root, asset)))
        _validate_timebridge_checkpoints(context, root)
        topology = "per-asset neural"
    else:
        adapter = _restore_shared(context, model, checkpoint)
        for asset in sorted(context.data):
            if _load_cache(context, root, model, asset) is None:
                _write_cache(context, root, model, asset, _predict_shared(context, model, adapter, asset))
        topology = "pooled/shared" if model in POOLED else "47 estimators in one XGBoost container"
    metrics = _audit_metrics(context, root, model)
    _atomic_json(metrics_path, metrics)
    audit = {"model": model, "horizon": HORIZON, "seed": SEED, "support_sha": context.support_sha, "config_sha": _config_sha(model), "cache_count": ASSET_COUNT, "checkpoint_sha256": {str(p.relative_to(directory)): _sha(p) for p in directory.glob("checkpoint/*")}, "metrics_sha256": _sha(metrics_path), "topology": topology, "protected_data": {"H5_test_tail_accessed": False, "H1_test_accessed": False}}
    if model == "harq":
        disclosure_path = directory / "harq_disclosure.json"
        disclosure = json.loads(disclosure_path.read_text())
        audit["harq_disclosure"] = {"path": str(disclosure_path.relative_to(directory)), "sha256": _sha(disclosure_path), "replacement_count": sum(int(item["replacement_count"]) for item in disclosure["assets"].values()), "policy": disclosure["policy"]}
    audit_path = directory / "model_audit.json"; audit["model_audit_sha256"] = _atomic_json(audit_path, audit)
    _atomic_json(complete_path, {"model": model, "horizon": HORIZON, "seed": SEED, "status": "MODEL_COMPLETE", "cache_count": ASSET_COUNT, "metrics_sha256": _sha(metrics_path), "model_audit_sha256": audit["model_audit_sha256"], "support_sha": context.support_sha})
    return {"model": model, "status": "MODEL_COMPLETE", "cache_count": ASSET_COUNT, "metrics": metrics["aggregate_metrics"]}

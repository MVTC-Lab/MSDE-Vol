"""Shared benchmark code for the MSDE-Vol baselines.

Sections cover forecast identities and metrics, TimeBridge inputs, Transformer
batches and checkpoints, and the two adapters for the official networks.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from math import isclose, sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from internal.utils.finance_metrics import finance_metric
from internal.utils.timefeatures import time_features


# Forecast identities, shared sample checks and evaluation metrics


MODEL_IDS = (
    "log_har", "harq", "qlike_har", "garch", "xgboost", "lstm",
    "harnet80", "timebridge", "itransformer", "patchtst", "c0",
)


HORIZONS = ("H1", "H5_POINT", "H22_POINT")


DEVELOPMENT_SPLITS = ("TRAIN", "VAL_SELECT", "VAL_EVAL")


_PROTECTED_TOKENS = ("test", "test-tail", "test_tail", "formal")


class BenchmarkContractError(ValueError):
    """The request violates the frozen benchmark contract."""


class BenchmarkExecutionNotAuthorized(RuntimeError):
    """This contract-only package intentionally cannot run a benchmark."""


class BenchmarkAdapter(Protocol):
    """Future adapters translate canonical data to a registered model only."""

    model_id: str

    def fit(self, train_rows: object, validation_rows: object) -> None: ...

    def predict(self, evaluation_rows: object) -> object: ...


@dataclass(frozen=True, order=True)
class PredictionKey:
    asset: str
    horizon: str
    forecast_date: str

    def __post_init__(self) -> None:
        if not self.asset or not self.forecast_date or self.horizon not in HORIZONS:
            raise BenchmarkContractError("invalid prediction identity")


@dataclass(frozen=True)
class RunRequest:
    model_id: str
    horizon: str
    seed: int | None
    manifest: Mapping[str, object]


def _contains_protected_token(value: object) -> bool:
    if isinstance(value, Mapping):
        return any(_contains_protected_token(key) or _contains_protected_token(item) for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_protected_token(item) for item in value)
    return isinstance(value, str) and any(token in value.lower() for token in _PROTECTED_TOKENS)


def validate_development_manifest(manifest: Mapping[str, object]) -> None:
    """Reject any request whose declared inputs could be protected data."""
    required = {
        "asset_universe", "horizon", "access_mode", "scoring_split",
        "source_split_columns", "formal_test_access",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise BenchmarkContractError(f"missing manifest fields: {missing}")
    if manifest["asset_universe"] != "ALL47":
        raise BenchmarkContractError("benchmark asset universe must be ALL47")
    if manifest["horizon"] not in HORIZONS:
        raise BenchmarkContractError("unsupported benchmark horizon")
    if manifest["access_mode"] != "DEVELOPMENT_ONLY":
        raise BenchmarkContractError("only DEVELOPMENT_ONLY access is permitted")
    if manifest["scoring_split"] != "VAL_EVAL":
        raise BenchmarkContractError("only VAL_EVAL may be scored in this framework")
    if tuple(manifest["source_split_columns"]) != ("use_for_train", "use_for_validation"):
        raise BenchmarkContractError("only train/validation split columns are permitted")
    if manifest["formal_test_access"] is not False:
        raise BenchmarkContractError("formal test access must be false")
    protected_declarations = {
        key: value for key, value in manifest.items() if key != "formal_test_access"
    }
    if _contains_protected_token(protected_declarations):
        raise BenchmarkContractError("protected test/formal input declared in manifest")


def prepare_run_one(model_id: str, seed: int | None, manifest: Mapping[str, object]) -> RunRequest:
    """Validate a future run request without loading data or executing a model."""
    if model_id not in MODEL_IDS:
        raise BenchmarkContractError(f"unregistered model: {model_id}")
    validate_development_manifest(manifest)
    if seed is not None and seed not in (2026, 2027, 2028):
        raise BenchmarkContractError("seed is outside the frozen benchmark policy")
    return RunRequest(model_id=model_id, horizon=str(manifest["horizon"]), seed=seed, manifest=manifest)


def prepare_run_all(model_ids: Sequence[str], seed: int | None, manifest: Mapping[str, object]) -> tuple[RunRequest, ...]:
    """Validate future requests only; execution remains deliberately unavailable."""
    return tuple(prepare_run_one(model_id, seed, manifest) for model_id in model_ids)


def execute(request: RunRequest) -> None:
    """Hard stop until a separately approved implementation/run contract exists."""
    raise BenchmarkExecutionNotAuthorized(
        "PAPER-C-PUBLICATION-BENCHMARK-CONTRACT-0 is contract-only; no execution is authorized"
    )


def validate_common_support(keys_by_model: Mapping[str, Iterable[PredictionKey]]) -> tuple[PredictionKey, ...]:
    """Require exact asset/horizon/date support equality before comparison."""
    if not keys_by_model:
        raise BenchmarkContractError("common-support comparison requires at least one model")
    normalized = {}
    for model_id, keys in keys_by_model.items():
        values = tuple(keys)
        if len(values) != len(set(values)):
            raise BenchmarkContractError(f"duplicate prediction identity for {model_id}")
        normalized[model_id] = frozenset(values)
    reference_id, reference = next(iter(normalized.items()))
    for model_id, support in normalized.items():
        if support != reference:
            raise BenchmarkContractError(
                f"common-support mismatch: {model_id} differs from {reference_id}"
            )
    return tuple(sorted(reference))


def canonical_metrics(pred_log_rv: Iterable[float], true_log_rv: Iterable[float]) -> dict[str, float]:
    """Delegate all four frozen metrics to the existing finance-metric authority."""
    prediction = np.asarray(tuple(pred_log_rv), dtype=np.float64)
    target = np.asarray(tuple(true_log_rv), dtype=np.float64)
    if prediction.ndim != 1 or target.ndim != 1 or prediction.size == 0 or prediction.shape != target.shape:
        raise BenchmarkContractError("metric inputs must be equal-length, non-empty one-dimensional arrays")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise BenchmarkContractError("metric inputs must be finite raw log-RV values")
    metrics = finance_metric(prediction, target, target_is_log=True, eps=1e-12)
    if not isclose(metrics["log_rv_rmse"], sqrt(metrics["log_rv_mse"]), rel_tol=0.0, abs_tol=1e-15):
        raise BenchmarkContractError("Log-RMSE identity failed")
    return {
        "log_mse": metrics["log_rv_mse"],
        "qlike": metrics["qlike_rv"],
        "log_mae": metrics["log_rv_mae"],
        "log_rmse": metrics["log_rv_rmse"],
    }


# TimeBridge configuration, random seed and calendar features


TB_CONFIG = {
    "revin": True, "enc_in": 15, "period": 8, "seq_len": 24,
    "pred_len": 1, "num_p": None, "d_model": 64, "dropout": 0.0,
    "attn_dropout": 0.15, "n_heads": 2, "d_ff": 128,
    "stable_len": 6, "activation": "gelu", "ia_layers": 1,
    "pd_layers": 1, "ca_layers": 1,
    "batch_size": 32, "learning_rate": 0.0001, "train_epochs": 50,
    "patience": 10, "lradj": "type3", "alpha": 0.2,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def time_marks(dates: np.ndarray) -> np.ndarray:
    return time_features(pd.DatetimeIndex(pd.to_datetime(dates)), freq="d").transpose(1, 0).astype(np.float32)


# Transformer batches, loss functions, checkpoints and configuration


BASE15 = 15


HISTORY = 96


TARGET_CHANNEL = 14


ASSET_WEIGHT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class TransformerBatch:
    keys: tuple[PredictionKey, ...]
    x_history: np.ndarray
    split: str
    target_log_rv: np.ndarray | None = None

    def __post_init__(self) -> None:
        x = np.asarray(self.x_history, dtype=np.float32)
        if self.split not in ("TRAIN", "VAL_SELECT", "VAL_EVAL"):
            raise BenchmarkContractError("invalid transformer batch split")
        if x.ndim != 3 or x.shape[1:] != (HISTORY, BASE15) or len(self.keys) != x.shape[0]:
            raise BenchmarkContractError("transformer batch must be [N,96,15]")
        if len(set(self.keys)) != len(self.keys) or not np.isfinite(x).all():
            raise BenchmarkContractError("invalid transformer batch identity/input")
        if self.target_log_rv is not None:
            y = np.asarray(self.target_log_rv, dtype=np.float32).reshape(-1)
            if y.shape != (x.shape[0],) or not np.isfinite(y).all():
                raise BenchmarkContractError("invalid transformer target")


def asset_indices(batch: TransformerBatch) -> dict[str, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, key in enumerate(batch.keys):
        groups.setdefault(key.asset, []).append(i)
    return {asset: np.asarray(ix, dtype=np.int64) for asset, ix in groups.items()}


def validate_smoke_scope(*batches: TransformerBatch) -> None:
    if any(batch.split not in ("TRAIN", "VAL_SELECT") for batch in batches):
        raise BenchmarkContractError("SMOKE_PROTOCOL_VIOLATION_BLOCKED: VAL_EVAL is not permitted in transformer smoke")


def equal_asset_weight_audit(batch: TransformerBatch, batch_size: int = 64) -> dict[str, Any]:
    groups = asset_indices(batch)
    if not groups or any(n <= 0 for n in (len(ix) for ix in groups.values())):
        raise BenchmarkContractError("equal-asset audit requires positive groups")
    weights = {
        asset: sum(min(batch_size, n - start) / (len(groups) * n) for start in range(0, n, batch_size))
        for asset, ix in groups.items() for n in [len(ix)]
    }
    target = 1.0 / len(groups)
    error = max([abs(value - target) for value in weights.values()] + [abs(sum(weights.values()) - 1.0)])
    return {"asset_count": len(groups), "batch_size": batch_size, "weights": weights,
            "target_weight": target, "total_weight": sum(weights.values()),
            "max_weight_error": error, "pass": error <= ASSET_WEIGHT_TOLERANCE}


def _stats_for_keys(keys: Sequence[PredictionKey], statistics: Mapping[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    means = np.asarray([float(statistics[k.asset].feature_mean[TARGET_CHANNEL]) for k in keys], dtype=np.float32)
    stds = np.asarray([float(statistics[k.asset].feature_std[TARGET_CHANNEL]) for k in keys], dtype=np.float32)
    return torch.as_tensor(means, device=device).reshape(-1, 1), torch.as_tensor(stds, device=device).reshape(-1, 1)


def transform_external(batch: TransformerBatch, statistics: Mapping[str, Any]) -> np.ndarray:
    """Apply the canonical per-asset TRAIN raw-origin feature scaler."""
    x = np.asarray(batch.x_history, dtype=np.float32).copy()
    for asset, ix in asset_indices(batch).items():
        state = statistics[asset]
        x[ix] = (x[ix] - np.asarray(state.feature_mean, dtype=np.float32)) / np.asarray(state.feature_std, dtype=np.float32)
    return x


def inverse_channel(prediction: torch.Tensor, keys: Sequence[PredictionKey], statistics: Mapping[str, Any]) -> torch.Tensor:
    means, stds = _stats_for_keys(keys, statistics, prediction.device)
    return prediction.reshape(-1, 1) * stds + means


def raw_target_loss(prediction: torch.Tensor, batch: TransformerBatch, statistics: Mapping[str, Any], positions: np.ndarray | None = None) -> torch.Tensor:
    if batch.target_log_rv is None:
        raise BenchmarkContractError("raw loss requires targets")
    pos = np.arange(len(batch.keys), dtype=np.int64) if positions is None else np.asarray(positions, dtype=np.int64)
    keys = tuple(batch.keys[int(i)] for i in pos)
    raw = inverse_channel(prediction, keys, statistics)
    target = torch.as_tensor(np.asarray(batch.target_log_rv, dtype=np.float32)[pos], device=prediction.device).reshape(-1, 1)
    return F.mse_loss(raw, target, reduction="mean")


def equal_asset_raw_loss(prediction: torch.Tensor, batch: TransformerBatch, statistics: Mapping[str, Any]) -> torch.Tensor:
    if batch.target_log_rv is None:
        raise BenchmarkContractError("equal-asset loss requires targets")
    values = []
    for _, positions in sorted(asset_indices(batch).items()):
        subset = TransformerBatch(tuple(batch.keys[i] for i in positions), batch.x_history[positions], batch.split,
                                  np.asarray(batch.target_log_rv)[positions])
        values.append(raw_target_loss(prediction[positions], subset, statistics))
    return torch.stack(values).mean()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
        temporary = Path(f.name)
    os.replace(temporary, path)


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Stable checkpoint identity independent of torch storage serialization."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path: Path, model: torch.nn.Module, metadata: Mapping[str, Any]) -> dict[str, Any]:
    state = model.state_dict()
    record = {"metadata": dict(metadata), "state_dict": state, "payload_sha256": state_dict_sha256(state)}
    buffer = io.BytesIO()
    torch.save(record, buffer)
    atomic_bytes(path, buffer.getvalue())
    return {"path": str(path), "payload_sha256": record["payload_sha256"], "file_sha256": sha256_path(path)}


def load_checkpoint(path: Path, model: torch.nn.Module, expected_metadata: Mapping[str, Any]) -> dict[str, Any]:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if dict(record.get("metadata", {})) != dict(expected_metadata):
        raise BenchmarkContractError("checkpoint metadata conflict")
    state = record.get("state_dict")
    if not isinstance(state, dict):
        raise BenchmarkContractError("checkpoint state_dict missing")
    if state_dict_sha256(state) != record.get("payload_sha256"):
        raise BenchmarkContractError("checkpoint payload hash mismatch")
    model.load_state_dict(state, strict=True)
    model.eval()
    return {"strict_load": True, "payload_sha256": record["payload_sha256"], "file_sha256": sha256_path(path)}


def save_cache(path: Path, metadata: Mapping[str, Any], prediction: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(prediction, dtype=np.float64)
    payload_sha = sha256_bytes(pred.tobytes())
    record = dict(metadata)
    record["prediction_sha256"] = payload_sha
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".npz", delete=False) as f:
        temporary = Path(f.name)
    np.savez_compressed(temporary, metadata=json.dumps(record, sort_keys=True), prediction=pred)
    with temporary.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(temporary, path)
    return {"path": str(path), "prediction_sha256": payload_sha, "file_sha256": sha256_path(path)}


def load_cache(path: Path, expected_metadata: Mapping[str, Any]) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        prediction = np.asarray(data["prediction"], dtype=np.float64)
    expected = dict(expected_metadata)
    if metadata.get("prediction_sha256") != sha256_bytes(prediction.tobytes()):
        raise BenchmarkContractError("cache payload hash mismatch")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise BenchmarkContractError("cache metadata conflict")
    return {"prediction": prediction, "metadata": metadata, "file_sha256": sha256_path(path)}


def _append_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]], identity_fields: Sequence[str]) -> None:
    existing: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != tuple(fields):
                raise BenchmarkContractError("synthetic ledger schema conflict")
            existing = list(reader)
    normalized = [{field: str(row.get(field, "")) for field in fields} for row in rows]
    keys = [tuple(row[field] for field in identity_fields) for row in normalized]
    if len(set(keys)) != len(keys):
        raise BenchmarkContractError("duplicate synthetic ledger rows")
    old = {tuple(row[field] for field in identity_fields): row for row in existing}
    for key, row in zip(keys, normalized):
        if key in old and any(old[key].get(field, "") != row[field] for field in fields):
            raise BenchmarkContractError("CONFLICT_BLOCKED")
    if any(key not in old for key in keys):
        with tempfile.NamedTemporaryFile("w", newline="", dir=path.parent, delete=False, encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader(); writer.writerows(existing + normalized); f.flush(); os.fsync(f.fileno()); temporary = Path(f.name)
        os.replace(temporary, path)


def recover_synthetic_commit(directory: Path, commit_id: str, summary_rows: Sequence[Mapping[str, Any]], asset_rows: Sequence[Mapping[str, Any]], simulate_crash_after: str | None = None) -> str:
    """Idempotently complete a synthetic two-ledger commit without touching formal ledgers."""
    directory.mkdir(parents=True, exist_ok=True)
    fields_summary = tuple(summary_rows[0].keys()) if summary_rows else ("commit_id",)
    fields_asset = tuple(asset_rows[0].keys()) if asset_rows else ("commit_id",)
    summary = directory / "summary.csv"; assets = directory / "assets.csv"; complete = directory / "model_complete.json"
    _append_csv(summary, fields_summary, summary_rows, ("commit_id", "model"))
    if simulate_crash_after == "summary":
        return "PARTIAL_COMMIT_RECOVERABLE"
    _append_csv(assets, fields_asset, asset_rows, ("commit_id", "asset"))
    if simulate_crash_after == "asset":
        return "PARTIAL_COMMIT_RECOVERABLE"
    payload = {"commit_id": commit_id, "summary_rows": len(summary_rows), "asset_rows": len(asset_rows)}
    atomic_bytes(complete, (json.dumps(payload, sort_keys=True) + "\n").encode())
    return "EXACT_EXISTING_COMMIT" if complete.exists() else "PARTIAL_COMMIT_RECOVERABLE"


def model_config(model: str) -> SimpleNamespace:
    if model == "itransformer":
        return SimpleNamespace(seq_len=96, pred_len=1, enc_in=15, c_out=15, d_model=512, n_heads=8, e_layers=2,
                               d_ff=2048, factor=1, dropout=0.1, activation="gelu", use_norm=True,
                               output_attention=False, embed="timeF", freq="h", class_strategy="projection")
    if model == "patchtst":
        return SimpleNamespace(seq_len=96, pred_len=1, enc_in=15, c_out=15, d_model=512, n_heads=8, e_layers=2,
                               d_ff=2048, dropout=0.05, fc_dropout=0.05, head_dropout=0.0, patch_len=16, stride=8,
                               padding_patch="end", revin=True, affine=False, subtract_last=False,
                               decomposition=False, kernel_size=25, individual=False)
    raise ValueError(model)


# Load each official network with its own layer implementations


ROOT = Path(__file__).resolve().parents[1]


IT_ROOT = ROOT / "publication_benchmark/third_party/itransformer_official"


PT_ROOT = ROOT / "publication_benchmark/third_party/patchtst_official"


def _load(root: Path, relative: str, name: str, expected_prefixes: tuple[str, ...]) -> tuple[Any, dict[str, str | None]]:
    original_path = list(sys.path)
    saved = {key: value for key, value in sys.modules.items() if key == "layers" or key.startswith("layers.") or key == "utils" or key.startswith("utils.")}
    for key in saved:
        del sys.modules[key]
    try:
        # A namespace package can otherwise combine TB-main/layers with the
        # official source's layers directory even when the latter is first.
        sys.path[:] = [entry for entry in sys.path if entry not in ("", str(ROOT))]
        sys.path.insert(0, str(root))
        spec = importlib.util.spec_from_file_location(name, root / relative)
        if spec is None or spec.loader is None:
            raise ImportError(f"unable to load {relative}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        origins = {key: getattr(value, "__file__", None) for key, value in sys.modules.items()
                   if key == "layers" or key.startswith("layers.") or key == "utils" or key.startswith("utils.")}
        for key, value in origins.items():
            # PatchTST's layers directory is an intentional namespace package
            # without __init__.py. Its concrete child modules carry the source
            # identity; the namespace container itself has no __file__.
            if key == "layers" and value is None:
                continue
            if value is None or not str(value).startswith(str(root)):
                raise ImportError(f"namespace collision for {key}: {value}")
        return module.Model, origins
    finally:
        for key in list(sys.modules):
            if key == name or key == "layers" or key.startswith("layers.") or key == "utils" or key.startswith("utils."):
                sys.modules.pop(key, None)
        sys.modules.update(saved)
        sys.path[:] = original_path


def load_itransformer() -> tuple[Any, dict[str, str | None]]:
    return _load(IT_ROOT, "model/iTransformer.py", "paper_c_official_itransformer", ("layers", "utils"))


def load_patchtst() -> tuple[Any, dict[str, str | None]]:
    return _load(PT_ROOT, "models/PatchTST.py", "paper_c_official_patchtst", ("layers",))


# Training and inference for ITransformer


class ITransformerAdapter:
    model_id = "itransformer"
    parameter_count = 6_355_969

    def __init__(self, statistics: Mapping[str, Any] | None = None, seed: int = 2026, device: str | torch.device = "cpu") -> None:
        self.statistics = dict(statistics or {})
        self.seed = seed
        self.device = torch.device(device)
        model_cls, self.loader_origins = load_itransformer()
        self.config = model_config("itransformer")
        torch.manual_seed(seed)
        self.model = model_cls(self.config).to(self.device)
        if sum(p.numel() for p in self.model.parameters()) != self.parameter_count:
            raise BenchmarkContractError("iTransformer parameter identity failed")
        self.model.eval()
        self.selected_epoch: int | None = None
        self.last_fit_audit: dict[str, object] | None = None

    def _input(self, batch: TransformerBatch) -> torch.Tensor:
        if not self.statistics:
            return torch.as_tensor(batch.x_history, dtype=torch.float32, device=self.device)
        return torch.as_tensor(transform_external(batch, self.statistics), dtype=torch.float32, device=self.device)

    def forward(self, batch: TransformerBatch) -> torch.Tensor:
        with torch.set_grad_enabled(self.model.training):
            output = self.model(self._input(batch), None, None, None)
        if isinstance(output, tuple):
            output = output[0]
        if output.shape != (len(batch.keys), 1, 15) or not torch.isfinite(output).all():
            raise BenchmarkContractError("iTransformer output identity failed")
        return output

    def fit(self, train_rows: TransformerBatch, validation_rows: TransformerBatch, max_epochs: int = 30) -> "ITransformerAdapter":
        if train_rows.split != "TRAIN" or validation_rows.split != "VAL_SELECT" or train_rows.target_log_rv is None or validation_rows.target_log_rv is None:
            raise BenchmarkContractError("transformer fit requires TRAIN and VAL_SELECT")
        if not self.statistics or set(asset_indices(train_rows)) != set(self.statistics):
            raise BenchmarkContractError("iTransformer requires canonical per-asset TRAIN statistics")
        audit = equal_asset_weight_audit(train_rows)
        if not audit["pass"]: raise BenchmarkContractError("equal-asset weight identity failed")
        torch.manual_seed(self.seed)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.0001)
        groups = asset_indices(train_rows)
        # Keep the all-asset training tensor on CPU and transfer only the
        # registered batch of 64, preserving the frozen batch contract.
        train_x = torch.as_tensor(transform_external(train_rows, self.statistics), dtype=torch.float32)
        select_x = self._input(validation_rows)
        best_state = None; best_value = float("inf")
        gradient_finite = True
        for epoch in range(max_epochs):
            self.model.train()
            for ordinal, asset in enumerate(sorted(groups)):
                order = np.random.default_rng(self.seed + epoch * 1009 + ordinal).permutation(groups[asset])
                for start in range(0, len(order), 64):
                    current = order[start:start + 64]
                    output = self.model(train_x[current].to(self.device), None, None, None)
                    if isinstance(output, tuple): output = output[0]
                    loss = raw_target_loss(output[:, 0, TARGET_CHANNEL], TransformerBatch(tuple(train_rows.keys[i] for i in current), train_rows.x_history[current], "TRAIN", train_rows.target_log_rv[current]), self.statistics)
                    loss = loss * (len(current) / (len(groups) * len(groups[asset])))
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    gradient_finite = gradient_finite and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.model.parameters())
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); optimizer.step()
            self.model.eval()
            with torch.no_grad():
                output = self.model(select_x, None, None, None)
                if isinstance(output, tuple): output = output[0]
                value = float(equal_asset_raw_loss(output[:, 0, TARGET_CHANNEL], validation_rows, self.statistics).detach().cpu())
            if value < best_value:
                best_value = value; self.selected_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is None: raise BenchmarkContractError("iTransformer smoke fit produced no state")
        self.model.load_state_dict(best_state, strict=True); self.model.to(self.device).eval()
        self.last_fit_audit = {"gradient_finite": gradient_finite, "selected_epoch": self.selected_epoch,
                               "parameter_finite": all(bool(torch.isfinite(p).all()) for p in self.model.parameters())}
        return self

    def predict(self, rows: TransformerBatch) -> np.ndarray:
        if rows.split not in ("VAL_SELECT", "VAL_EVAL"):
            raise BenchmarkContractError("prediction is restricted to development validation splits")
        output = self.forward(rows)
        return inverse_channel(output[:, 0, TARGET_CHANNEL], rows.keys, self.statistics).detach().cpu().numpy().reshape(-1)


# Training and inference for PatchTST


class PatchTSTAdapter:
    model_id = "patchtst"
    parameter_count = 6_325_763

    def __init__(self, statistics: Mapping[str, Any] | None = None, seed: int = 2026, device: str | torch.device = "cpu") -> None:
        self.statistics = dict(statistics or {})
        self.seed = seed
        self.device = torch.device(device)
        model_cls, self.loader_origins = load_patchtst()
        self.config = model_config("patchtst")
        torch.manual_seed(seed)
        self.model = model_cls(self.config).to(self.device)
        if sum(p.numel() for p in self.model.parameters()) != self.parameter_count:
            raise BenchmarkContractError("PatchTST parameter identity failed")
        self.model.eval()
        self.selected_epoch: int | None = None
        self.last_fit_audit: dict[str, object] | None = None

    def _input(self, batch: TransformerBatch) -> torch.Tensor:
        if not self.statistics:
            return torch.as_tensor(batch.x_history, dtype=torch.float32, device=self.device)
        return torch.as_tensor(transform_external(batch, self.statistics), dtype=torch.float32, device=self.device)

    def forward(self, batch: TransformerBatch) -> torch.Tensor:
        with torch.set_grad_enabled(self.model.training):
            output = self.model(self._input(batch))
        if output.shape != (len(batch.keys), 1, 15) or not torch.isfinite(output).all():
            raise BenchmarkContractError("PatchTST output identity failed")
        return output

    def fit(self, train_rows: TransformerBatch, validation_rows: TransformerBatch, max_epochs: int = 30) -> "PatchTSTAdapter":
        if train_rows.split != "TRAIN" or validation_rows.split != "VAL_SELECT" or train_rows.target_log_rv is None or validation_rows.target_log_rv is None:
            raise BenchmarkContractError("transformer fit requires TRAIN and VAL_SELECT")
        if not self.statistics or set(asset_indices(train_rows)) != set(self.statistics):
            raise BenchmarkContractError("PatchTST requires canonical per-asset TRAIN statistics")
        audit = equal_asset_weight_audit(train_rows)
        if not audit["pass"]: raise BenchmarkContractError("equal-asset weight identity failed")
        torch.manual_seed(self.seed)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.0001)
        groups = asset_indices(train_rows)
        train_x = torch.as_tensor(transform_external(train_rows, self.statistics), dtype=torch.float32)
        select_x = self._input(validation_rows)
        best_state = None; best_value = float("inf")
        gradient_finite = True
        for epoch in range(max_epochs):
            self.model.train()
            for ordinal, asset in enumerate(sorted(groups)):
                order = np.random.default_rng(self.seed + epoch * 1009 + ordinal).permutation(groups[asset])
                for start in range(0, len(order), 64):
                    current = order[start:start + 64]
                    output = self.model(train_x[current].to(self.device))
                    sub = TransformerBatch(tuple(train_rows.keys[i] for i in current), train_rows.x_history[current], "TRAIN", train_rows.target_log_rv[current])
                    loss = raw_target_loss(output[:, 0, TARGET_CHANNEL], sub, self.statistics) * (len(current) / (len(groups) * len(groups[asset])))
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    gradient_finite = gradient_finite and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.model.parameters())
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); optimizer.step()
            self.model.eval()
            with torch.no_grad():
                output = self.model(select_x)
                value = float(equal_asset_raw_loss(output[:, 0, TARGET_CHANNEL], validation_rows, self.statistics).detach().cpu())
            if value < best_value:
                best_value = value; self.selected_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is None: raise BenchmarkContractError("PatchTST smoke fit produced no state")
        self.model.load_state_dict(best_state, strict=True); self.model.to(self.device).eval()
        self.last_fit_audit = {"gradient_finite": gradient_finite, "selected_epoch": self.selected_epoch,
                               "parameter_finite": all(bool(torch.isfinite(p).all()) for p in self.model.parameters())}
        return self

    def predict(self, rows: TransformerBatch) -> np.ndarray:
        if rows.split not in ("VAL_SELECT", "VAL_EVAL"):
            raise BenchmarkContractError("prediction is restricted to development validation splits")
        output = self.forward(rows)
        return inverse_channel(output[:, 0, TARGET_CHANNEL], rows.keys, self.statistics).detach().cpu().numpy().reshape(-1)

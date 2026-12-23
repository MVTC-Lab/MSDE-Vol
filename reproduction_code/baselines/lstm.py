"""LSTM recurrent baseline."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from publication_benchmark.framework import BenchmarkContractError
from baselines._common import (
    BASE15_DIMENSION,
    HISTORY_LENGTH,
    PredictionRecord,
    SequenceBatch,
    _unique_records,
)


@dataclass(frozen=True)
class LSTMConfig:
    input_dimension: int = BASE15_DIMENSION
    history_length: int = HISTORY_LENGTH
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    q0_concat: bool = True
    head_hidden_size: int = 16
    optimizer: str = "AdamW"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 6
    gradient_clip_norm: float = 1.0
    seed: int = 2026


class _LSTMHead(nn.Module):
    def __init__(self, config: LSTMConfig) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config.input_dimension,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(config.hidden_size + 1, config.head_hidden_size),
            nn.GELU(),
            nn.Linear(config.head_hidden_size, 1),
        )

    def forward(self, x: Tensor, q0: Tensor) -> Tensor:
        hidden, _ = self.lstm(x)
        return self.head(torch.cat((hidden[:, -1], q0), dim=1))


class LSTMAdapter:
    """Fixed pooled LSTM baseline with train-only per-asset normalization."""

    model_id = "lstm"

    def __init__(self, config: LSTMConfig = LSTMConfig()) -> None:
        self.config = config
        self.model: _LSTMHead | None = None
        self._statistics: dict[str, tuple[np.ndarray, np.ndarray, float, float, float, float]] = (
            {}
        )
        self.selected_epoch: int | None = None

    @staticmethod
    def _asset_indices(batch: SequenceBatch) -> dict[str, np.ndarray]:
        groups: dict[str, list[int]] = {}
        for index, key in enumerate(batch.keys):
            groups.setdefault(key.asset, []).append(index)
        return {asset: np.asarray(indices, dtype=np.int64) for asset, indices in groups.items()}

    def _fit_statistics(self, batch: SequenceBatch) -> None:
        if batch.target_log_rv is None:
            raise BenchmarkContractError("LSTM train batch requires target_log_rv")
        values = np.asarray(batch.x_history, dtype=np.float32)
        q0 = np.asarray(batch.terminal_q0, dtype=np.float32)
        target = np.asarray(batch.target_log_rv, dtype=np.float32).reshape(-1)
        statistics = {}
        for asset, indices in self._asset_indices(batch).items():
            x_asset = values[indices]
            x_mean = x_asset.mean(axis=(0, 1), dtype=np.float64)
            x_std = x_asset.std(axis=(0, 1), dtype=np.float64)
            x_std[x_std < 1e-8] = 1.0
            q_mean = float(q0[indices].mean(dtype=np.float64))
            q_std = max(float(q0[indices].std(dtype=np.float64)), 1e-8)
            y_mean = float(target[indices].mean(dtype=np.float64))
            y_std = max(float(target[indices].std(dtype=np.float64)), 1e-8)
            statistics[asset] = (x_mean, x_std, q_mean, q_std, y_mean, y_std)
        self._statistics = statistics

    def _tensors(
        self, batch: SequenceBatch, require_target: bool
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        if require_target and batch.target_log_rv is None:
            raise BenchmarkContractError("target is required")
        x = np.asarray(batch.x_history, dtype=np.float32).copy()
        q0 = np.asarray(batch.terminal_q0, dtype=np.float32).copy()
        target = (
            None
            if batch.target_log_rv is None
            else np.asarray(batch.target_log_rv, dtype=np.float32).copy()
        )
        for asset, indices in self._asset_indices(batch).items():
            if asset not in self._statistics:
                raise BenchmarkContractError(f"LSTM has no train-only scaler for {asset}")
            x_mean, x_std, q_mean, q_std, y_mean, y_std = self._statistics[asset]
            x[indices] = (x[indices] - x_mean) / x_std
            q0[indices] = (q0[indices] - q_mean) / q_std
            if target is not None:
                target[indices] = (target[indices] - y_mean) / y_std
        return (
            torch.tensor(x),
            torch.tensor(q0),
            None if target is None else torch.tensor(target).reshape(-1, 1),
        )

    def _raw_prediction(
        self, standardized: Tensor, batch: SequenceBatch, positions: np.ndarray | None = None
    ) -> Tensor:
        output = standardized.clone()
        source_positions = (
            np.arange(len(batch.keys), dtype=np.int64)
            if positions is None
            else np.asarray(positions, dtype=np.int64)
        )
        for asset, indices in self._asset_indices(batch).items():
            local = np.flatnonzero(np.isin(source_positions, indices))
            if not local.size:
                continue
            _, _, _, _, y_mean, y_std = self._statistics[asset]
            output[torch.tensor(local)] = y_mean + y_std * output[torch.tensor(local)]
        return output

    def fit(self, train_rows: SequenceBatch, validation_rows: SequenceBatch) -> "LSTMAdapter":
        if train_rows.split != "TRAIN" or validation_rows.split != "VAL_SELECT":
            raise BenchmarkContractError("LSTM fit requires TRAIN and VAL_SELECT batches")
        if train_rows.target_log_rv is None or validation_rows.target_log_rv is None:
            raise BenchmarkContractError("LSTM fit requires train and validation targets")
        self._fit_statistics(train_rows)
        train_x, train_q0, _ = self._tensors(train_rows, require_target=True)
        validation_x, validation_q0, _ = self._tensors(validation_rows, require_target=True)
        train_target_raw = torch.tensor(
            np.asarray(train_rows.target_log_rv, dtype=np.float32)
        ).reshape(-1, 1)
        validation_target_raw = torch.tensor(
            np.asarray(validation_rows.target_log_rv, dtype=np.float32)
        ).reshape(-1, 1)
        torch.manual_seed(self.config.seed)
        self.model = _LSTMHead(self.config)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        assets = self._asset_indices(train_rows)
        best_state = None
        best_loss = float("inf")
        stale = 0
        for epoch in range(self.config.max_epochs):
            self.model.train()
            for asset_number, asset in enumerate(sorted(assets)):
                indices = assets[asset]
                order = np.random.default_rng(
                    self.config.seed + epoch * 1009 + asset_number
                ).permutation(indices)
                for start in range(0, order.size, self.config.batch_size):
                    current = order[start : start + self.config.batch_size]
                    prediction = self._raw_prediction(
                        self.model(train_x[current], train_q0[current]), train_rows, current
                    )
                    weight = current.size / (len(assets) * indices.size)
                    loss = (
                        F.mse_loss(prediction, train_target_raw[current], reduction="sum")
                        * weight
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip_norm
                    )
                    optimizer.step()
            self.model.eval()
            with torch.no_grad():
                prediction = self._raw_prediction(
                    self.model(validation_x, validation_q0), validation_rows
                )
                per_asset = []
                for asset, indices in self._asset_indices(validation_rows).items():
                    per_asset.append(
                        float(F.mse_loss(prediction[indices], validation_target_raw[indices]))
                    )
                validation_loss = float(np.mean(per_asset))
            if validation_loss < best_loss:
                best_loss = validation_loss
                self.selected_epoch = epoch + 1
                stale = 0
                best_state = {
                    key: value.detach().clone() for key, value in self.model.state_dict().items()
                }
            else:
                stale += 1
                if stale >= self.config.patience:
                    break
        if best_state is None:
            raise RuntimeError("LSTM did not produce a selected state")
        self.model.load_state_dict(best_state, strict=True)
        self.model.eval()
        return self

    def predict(self, evaluation_rows: SequenceBatch) -> tuple[PredictionRecord, ...]:
        if self.model is None:
            raise RuntimeError("LSTM adapter must be fit before prediction")
        if evaluation_rows.split != "VAL_EVAL":
            raise BenchmarkContractError("LSTM prediction is restricted to VAL_EVAL")
        x, q0, _ = self._tensors(evaluation_rows, require_target=False)
        with torch.no_grad():
            prediction = (
                self._raw_prediction(self.model(x, q0), evaluation_rows).reshape(-1).numpy()
            )
        records = tuple(
            PredictionRecord(key, self.model_id, self.config.seed, float(value))
            for key, value in zip(evaluation_rows.keys, prediction)
        )
        return _unique_records(records)

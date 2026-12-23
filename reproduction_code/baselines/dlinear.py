"""DLinear baseline with separate trend and seasonal heads."""

from __future__ import annotations

from dataclasses import dataclass
from baselines.lstm import LSTMAdapter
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
class DLinearConfig:
    """Frozen standard DLinear contract from cure-lab/LTSF-Linear."""

    sequence_length: int = HISTORY_LENGTH
    pred_length: int = 1
    channels: int = BASE15_DIMENSION
    moving_average_kernel: int = 25
    individual: bool = False
    target_channel: int = BASE15_DIMENSION - 1
    optimizer: str = "AdamW"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 6
    gradient_clip_norm: float = 1.0
    seed: int = 2026


class _DLinear(nn.Module):
    """Unaugmented DLinear: moving-average decomposition plus two Linear L->1 maps."""

    def __init__(self, config: DLinearConfig) -> None:
        super().__init__()
        if config.individual or config.pred_length != 1:
            raise BenchmarkContractError("RUN-2 registers shared DLinear with pred_len=1 only")
        self.config = config
        self.seasonal = nn.Linear(config.sequence_length, config.pred_length)
        self.trend = nn.Linear(config.sequence_length, config.pred_length)

    def forward(self, x: Tensor) -> Tensor:
        # Official DLinear uses replication padding around AvgPool1d.
        width = self.config.moving_average_kernel
        pad = (width - 1) // 2
        padded = torch.cat((x[:, :1].repeat(1, pad, 1), x, x[:, -1:].repeat(1, pad, 1)), dim=1)
        trend = F.avg_pool1d(padded.permute(0, 2, 1), kernel_size=width, stride=1).permute(
            0, 2, 1
        )
        seasonal = x - trend
        return (
            self.seasonal(seasonal.permute(0, 2, 1)) + self.trend(trend.permute(0, 2, 1))
        ).permute(0, 2, 1)


class DLinearAdapter:
    """Standard channel-independent DLinear, scored on current_log_rv only."""

    model_id = "dlinear"

    def __init__(self, config: DLinearConfig = DLinearConfig()) -> None:
        self.config = config
        self.model: _DLinear | None = None
        self._statistics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.selected_epoch: int | None = None

    @staticmethod
    def _asset_indices(batch: SequenceBatch) -> dict[str, np.ndarray]:
        return LSTMAdapter._asset_indices(batch)

    def _fit_statistics(self, batch: SequenceBatch) -> None:
        values = np.asarray(batch.x_history, dtype=np.float32)
        self._statistics = {}
        for asset, indices in self._asset_indices(batch).items():
            mean = values[indices].mean(axis=(0, 1), dtype=np.float64)
            std = values[indices].std(axis=(0, 1), dtype=np.float64)
            std[std < 1e-8] = 1.0
            self._statistics[asset] = (mean, std)

    def _x(self, batch: SequenceBatch) -> Tensor:
        values = np.asarray(batch.x_history, dtype=np.float32).copy()
        for asset, indices in self._asset_indices(batch).items():
            if asset not in self._statistics:
                raise BenchmarkContractError(f"DLinear has no TRAIN-only scaler for {asset}")
            mean, std = self._statistics[asset]
            values[indices] = (values[indices] - mean) / std
        return torch.tensor(values)

    def _prediction(self, x: Tensor) -> Tensor:
        if self.model is None:
            raise RuntimeError("DLinear adapter must be fit before prediction")
        return self.model(x)[:, 0, self.config.target_channel : self.config.target_channel + 1]

    def _raw_prediction(
        self, standardized: Tensor, batch: SequenceBatch, positions: np.ndarray | None = None
    ) -> Tensor:
        output = standardized.clone()
        source = (
            np.arange(len(batch.keys), dtype=np.int64)
            if positions is None
            else np.asarray(positions, dtype=np.int64)
        )
        for asset, indices in self._asset_indices(batch).items():
            local = np.flatnonzero(np.isin(source, indices))
            if local.size:
                mean, std = self._statistics[asset]
                output[torch.tensor(local)] = (
                    mean[self.config.target_channel]
                    + std[self.config.target_channel] * output[torch.tensor(local)]
                )
        return output

    def fit(self, train_rows: SequenceBatch, validation_rows: SequenceBatch) -> "DLinearAdapter":
        if (
            train_rows.split != "TRAIN"
            or validation_rows.split != "VAL_SELECT"
            or train_rows.target_log_rv is None
            or validation_rows.target_log_rv is None
        ):
            raise BenchmarkContractError("DLinear fit requires TRAIN and VAL_SELECT targets")
        self._fit_statistics(train_rows)
        train_x, select_x = self._x(train_rows), self._x(validation_rows)
        train_y = torch.tensor(np.asarray(train_rows.target_log_rv, dtype=np.float32)).reshape(
            -1, 1
        )
        select_y = torch.tensor(
            np.asarray(validation_rows.target_log_rv, dtype=np.float32)
        ).reshape(-1, 1)
        torch.manual_seed(self.config.seed)
        self.model = _DLinear(self.config)
        expected = 2 * (self.config.sequence_length + 1)
        if sum(parameter.numel() for parameter in self.model.parameters()) != expected:
            raise BenchmarkContractError("DLinear parameter identity failed")
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        groups, best, best_loss, stale = self._asset_indices(train_rows), None, float("inf"), 0
        for epoch in range(self.config.max_epochs):
            self.model.train()
            for ordinal, asset in enumerate(sorted(groups)):
                indices = np.random.default_rng(
                    self.config.seed + epoch * 1009 + ordinal
                ).permutation(groups[asset])
                for start in range(0, indices.size, self.config.batch_size):
                    current = indices[start : start + self.config.batch_size]
                    raw = self._raw_prediction(
                        self._prediction(train_x[current]), train_rows, current
                    )
                    loss = F.mse_loss(raw, train_y[current], reduction="mean") * (
                        current.size / (len(groups) * groups[asset].size)
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip_norm
                    )
                    optimizer.step()
            self.model.eval()
            with torch.no_grad():
                value = self._raw_prediction(self._prediction(select_x), validation_rows)
                loss = float(
                    np.mean(
                        [
                            F.mse_loss(value[ix], select_y[ix]).item()
                            for ix in self._asset_indices(validation_rows).values()
                        ]
                    )
                )
            if loss < best_loss:
                best_loss, stale, self.selected_epoch = loss, 0, epoch + 1
                best = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
            else:
                stale += 1
                if stale >= self.config.patience:
                    break
        if best is None:
            raise RuntimeError("DLinear did not produce a selected state")
        self.model.load_state_dict(best, strict=True)
        self.model.eval()
        return self

    def predict(self, evaluation_rows: SequenceBatch) -> tuple[PredictionRecord, ...]:
        if evaluation_rows.split != "VAL_EVAL":
            raise BenchmarkContractError("DLinear prediction is restricted to VAL_EVAL")
        with torch.no_grad():
            values = (
                self._raw_prediction(self._prediction(self._x(evaluation_rows)), evaluation_rows)
                .reshape(-1)
                .numpy()
            )
        return _unique_records(
            PredictionRecord(key, self.model_id, self.config.seed, float(value))
            for key, value in zip(evaluation_rows.keys, values)
        )

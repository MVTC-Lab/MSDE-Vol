"""Shared sequence shapes, prediction records and validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from publication_benchmark.framework import (
    BenchmarkContractError,
    DEVELOPMENT_SPLITS,
    PredictionKey,
)


HISTORY_LENGTH = 22
BASE15_DIMENSION = 15
HORIZON_STEPS = {"H1": 1, "H5_POINT": 5, "H22_POINT": 22}
EPSILON = 1e-12


@dataclass(frozen=True)
class PredictionRecord:
    key: PredictionKey
    model_id: str
    seed: int | None
    y_pred_log_rv: float

    def __post_init__(self) -> None:
        if self.model_id not in {
            "garch",
            "harq",
            "lstm",
            "xgboost",
            "dlinear",
        } or not np.isfinite(self.y_pred_log_rv):
            raise BenchmarkContractError("invalid benchmark prediction record")


@dataclass(frozen=True)
class SequenceBatch:
    keys: tuple[PredictionKey, ...]
    x_history: np.ndarray
    terminal_q0: np.ndarray
    split: str
    target_log_rv: np.ndarray | None = None

    def __post_init__(self) -> None:
        x = np.asarray(self.x_history, dtype=np.float32)
        q = np.asarray(self.terminal_q0, dtype=np.float32)
        if self.split not in DEVELOPMENT_SPLITS:
            raise BenchmarkContractError("sequence batch split is not development-only")
        if x.ndim != 3 or x.shape[1:] != (HISTORY_LENGTH, BASE15_DIMENSION):
            raise BenchmarkContractError("sequence history must have shape [N, 22, 15]")
        if q.shape != (x.shape[0], 1) or len(self.keys) != x.shape[0]:
            raise BenchmarkContractError("sequence batch identity/input shape mismatch")
        if (
            len(set(self.keys)) != len(self.keys)
            or not np.isfinite(x).all()
            or not np.isfinite(q).all()
        ):
            raise BenchmarkContractError("invalid sequence batch keys or inputs")
        if self.target_log_rv is not None:
            target = np.asarray(self.target_log_rv, dtype=np.float32).reshape(-1)
            if target.shape != (x.shape[0],) or not np.isfinite(target).all():
                raise BenchmarkContractError("invalid sequence batch target")


def _unique_records(records: Iterable[PredictionRecord]) -> tuple[PredictionRecord, ...]:
    values = tuple(records)
    if len({record.key for record in values}) != len(values):
        raise BenchmarkContractError("duplicate prediction keys")
    return values

"""HARQ regression and forecast requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np

from publication_benchmark.framework import BenchmarkContractError, PredictionKey
from baselines._common import HISTORY_LENGTH, HORIZON_STEPS, PredictionRecord, _unique_records


@dataclass(frozen=True)
class HARQTrainingBatch:
    """Causal direct-H HARQ regression rows, each ending at its forecast origin."""

    asset: str
    rv_history: np.ndarray
    rq_history: np.ndarray
    target_rv: np.ndarray
    split: str = "TRAIN"

    def __post_init__(self) -> None:
        rv = np.asarray(self.rv_history, dtype=np.float64)
        rq = np.asarray(self.rq_history, dtype=np.float64)
        target = np.asarray(self.target_rv, dtype=np.float64).reshape(-1)
        if (
            not self.asset
            or self.split != "TRAIN"
            or rv.ndim != 2
            or rv.shape[1] != HISTORY_LENGTH
            or rq.shape != rv.shape
            or target.shape != (rv.shape[0],)
            or rv.shape[0] == 0
            or not np.isfinite(rv).all()
            or not np.isfinite(rq).all()
            or not np.isfinite(target).all()
            or (rv <= 0).any()
            or (rq <= 0).any()
            or (target <= 0).any()
        ):
            raise BenchmarkContractError(
                "HARQ requires finite positive TRAIN-only RV/RQ histories and targets"
            )


@dataclass(frozen=True)
class HARQForecastRequest:
    key: PredictionKey
    rv_history: np.ndarray
    rq_history: np.ndarray

    def __post_init__(self) -> None:
        rv = np.asarray(self.rv_history, dtype=np.float64).reshape(-1)
        rq = np.asarray(self.rq_history, dtype=np.float64).reshape(-1)
        if (
            self.key.horizon not in HORIZON_STEPS
            or rv.shape != (HISTORY_LENGTH,)
            or rq.shape != (HISTORY_LENGTH,)
            or not np.isfinite(rv).all()
            or not np.isfinite(rq).all()
            or (rv <= 0).any()
            or (rq <= 0).any()
        ):
            raise BenchmarkContractError(
                "HARQ requires causal direct-H RV/RQ histories of length 22"
            )


class HARQAdapter:
    """Published HARQ with a frozen direct-H endpoint extension."""

    model_id = "harq"
    seed = None
    specification = {
        "source": "Bollerslev, Patton & Quaedvlieg (2016), Eq. (13)",
        "coordinate": "realized-variance level",
        "estimation": "ordinary least squares",
        "rq_term": "sqrt(RQ_t) demeaned over TRAIN regression rows, multiplied by RV_t",
        "weekly_monthly": "means of the trailing 5 and 22 causal daily RV values, inclusive of the origin",
        "horizon": "H1 plus frozen direct-H endpoint extension for H5_POINT/H22_POINT",
        "output": "level-RV forecast converted to raw log-RV after the published insanity filter",
        "domain_policy": (
            "Bollerslev, Patton & Quaedvlieg (2016), footnote 17: a forecast outside "
            "the estimation-period target range is replaced by the estimation-period "
            "unconditional target mean before evaluation."
        ),
    }

    def __init__(self) -> None:
        self._parameters: dict[str, tuple[np.ndarray, float, float, float, float]] = {}
        self.last_audit: dict[str, dict[str, int | float]] = {}

    @staticmethod
    def _design(
        rv_history: np.ndarray, rq_history: np.ndarray, rq_sqrt_mean: float
    ) -> np.ndarray:
        rv = np.asarray(rv_history, dtype=np.float64)
        rq = np.asarray(rq_history, dtype=np.float64)
        current_rv = rv[:, -1]
        sqrt_rq = np.sqrt(rq[:, -1])
        return np.column_stack(
            (
                np.ones(rv.shape[0]),
                current_rv,
                (sqrt_rq - rq_sqrt_mean) * current_rv,
                rv[:, -5:].mean(axis=1),
                rv.mean(axis=1),
            )
        )

    def fit(
        self, train_batches: Iterable[HARQTrainingBatch], validation_rows: object = None
    ) -> "HARQAdapter":
        del validation_rows
        parameters: dict[str, tuple[np.ndarray, float, float, float, float]] = {}
        for batch in train_batches:
            if batch.asset in parameters:
                raise BenchmarkContractError("HARQ received duplicate TRAIN asset batches")
            rv = np.asarray(batch.rv_history, dtype=np.float64)
            rq = np.asarray(batch.rq_history, dtype=np.float64)
            target = np.asarray(batch.target_rv, dtype=np.float64).reshape(-1)
            rq_sqrt_mean = float(np.sqrt(rq[:, -1]).mean())
            coefficients = np.linalg.lstsq(
                self._design(rv, rq, rq_sqrt_mean), target, rcond=None
            )[0]
            if not np.isfinite(coefficients).all():
                raise BenchmarkContractError("HARQ OLS produced non-finite coefficients")
            parameters[batch.asset] = (
                coefficients,
                rq_sqrt_mean,
                float(target.min()),
                float(target.max()),
                float(target.mean()),
            )
        if not parameters:
            raise BenchmarkContractError("HARQ requires at least one TRAIN batch")
        self._parameters = parameters
        return self

    def predict(self, requests: Iterable[HARQForecastRequest]) -> tuple[PredictionRecord, ...]:
        if not self._parameters:
            raise RuntimeError("HARQ adapter must be fit before prediction")
        records = []
        audit: dict[str, dict[str, int | float]] = {}
        for request in requests:
            if request.key.asset not in self._parameters:
                raise BenchmarkContractError(
                    f"HARQ has no fitted train state for {request.key.asset}"
                )
            coefficients, rq_sqrt_mean, target_min, target_max, target_mean = self._parameters[
                request.key.asset
            ]
            design = self._design(
                np.asarray(request.rv_history, dtype=np.float64)[None, :],
                np.asarray(request.rq_history, dtype=np.float64)[None, :],
                rq_sqrt_mean,
            )
            level_prediction = float(design @ coefficients)
            reason = None
            if not np.isfinite(level_prediction):
                reason = "nonfinite_raw_forecast"
            elif level_prediction < target_min:
                reason = "below_train_target_range"
            elif level_prediction > target_max:
                reason = "above_train_target_range"
            if reason is not None:
                level_prediction = target_mean
            if not np.isfinite(level_prediction) or level_prediction <= 0.0:
                raise BenchmarkContractError(
                    "HARQ published insanity filter did not yield a positive level-RV forecast"
                )
            entry = audit.setdefault(
                request.key.asset,
                {
                    "raw_forecast_count": 0,
                    "replacement_count": 0,
                    "below_train_target_range": 0,
                    "above_train_target_range": 0,
                    "nonfinite_raw_forecast": 0,
                },
            )
            entry["raw_forecast_count"] = int(entry["raw_forecast_count"]) + 1
            if reason is not None:
                entry["replacement_count"] = int(entry["replacement_count"]) + 1
                entry[reason] = int(entry[reason]) + 1
            records.append(
                PredictionRecord(
                    request.key, self.model_id, self.seed, float(np.log(level_prediction))
                )
            )
        self.last_audit = audit
        for entry in self.last_audit.values():
            count = int(entry["raw_forecast_count"])
            entry["replacement_rate"] = (
                float(entry["replacement_count"]) / count if count else 0.0
            )
        return _unique_records(records)

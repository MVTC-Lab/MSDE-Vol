"""GARCH volatility forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping
import numpy as np

from publication_benchmark.framework import BenchmarkContractError, PredictionKey
from baselines._common import EPSILON, HORIZON_STEPS, PredictionRecord, _unique_records


@dataclass(frozen=True)
class GARCHForecastRequest:
    key: PredictionKey
    observed_return_history: np.ndarray

    def __post_init__(self) -> None:
        history = np.asarray(self.observed_return_history, dtype=np.float64)
        if history.ndim != 1 or history.size < 30 or not np.isfinite(history).all():
            raise BenchmarkContractError(
                "GARCH requires finite causal return history of length >= 30"
            )


class GARCHAdapter:
    """Fixed ARCH-package zero-mean Gaussian GARCH(1,1) benchmark adapter."""

    model_id = "garch"
    seed = None
    specification = {
        "package": "arch",
        "mean": "Zero",
        "vol": "GARCH",
        "p": 1,
        "o": 0,
        "q": 1,
        "distribution": "normal",
        "return_scaling": "daily_return * 100",
        "rv_mapping": "log(the point-horizon fixed-parameter conditional variance) - log(100^2)",
    }

    def __init__(self) -> None:
        try:
            from arch import arch_model
        except (
            ImportError
        ) as error:  # pragma: no cover - package availability is audited separately.
            raise BenchmarkContractError(
                "GARCH requires the authoritative arch package"
            ) from error
        self._arch_model = arch_model
        self._parameters: dict[str, np.ndarray] = {}

    @staticmethod
    def _returns(values: np.ndarray) -> np.ndarray:
        returns = np.asarray(values, dtype=np.float64).reshape(-1)
        if returns.size < 30 or not np.isfinite(returns).all():
            raise BenchmarkContractError(
                "GARCH fitting requires finite train-only returns of length >= 30"
            )
        return returns

    def _model(self, returns: np.ndarray):
        return self._arch_model(
            returns * 100.0,
            mean="Zero",
            vol="GARCH",
            p=1,
            o=0,
            q=1,
            dist="normal",
            rescale=False,
        )

    def fit(
        self, train_returns_by_asset: Mapping[str, np.ndarray], validation_rows: object = None
    ) -> "GARCHAdapter":
        del validation_rows
        if not train_returns_by_asset:
            raise BenchmarkContractError("GARCH requires at least one asset")
        parameters = {}
        for asset, values in sorted(train_returns_by_asset.items()):
            if not asset:
                raise BenchmarkContractError("GARCH asset identity is empty")
            fitted = self._model(self._returns(values)).fit(disp="off", show_warning=False)
            parameters[asset] = fitted.params.to_numpy(dtype=np.float64)
        self._parameters = parameters
        return self

    def predict(self, requests: Iterable[GARCHForecastRequest]) -> tuple[PredictionRecord, ...]:
        if not self._parameters:
            raise RuntimeError("GARCH adapter must be fit before prediction")
        records = []
        for request in requests:
            asset = request.key.asset
            if asset not in self._parameters:
                raise BenchmarkContractError(f"GARCH has no fitted train state for {asset}")
            history = self._returns(request.observed_return_history)
            horizon = HORIZON_STEPS[request.key.horizon]
            fixed = self._model(history).fix(self._parameters[asset])
            variance_percent = fixed.forecast(horizon=horizon, reindex=False).variance.values[
                -1, horizon - 1
            ]
            variance = float(variance_percent / 10000.0)
            records.append(
                PredictionRecord(
                    request.key, self.model_id, self.seed, float(np.log(max(variance, EPSILON)))
                )
            )
        return _unique_records(records)

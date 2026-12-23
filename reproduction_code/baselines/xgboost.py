"""XGBoost regression. NativeXGBAdapter implements the manuscript feature mapping."""

from __future__ import annotations

from dataclasses import dataclass
import pickle
from baselines.lstm import LSTMAdapter
import numpy as np

from publication_benchmark.framework import BenchmarkContractError
from baselines._common import PredictionRecord, SequenceBatch, _unique_records


@dataclass(frozen=True)
class XGBoostConfig:
    objective: str = "reg:squarederror"
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.03
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 1.0
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    random_state: int = 2026
    early_stopping: str = "none"


class XGBoostAdapter:
    """Fixed per-asset XGBoost adapter over flattened canonical Base15 histories plus q0."""

    model_id = "xgboost"

    def __init__(self, config: XGBoostConfig = XGBoostConfig()) -> None:
        try:
            from xgboost import XGBRegressor
        except ImportError as error:  # pragma: no cover - dependency audit covers this branch.
            raise BenchmarkContractError(
                "XGBoost requires the official xgboost package"
            ) from error
        self.config = config
        self.seed = config.random_state
        self._regressor = XGBRegressor
        self._models: dict[str, object] = {}
        self._statistics: dict[str, tuple[np.ndarray, np.ndarray, float, float, float, float]] = (
            {}
        )

    @staticmethod
    def _asset_indices(batch: SequenceBatch) -> dict[str, np.ndarray]:
        return LSTMAdapter._asset_indices(batch)

    def _fit_statistics(self, batch: SequenceBatch) -> None:
        if batch.target_log_rv is None:
            raise BenchmarkContractError("XGBoost train batch requires target_log_rv")
        values = np.asarray(batch.x_history, dtype=np.float64)
        q0 = np.asarray(batch.terminal_q0, dtype=np.float64)
        target = np.asarray(batch.target_log_rv, dtype=np.float64).reshape(-1)
        for asset, indices in self._asset_indices(batch).items():
            x_asset = values[indices]
            x_mean = x_asset.mean(axis=(0, 1))
            x_std = x_asset.std(axis=(0, 1))
            x_std[x_std < 1e-8] = 1.0
            q_mean = float(q0[indices].mean())
            q_std = max(float(q0[indices].std()), 1e-8)
            y_mean = float(target[indices].mean())
            y_std = max(float(target[indices].std()), 1e-8)
            self._statistics[asset] = (x_mean, x_std, q_mean, q_std, y_mean, y_std)

    def _features(self, batch: SequenceBatch, asset: str, indices: np.ndarray) -> np.ndarray:
        if asset not in self._statistics:
            raise BenchmarkContractError(f"XGBoost has no train-only scaler for {asset}")
        x_mean, x_std, q_mean, q_std, _, _ = self._statistics[asset]
        x = (np.asarray(batch.x_history[indices], dtype=np.float64) - x_mean) / x_std
        q0 = (np.asarray(batch.terminal_q0[indices], dtype=np.float64) - q_mean) / q_std
        return np.concatenate((x.reshape(x.shape[0], -1), q0), axis=1)

    def fit(self, train_rows: SequenceBatch, validation_rows: SequenceBatch) -> "XGBoostAdapter":
        if train_rows.split != "TRAIN" or validation_rows.split != "VAL_SELECT":
            raise BenchmarkContractError("XGBoost fit requires TRAIN and VAL_SELECT batches")
        if train_rows.target_log_rv is None:
            raise BenchmarkContractError("XGBoost fit requires TRAIN targets")
        self._fit_statistics(train_rows)
        target = np.asarray(train_rows.target_log_rv, dtype=np.float64).reshape(-1)
        models: dict[str, object] = {}
        for asset, indices in self._asset_indices(train_rows).items():
            _, _, _, _, y_mean, y_std = self._statistics[asset]
            model = self._regressor(
                objective=self.config.objective,
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                min_child_weight=self.config.min_child_weight,
                reg_lambda=self.config.reg_lambda,
                reg_alpha=self.config.reg_alpha,
                random_state=self.config.random_state,
                n_jobs=1,
                verbosity=0,
            )
            model.fit(
                self._features(train_rows, asset, indices), (target[indices] - y_mean) / y_std
            )
            models[asset] = model
        self._models = models
        return self

    def predict(self, evaluation_rows: SequenceBatch) -> tuple[PredictionRecord, ...]:
        if not self._models:
            raise RuntimeError("XGBoost adapter must be fit before prediction")
        if evaluation_rows.split != "VAL_EVAL":
            raise BenchmarkContractError("XGBoost prediction is restricted to VAL_EVAL")
        prediction = np.empty(len(evaluation_rows.keys), dtype=np.float64)
        for asset, indices in self._asset_indices(evaluation_rows).items():
            if asset not in self._models:
                raise BenchmarkContractError(f"XGBoost has no fitted model for {asset}")
            _, _, _, _, y_mean, y_std = self._statistics[asset]
            prediction[indices] = y_mean + y_std * self._models[asset].predict(
                self._features(evaluation_rows, asset, indices)
            )
        if not np.isfinite(prediction).all():
            raise BenchmarkContractError("XGBoost produced non-finite predictions")
        return _unique_records(
            PredictionRecord(key, self.model_id, self.seed, float(value))
            for key, value in zip(evaluation_rows.keys, prediction)
        )


class NativeXGBAdapter:
    def __init__(self, bundle, seed):
        self.bundle, self.seed = bundle, seed
        self.model, self.fitted, self.stats = "xgboost", {}, {}

    def features(self, name, indices):
        st = self.stats[name]
        raw = self.bundle.batch(name, indices)
        x = (raw - np.asarray(st["feature_mean"], np.float32)) / np.asarray(
            st["feature_std"], np.float32
        )
        current = self.bundle.assets[name].dataset.data_x[np.asarray(indices)]
        q = (
            (0.5 * np.log(current[:, 13]) - current[:, 14] - st["q0_mean"]) / st["q0_std"]
        ).astype(np.float32)
        return np.concatenate((x.reshape(len(indices), -1), q[:, None]), axis=1)

    def fit(self, train):
        from dataclasses import asdict
        from internal.scripts.fixed65_models import statistics
        from xgboost import XGBRegressor

        self.stats = statistics(self.bundle, train)
        self.config = asdict(XGBoostConfig(random_state=self.seed))
        for name in sorted(self.stats):
            ix = np.array([r.key.row_index for r in train if r.key.asset == name], dtype=np.int64)
            c = self.config
            net = XGBRegressor(
                **{
                    k: c[k]
                    for k in (
                        "objective",
                        "n_estimators",
                        "max_depth",
                        "learning_rate",
                        "subsample",
                        "colsample_bytree",
                        "min_child_weight",
                        "reg_lambda",
                        "reg_alpha",
                    )
                },
                random_state=self.seed,
                n_jobs=1,
                verbosity=0,
            )
            st = self.stats[name]
            net.fit(
                self.features(name, ix),
                (self.bundle.assets[name].dataset.raw_target_values[ix] - st["target_mean"])
                / st["target_std"],
            )
            self.fitted[name] = net

    def predict(self, inputs):
        result = np.empty(len(inputs), dtype=np.float64)
        for name in sorted({r["asset"] for r in inputs}):
            loc = [i for i, r in enumerate(inputs) if r["asset"] == name]
            ix = [inputs[i]["row_index"] for i in loc]
            st = self.stats[name]
            result[loc] = st["target_mean"] + st["target_std"] * self.fitted[name].predict(
                self.features(name, ix)
            )
        if not np.isfinite(result).all():
            raise ValueError("nonfinite XGBoost predictions")
        return result.tolist()

    def export_state(self):
        return pickle.dumps(
            dict(
                model=self.model,
                seed=self.seed,
                models=self.fitted,
                stats=self.stats,
                config=self.config,
            ),
            protocol=4,
        )

    def restore_state(self, state):
        value = pickle.loads(state)
        if (value["model"], value["seed"]) != (self.model, self.seed):
            raise ValueError("XGBoost checkpoint identity")
        self.fitted, self.stats, self.config = value["models"], value["stats"], value["config"]

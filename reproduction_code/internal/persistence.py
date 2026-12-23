import numpy as np


class Persistence:
    deterministic = True
    model_name = "Persistence"
    required_columns = ("current_log_rv",)
    lookback = 1

    def fit(self, data, train_target_indices, target_column="target"):
        train_target_indices = np.asarray(train_target_indices, dtype=np.int64)
        if train_target_indices.ndim != 1:
            raise ValueError("train_target_indices must be one-dimensional")
        return self

    def predict(self, data, target_indices):
        target_indices = np.asarray(target_indices, dtype=np.int64)
        if target_indices.ndim != 1:
            raise ValueError("target_indices must be one-dimensional")

        if hasattr(data, "columns"):
            if target_indices.size and (
                target_indices.min() < 0 or target_indices.max() >= len(data)
            ):
                raise ValueError("Persistence target index is outside the available rows")
            return self.predict_current(
                data.iloc[target_indices]["current_log_rv"].to_numpy(dtype=np.float64)
            )

        log_rv = np.asarray(data, dtype=np.float64)
        if target_indices.size and (
            target_indices.min() < 1 or target_indices.max() >= log_rv.size
        ):
            raise ValueError("Persistence target index is outside the available history")
        return log_rv[target_indices - 1]

    def predict_current(self, current_log_rv):
        current_log_rv = np.asarray(current_log_rv, dtype=np.float64)
        if current_log_rv.ndim != 1:
            raise ValueError("current_log_rv must be one-dimensional")
        if not np.isfinite(current_log_rv).all():
            raise ValueError("current_log_rv contains NaN or infinity")
        return current_log_rv.copy()

    def diagnostics(self):
        return {
            "train_sample_count": 0,
            "max_train_target_index": "",
        }

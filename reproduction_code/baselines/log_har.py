import numpy as np


class LogHAR:
    deterministic = True
    model_name = "Log-HAR"
    minimum_history = 22
    lookback = 22
    frame_minimum_index = minimum_history - 1
    required_columns = ("current_log_rv",)

    def __init__(self):
        self.coefficients = None
        self.matrix_rank = None
        self.condition_number = None
        self.train_sample_count = None
        self.max_train_target_index = None
        self.train_target_indices = None

    @staticmethod
    def design_matrix(log_rv, target_indices):
        log_rv = np.asarray(log_rv, dtype=np.float64)
        target_indices = np.asarray(target_indices, dtype=np.int64)
        if target_indices.ndim != 1:
            raise ValueError("target_indices must be one-dimensional")
        if target_indices.size and (
            target_indices.min() < LogHAR.minimum_history or target_indices.max() >= log_rv.size
        ):
            raise ValueError("Log-HAR target index is outside the available lag history")

        daily = log_rv[target_indices - 1]
        weekly = np.asarray([log_rv[index - 5 : index].mean() for index in target_indices])
        monthly = np.asarray([log_rv[index - 22 : index].mean() for index in target_indices])
        return np.column_stack([np.ones(target_indices.size), daily, weekly, monthly])

    @classmethod
    def design_matrix_from_frame(cls, data, target_indices):
        target_indices = np.asarray(target_indices, dtype=np.int64)
        if target_indices.ndim != 1:
            raise ValueError("target_indices must be one-dimensional")
        if target_indices.size and (
            target_indices.min() < cls.frame_minimum_index or target_indices.max() >= len(data)
        ):
            raise ValueError("Log-HAR target index is outside the available 22-row history")

        log_rv = data["current_log_rv"].to_numpy(dtype=np.float64)
        daily = log_rv[target_indices]
        weekly = np.asarray([log_rv[index - 4 : index + 1].mean() for index in target_indices])
        monthly = np.asarray([log_rv[index - 21 : index + 1].mean() for index in target_indices])
        components = np.column_stack([daily, weekly, monthly])
        if not np.isfinite(components).all():
            raise ValueError("Log-HAR design contains NaN or infinity")
        return np.column_stack([np.ones(target_indices.size), components])

    def fit(self, data, train_target_indices, target_column="target"):
        train_target_indices = np.asarray(train_target_indices, dtype=np.int64)
        if train_target_indices.ndim != 1 or not train_target_indices.size:
            raise ValueError("Log-HAR requires non-empty one-dimensional training indices")

        if hasattr(data, "columns"):
            train_target_indices = train_target_indices[
                train_target_indices >= self.frame_minimum_index
            ]
            if not train_target_indices.size:
                raise ValueError("Log-HAR has no training targets with 22-row history")
            design = self.design_matrix_from_frame(data, train_target_indices)
            targets = data.iloc[train_target_indices][target_column].to_numpy(dtype=np.float64)
        else:
            log_rv = np.asarray(data, dtype=np.float64)
            design = self.design_matrix(log_rv, train_target_indices)
            targets = log_rv[train_target_indices]
        if not np.isfinite(targets).all():
            raise ValueError("Log-HAR training target contains NaN or infinity")

        coefficients, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
        self.coefficients = coefficients
        self.matrix_rank = int(rank)
        self.condition_number = float(np.linalg.cond(design))
        self.train_sample_count = int(train_target_indices.size)
        self.max_train_target_index = int(train_target_indices.max())
        self.train_target_indices = train_target_indices.copy()
        return self

    def predict(self, data, target_indices):
        if self.coefficients is None:
            raise RuntimeError("Log-HAR must be fit before prediction")
        if hasattr(data, "columns"):
            design = self.design_matrix_from_frame(data, target_indices)
        else:
            design = self.design_matrix(data, target_indices)
        return design @ self.coefficients

    def diagnostics(self):
        if self.coefficients is None:
            raise RuntimeError("Log-HAR must be fit before diagnostics are available")
        return {
            "beta_0": float(self.coefficients[0]),
            "beta_daily": float(self.coefficients[1]),
            "beta_weekly": float(self.coefficients[2]),
            "beta_monthly": float(self.coefficients[3]),
            "matrix_rank": self.matrix_rank,
            "condition_number": self.condition_number,
            "train_sample_count": self.train_sample_count,
            "max_train_target_index": self.max_train_target_index,
        }

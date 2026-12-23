"""QLIKE-estimated HAR, provided as an established financial baseline.

This module deliberately reuses the project's Log-HAR feature construction. It
changes only the coefficient estimation criterion from OLS on log(RV) to QLIKE
on RV; it is not a project-specific innovation model.
"""

import numpy as np

from baselines.log_har import LogHAR


class QLIKEHAR(LogHAR):
    """HAR coefficients estimated by convex QLIKE minimization."""

    model_name = "QLIKE-HAR"
    _MAX_ABS_LOG_VALUE = 50.0

    def __init__(
        self,
        max_iterations=100,
        tolerance=1e-10,
        armijo=1e-4,
        minimum_step=2.0**-30,
        ridge=1e-10,
    ):
        super().__init__()
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.armijo = float(armijo)
        self.minimum_step = float(minimum_step)
        self.ridge = float(ridge)
        self.ols_coefficients = None
        self.ols_initial_qlike = None
        self.train_qlike = None
        self.optimization_iterations = None
        self.optimization_converged = None
        self.final_gradient_norm = None

    @classmethod
    def _objective_derivatives(cls, design, true_log_rv, coefficients):
        eta = design @ coefficients
        if not np.isfinite(eta).all():
            return np.inf, None, None
        log_ratio = true_log_rv - eta
        if (
            not np.isfinite(log_ratio).all()
            or np.max(np.abs(eta), initial=0.0) > cls._MAX_ABS_LOG_VALUE
            or np.max(np.abs(log_ratio), initial=0.0) > cls._MAX_ABS_LOG_VALUE
        ):
            return np.inf, None, None

        ratio = np.exp(log_ratio)
        # expm1(z) - z is the same QLIKE expression but is more accurate near 0.
        pointwise_loss = np.expm1(log_ratio) - log_ratio
        loss = float(np.mean(pointwise_loss))
        gradient = design.T @ (1.0 - ratio) / design.shape[0]
        hessian = design.T @ (ratio[:, None] * design) / design.shape[0]
        if not (np.isfinite(loss) and np.isfinite(gradient).all() and np.isfinite(hessian).all()):
            return np.inf, None, None
        return loss, gradient, hessian

    def _backtracking_update(self, design, true_log_rv, coefficients, loss, gradient, direction):
        directional_derivative = float(gradient @ direction)
        if not np.isfinite(directional_derivative) or directional_derivative <= 0:
            return None

        step = 1.0
        while step >= self.minimum_step:
            candidate = coefficients - step * direction
            candidate_loss, _, _ = self._objective_derivatives(design, true_log_rv, candidate)
            if np.isfinite(candidate_loss) and (
                candidate_loss <= loss - self.armijo * step * directional_derivative
                or candidate_loss < loss
            ):
                return candidate, candidate_loss
            step *= 0.5
        return None

    def _newton_optimize(self, design, true_log_rv, initial_coefficients):
        coefficients = np.asarray(initial_coefficients, dtype=np.float64).copy()
        initial_loss, gradient, hessian = self._objective_derivatives(
            design, true_log_rv, coefficients
        )
        if not np.isfinite(initial_loss):
            raise ValueError("OLS initialization has non-finite QLIKE")

        loss = initial_loss
        converged = False
        accepted_iterations = 0
        for _ in range(self.max_iterations):
            gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
            if gradient_norm <= self.tolerance:
                converged = True
                break

            scale = max(float(np.trace(hessian)) / hessian.shape[0], 1.0)
            regularized = hessian + self.ridge * scale * np.eye(hessian.shape[0])
            try:
                direction = np.linalg.solve(regularized, gradient)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(regularized, gradient, rcond=None)[0]

            update = self._backtracking_update(
                design, true_log_rv, coefficients, loss, gradient, direction
            )
            if update is None:
                # Safe fallback for a singular or badly conditioned Newton system.
                update = self._backtracking_update(
                    design, true_log_rv, coefficients, loss, gradient, gradient
                )
            if update is None:
                break

            coefficients, loss = update
            accepted_iterations += 1
            loss, gradient, hessian = self._objective_derivatives(
                design, true_log_rv, coefficients
            )

        gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
        converged = converged or gradient_norm <= self.tolerance
        if not np.isfinite(coefficients).all() or not np.isfinite(loss):
            raise FloatingPointError("QLIKE-HAR optimization produced non-finite values")
        if loss > initial_loss + 1e-12:
            raise RuntimeError("QLIKE-HAR optimization increased training QLIKE")
        return (
            coefficients,
            float(initial_loss),
            float(loss),
            accepted_iterations,
            converged,
            gradient_norm,
        )

    def fit(self, data, train_target_indices, target_column="target"):
        # This supplies the exact OLS initializer and the exact same 1/5/22
        # feature/history filtering used by the existing Log-HAR baseline.
        ols_model = LogHAR().fit(data, train_target_indices, target_column)
        effective_indices = ols_model.train_target_indices.copy()
        if hasattr(data, "columns"):
            design = self.design_matrix_from_frame(data, effective_indices)
            targets = data.iloc[effective_indices][target_column].to_numpy(dtype=np.float64)
        else:
            values = np.asarray(data, dtype=np.float64)
            design = self.design_matrix(values, effective_indices)
            targets = values[effective_indices]

        if not np.isfinite(targets).all():
            raise ValueError("QLIKE-HAR training target contains NaN or infinity")
        if np.max(np.abs(targets), initial=0.0) > self._MAX_ABS_LOG_VALUE:
            raise ValueError("QLIKE-HAR training target exceeds the safe log(RV) range")

        (
            coefficients,
            initial_loss,
            final_loss,
            iterations,
            converged,
            gradient_norm,
        ) = self._newton_optimize(design, targets, ols_model.coefficients)

        self.coefficients = coefficients
        self.ols_coefficients = ols_model.coefficients.copy()
        self.matrix_rank = ols_model.matrix_rank
        self.condition_number = ols_model.condition_number
        self.train_sample_count = ols_model.train_sample_count
        self.max_train_target_index = ols_model.max_train_target_index
        self.train_target_indices = effective_indices
        self.ols_initial_qlike = initial_loss
        self.train_qlike = final_loss
        self.optimization_iterations = iterations
        self.optimization_converged = bool(converged)
        self.final_gradient_norm = gradient_norm
        return self

    def predict(self, data, target_indices):
        eta = np.asarray(super().predict(data, target_indices), dtype=np.float64)
        if not np.isfinite(eta).all():
            raise FloatingPointError("QLIKE-HAR eta contains NaN or infinity")
        if np.max(np.abs(eta), initial=0.0) > self._MAX_ABS_LOG_VALUE:
            raise FloatingPointError("QLIKE-HAR eta exceeds the safe exp range")
        return eta

    def predict_rv(self, data, target_indices):
        predicted_rv = np.exp(self.predict(data, target_indices))
        if not np.isfinite(predicted_rv).all() or (predicted_rv <= 0).any():
            raise FloatingPointError("QLIKE-HAR predicted RV must be positive and finite")
        return predicted_rv

    def diagnostics(self):
        diagnostics = super().diagnostics()
        diagnostics.update(
            {
                "estimation_objective": "QLIKE on realized variance",
                "optimizer": "NumPy Newton with Armijo backtracking",
                "ols_initial_qlike": self.ols_initial_qlike,
                "train_qlike": self.train_qlike,
                "optimization_iterations": self.optimization_iterations,
                "optimization_converged": self.optimization_converged,
                "final_gradient_norm": self.final_gradient_norm,
            }
        )
        return diagnostics

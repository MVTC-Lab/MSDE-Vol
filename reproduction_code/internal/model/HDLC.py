"""Frozen-C0 plus a minimal decomposition-linear H22 complement.

The module is deliberately limited to model math and deterministic selection
helpers. It has no reader, training loop, evaluator, checkpoint writer, or
access to protected splits.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn

from models.MSDE_Vol import C0


HDLC_HISTORY_LENGTH = 22
HDLC_FEATURE_COUNT = 15
HDLC_TARGET_CHANNEL = 14
HDLC_MOVING_AVERAGE_KERNEL = 25
HDLC_PARAMETER_COUNT = 46
HDLC_ACTIVE_HORIZON = 22
HDLC_INACTIVE_HORIZONS = (1, 5)
HDLC_ALPHA_QLIKE_TOLERANCE = 1.005
HDLC_ALPHA_BISECTION_ITERATIONS = 80


def _state_digest(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _horizon_number(horizon: int | str) -> int:
    if isinstance(horizon, int):
        value = horizon
    elif isinstance(horizon, str):
        labels = {"H1": 1, "H5": 5, "H5_POINT": 5, "H22": 22, "H22_POINT": 22}
        if horizon not in labels:
            raise ValueError("HDLC horizon must be H1, H5, or H22")
        value = labels[horizon]
    else:
        raise TypeError("HDLC horizon must be an integer or registered label")
    if value not in (*HDLC_INACTIVE_HORIZONS, HDLC_ACTIVE_HORIZON):
        raise ValueError("HDLC horizon must be H1, H5, or H22")
    return value


def reconstruct_raw_target(standardized_prediction: Tensor, target_mean: float, target_std: float) -> Tensor:
    """Invert the existing asset-local TRAIN-only target standardization."""
    if standardized_prediction.ndim not in (1, 2):
        raise ValueError("HDLC prediction must be one- or two-dimensional")
    if not np.isfinite(target_mean) or not np.isfinite(target_std) or target_std <= 0:
        raise ValueError("HDLC target scaler must be finite with positive scale")
    return float(target_mean) + float(target_std) * standardized_prediction


class DecompositionLinearBranch(nn.Module):
    """Exact 46-parameter, channel-shared DLinear-style direct branch."""

    def __init__(self) -> None:
        super().__init__()
        self.seasonal = nn.Linear(HDLC_HISTORY_LENGTH, 1)
        self.trend = nn.Linear(HDLC_HISTORY_LENGTH, 1)
        if self.parameter_count() != HDLC_PARAMETER_COUNT:
            raise RuntimeError("HDLC branch parameter identity failed")

    @staticmethod
    def _validate(history: Tensor) -> None:
        if history.ndim != 3 or tuple(history.shape[1:]) != (HDLC_HISTORY_LENGTH, HDLC_FEATURE_COUNT):
            raise ValueError("HDLC history must have shape [batch, 22, 15]")
        if not history.is_floating_point():
            raise TypeError("HDLC history must be floating point")

    @staticmethod
    def decompose(history: Tensor) -> tuple[Tensor, Tensor]:
        DecompositionLinearBranch._validate(history)
        width = HDLC_MOVING_AVERAGE_KERNEL
        pad = (width - 1) // 2
        padded = torch.cat(
            (history[:, :1].repeat(1, pad, 1), history, history[:, -1:].repeat(1, pad, 1)),
            dim=1,
        )
        trend = torch.nn.functional.avg_pool1d(
            padded.permute(0, 2, 1), kernel_size=width, stride=1
        ).permute(0, 2, 1)
        return trend, history - trend

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, history: Tensor) -> Tensor:
        trend, seasonal = self.decompose(history)
        seasonal_forecast = self.seasonal(seasonal.permute(0, 2, 1))
        trend_forecast = self.trend(trend.permute(0, 2, 1))
        combined = (seasonal_forecast + trend_forecast).permute(0, 2, 1)
        return combined[:, :, HDLC_TARGET_CHANNEL]


def _equal_asset_values(values_by_asset: Mapping[str, np.ndarray], asset: str) -> np.ndarray:
    values = np.asarray(values_by_asset[asset], dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{asset}: alpha-selection values must be finite and non-empty")
    return values


def select_alpha_equal_asset_constrained(
    target_by_asset: Mapping[str, np.ndarray],
    c0_prediction_by_asset: Mapping[str, np.ndarray],
    branch_prediction_by_asset: Mapping[str, np.ndarray],
    *,
    qlike_tolerance: float = HDLC_ALPHA_QLIKE_TOLERANCE,
    bisection_iterations: int = HDLC_ALPHA_BISECTION_ITERATIONS,
) -> tuple[float, dict[str, float | int | bool]]:
    """Select the registered scalar alpha using VAL_SELECT only.

    Arrays are raw log-RV values. Equal-asset means are accumulated before
    solving the bounded MSE objective and QLIKE feasibility boundary.
    """
    assets = sorted(target_by_asset)
    if len(assets) != 47 or set(assets) != set(c0_prediction_by_asset) or set(assets) != set(branch_prediction_by_asset):
        raise ValueError("HDLC alpha selection requires the same 47 assets")
    if not np.isfinite(qlike_tolerance) or qlike_tolerance < 1.0:
        raise ValueError("HDLC QLIKE tolerance must be finite and >= 1")
    if bisection_iterations != HDLC_ALPHA_BISECTION_ITERATIONS:
        raise ValueError("HDLC alpha bisection iteration count is fixed at 80")

    # Keep per-asset means explicit so unequal origin counts cannot change the
    # benchmark's equal-asset aggregation semantics.
    e0_parts: list[np.ndarray] = []
    delta_parts: list[np.ndarray] = []
    for asset in assets:
        target = _equal_asset_values(target_by_asset, asset)
        c0 = _equal_asset_values(c0_prediction_by_asset, asset)
        branch = _equal_asset_values(branch_prediction_by_asset, asset)
        if target.shape != c0.shape or target.shape != branch.shape:
            raise ValueError(f"{asset}: alpha-selection arrays must have identical shapes")
        e0_parts.append(target - c0)
        delta_parts.append(branch - c0)

    def mean_equal_asset(sample_fn) -> float:
        return float(np.mean([float(np.mean(sample_fn(e0, delta))) for e0, delta in zip(e0_parts, delta_parts)]))

    def mse(alpha: float) -> float:
        return mean_equal_asset(lambda e0, delta: (e0 - alpha * delta) ** 2)

    def qlike(alpha: float) -> float:
        error = lambda e0, delta: np.exp(e0 - alpha * delta) - (e0 - alpha * delta) - 1.0
        return mean_equal_asset(error)

    A = float(np.mean([float(np.mean(delta * delta)) for delta in delta_parts]))
    B = float(np.mean([float(np.mean(delta * e0)) for delta, e0 in zip(delta_parts, e0_parts)]))
    alpha_mse = float(np.clip(B / A, 0.0, 1.0)) if A > 0.0 else 0.0
    qlike_c0 = qlike(0.0)
    threshold = float(qlike_tolerance * qlike_c0)
    if qlike(1.0) <= threshold:
        alpha_max = 1.0
    else:
        low, high = 0.0, 1.0
        for _ in range(HDLC_ALPHA_BISECTION_ITERATIONS):
            middle = (low + high) / 2.0
            if qlike(middle) <= threshold:
                low = middle
            else:
                high = middle
        alpha_max = low
    alpha = float(min(alpha_mse, alpha_max))
    return alpha, {
        "A": A,
        "B": B,
        "alpha_mse": alpha_mse,
        "qlike_c0": qlike_c0,
        "qlike_threshold": threshold,
        "alpha_max": alpha_max,
        "alpha_final": alpha,
        "asset_count": 47,
        "qlike_tolerance": float(qlike_tolerance),
        "bisection_iterations": bisection_iterations,
        "validation_used": True,
        "val_eval_used": False,
        "search_performed": False,
    }


class FrozenC0HDLC(nn.Module):
    """Frozen C0 with explicit H1/H5 short-circuit and H22 fusion."""

    def __init__(self, c0: C0, horizon: int | str, alpha: float | None = None) -> None:
        super().__init__()
        self.horizon = _horizon_number(horizon)
        self.c0 = c0
        self.c0.eval()
        for parameter in self.c0.parameters():
            parameter.requires_grad_(False)
        if self.horizon == HDLC_ACTIVE_HORIZON:
            if alpha is None or not np.isfinite(alpha) or not 0.0 <= float(alpha) <= 1.0:
                raise ValueError("H22 HDLC requires fixed alpha in [0, 1]")
            self.branch = DecompositionLinearBranch()
            self.register_buffer("alpha", torch.tensor(float(alpha), dtype=torch.float64))
        elif alpha is not None:
            raise ValueError("H1/H5 HDLC must not contain a fitted alpha")
        self._frozen_c0_digest = _state_digest(self.c0)

    @classmethod
    def from_frozen_checkpoint(
        cls,
        checkpoint_path: str | Path,
        expected_sha256: str,
        horizon: int | str,
        alpha: float | None = None,
        *,
        map_location: str | torch.device = "cpu",
    ) -> "FrozenC0HDLC":
        path = Path(checkpoint_path)
        if _file_digest(path) != expected_sha256:
            raise ValueError("frozen C0 checkpoint SHA256 mismatch")
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, Mapping):
            raise TypeError("frozen C0 checkpoint must contain a state mapping")
        state = payload.get("state_dict", payload)
        if not isinstance(state, Mapping):
            raise TypeError("frozen C0 state_dict is missing")
        c0 = C0()
        incompatible = c0.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError("frozen C0 checkpoint is not an exact C0 state")
        return cls(c0, horizon, alpha)

    def train(self, mode: bool = True) -> "FrozenC0HDLC":
        super().train(mode)
        self.c0.eval()
        return self

    def assert_frozen_c0_identity(self) -> None:
        if _state_digest(self.c0) != self._frozen_c0_digest:
            raise RuntimeError("frozen C0 state changed")
        if any(parameter.requires_grad for parameter in self.c0.parameters()):
            raise RuntimeError("frozen C0 contains trainable parameters")

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def forward(self, history: Tensor, q: Tensor) -> Tensor:
        self.assert_frozen_c0_identity()
        with torch.no_grad():
            c0_prediction = self.c0(history, q)
        if self.horizon in HDLC_INACTIVE_HORIZONS:
            return c0_prediction
        branch_prediction = self.branch(history)
        alpha = self.alpha.to(dtype=branch_prediction.dtype, device=branch_prediction.device)
        return (1.0 - alpha) * c0_prediction + alpha * branch_prediction

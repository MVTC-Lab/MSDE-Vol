"""Isolated crypto DLinear+direction candidate; no data access or fitting on import.

Risk features are derived from observed raw Base15 windows. This module does not
dispatch financial jobs or alter the existing 65-asset models or registry.
"""
from __future__ import annotations

import io
import json
import math

import numpy as np
import torch
from torch import nn

ARMS = ('TIME_ONLY', 'SIGNED', 'MAGNITUDE', 'POS_NEG')
ASSETS = ('BNBUSDT', 'BTCUSDT', 'ETCUSDT', 'SOLUSDT', 'XRPUSDT')
INPUT_LENGTH = 96
CONTEXT_LENGTH = 22
LOG_EPS = math.log(1e-12)


def direction_features(raw: torch.Tensor, arm: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw input coordinates only; invalid 22-day windows produce zero features.

    The score/forecast sample is retained, and the raw-RV time core still runs.
    Invalidity only reads the historical 22 observations, never the target.
    """
    if arm not in ARMS or raw.ndim != 3 or raw.shape[1:] != (96, 15):
        raise ValueError('arm or input shape')
    w = raw[:, -CONTEXT_LENGTH:, :]
    up, down, logrv = w[..., 9], w[..., 10], w[..., 14]
    valid_day = torch.isfinite(up) & torch.isfinite(down) & torch.isfinite(logrv) & (up >= 0) & (down >= 0)
    valid = valid_day.all(dim=1)
    clean_up = torch.where(valid_day, up, torch.zeros_like(up))
    clean_down = torch.where(valid_day, down, torch.zeros_like(down))
    clean_logrv = torch.where(valid_day, logrv, torch.zeros_like(logrv))
    # Double precision avoids a float32 denominator underflow; the epsilon is
    # the official RV floor. Features are converted back for the neural core.
    rv = torch.exp(torch.clamp(clean_logrv.double(), min=LOG_EPS, max=50.0))
    a = (clean_up.double() - clean_down.double()) / rv
    if not torch.isfinite(a).all():
        raise ValueError('nonfinite direction')
    signed = a.mean(dim=1)
    magnitude = a.abs().mean(dim=1)
    if arm == 'TIME_ONLY':
        features = a.new_zeros((len(a), 0))
    elif arm == 'SIGNED':
        features = signed[:, None]
    elif arm == 'MAGNITUDE':
        # Two sign-invariant functions provide the same coefficient count as
        # POS_NEG, but do not claim to have identical statistical complexity.
        features = torch.stack((magnitude, (a*a).mean(dim=1)), dim=1)
    else:
        features = torch.stack((a.clamp(min=0).mean(dim=1), (-a).clamp(min=0).mean(dim=1)), dim=1)
    features = torch.where(valid[:, None], features, torch.zeros_like(features))
    return features.to(raw.dtype), valid


class SignedDLinear(nn.Module):
    def __init__(self, arm: str, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        from publication_benchmark.easy_batch import _DLinear, DLinearConfig
        if arm not in ARMS:
            raise ValueError('invalid arm')
        mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        if mean.shape != (5, 15) or std.shape != (5, 15) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError('invalid checkpoint input statistics')
        self.arm = arm
        self.net = _DLinear(DLinearConfig(sequence_length=96))
        self.register_buffer('feature_mean', torch.tensor(mean))
        self.register_buffer('feature_std', torch.tensor(std))
        self.asset_bias = nn.Parameter(torch.zeros(5))
        self.direction = nn.Parameter(torch.zeros({'TIME_ONLY': 0, 'SIGNED': 1, 'MAGNITUDE': 2, 'POS_NEG': 2}[arm]))

    def forward(self, raw: torch.Tensor, asset_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if raw.ndim != 3 or raw.shape[1:] != (96, 15) or asset_id.shape != (len(raw),):
            raise ValueError('input shapes')
        if asset_id.dtype != torch.long or (asset_id < 0).any() or (asset_id >= len(ASSETS)).any():
            raise ValueError('asset IDs')
        if not torch.isfinite(raw[..., 14]).all():
            raise ValueError('RV history must be finite')
        mean, std = self.feature_mean[asset_id, 14], self.feature_std[asset_id, 14]
        # Channel-independent DLinear: only target channel 14 has influence.
        x = ((raw[..., 14] - mean[:, None]) / std[:, None]).unsqueeze(-1)
        base = mean + std * self.net(x)[:, 0, 0]
        features, valid = direction_features(raw, self.arm)
        prediction = base + self.asset_bias[asset_id] + features @ self.direction
        if not torch.isfinite(prediction).all():
            raise ValueError('nonfinite prediction')
        return prediction, valid


def from_checkpoint(payload: bytes, arm: str, seed: int) -> SignedDLinear:
    obj = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
    meta = json.loads(obj['metadata_json'])
    config = meta['config']
    if meta['model'] != 'dlinear' or int(meta['seed']) != seed or config['sequence_length'] != 96 or config['moving_average_kernel'] != 25 or config['target_channel'] != 14 or config['individual'] or config['pred_length'] != 1:
        raise ValueError('DLinear checkpoint contract')
    stats = meta['statistics']
    mean = np.asarray([stats[name]['feature_mean'] for name in ASSETS], dtype=np.float32)
    std = np.asarray([stats[name]['feature_std'] for name in ASSETS], dtype=np.float32)
    model = SignedDLinear(arm, mean, std)
    model.net.load_state_dict({k: torch.from_numpy(np.array(v, copy=True)) for k, v in obj['state']}, strict=True)
    return model


def per_row_losses(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match finance_metrics.log_rv_to_rv and its 1e-12 QLIKE floor."""
    pred, true = prediction.double(), target.double()
    if pred.shape != true.shape or not torch.isfinite(pred).all() or not torch.isfinite(true).all():
        raise ValueError('nonfinite or misaligned loss inputs')
    d = torch.clamp(true, min=LOG_EPS, max=50.0) - torch.clamp(pred, min=LOG_EPS, max=50.0)
    mse = (pred - true).square()
    qlike = torch.expm1(d) - d
    if not torch.isfinite(mse).all() or not torch.isfinite(qlike).all():
        raise ValueError('nonfinite loss')
    return mse, qlike


def balanced_loss(prediction, target, weights, mse_scale: float, qlike_scale: float):
    if not (math.isfinite(mse_scale) and math.isfinite(qlike_scale) and mse_scale > 0 and qlike_scale > 0):
        raise ValueError('positive TRAIN-only scales required')
    if weights.shape != prediction.shape or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('invalid asset weights')
    mse, qlike = per_row_losses(prediction, target)
    return (weights.double() * (.5 * mse / mse_scale + .5 * qlike / qlike_scale)).mean()


def asset_balanced_weights(asset_ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(asset_ids, dtype=np.int64)
    if ids.ndim != 1 or set(ids.tolist()) != set(range(5)):
        raise ValueError('all five assets required')
    n = len(ids)
    return np.asarray([n / (5 * np.count_nonzero(ids == i)) for i in ids], dtype=np.float64)

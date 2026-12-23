import os
from dataclasses import dataclass, fields
import hashlib
import math
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from internal.data_provider.data_loader import (
    FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS,
    FINANCE_HORIZON_FEATURE_COLUMNS,
)
from internal.utils.timefeatures import time_features


LEGACY4 = 'legacy4'
I1_6 = 'i1_6'
RAPT_8 = 'rapt_8'
FEO_7 = 'feo_7'
CBT_7 = 'cbt_7'
FINANCE_SIDE_INPUT_CONTRACTS = frozenset(
    {LEGACY4, I1_6, RAPT_8, FEO_7, CBT_7}
)

RAPT_SIDE_INPUT_SCHEMA_VERSION = 'rapt_side_input_statistics_v1'
RAPT_QUANTILE_METHOD = 'linear'
RAPT_EPSILON_N = 1e-12
RAPT_EPSILON_J = 1e-12
FEO_STATE_STATISTICS_SCHEMA_VERSION = 'feo_state_statistics_v1'
CBT_STATE_STATISTICS_SCHEMA_VERSION = 'cbt_state_statistics_v1'


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) \
        and not isinstance(value, (bool, np.bool_))


def _validate_sha256(name, value):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f'{name} must be a 64-character lowercase SHA256')
    if value != value.lower() or any(char not in '0123456789abcdef' for char in value):
        raise ValueError(f'{name} must be a 64-character lowercase SHA256')


@dataclass(frozen=True)
class SideInputStatistics:
    schema_version: str
    asset: str
    market: str
    horizon: int
    data_version: str
    csv_sha256: str
    train_mask_sha256: str
    train_row_count: int
    negative_return_count: int
    negative_return_q95: float
    u_bar: float
    J_bar: float
    n_bar: float
    quantile_method: str
    epsilon_n: float
    epsilon_J: float

    def __post_init__(self):
        if self.schema_version != RAPT_SIDE_INPUT_SCHEMA_VERSION:
            raise ValueError(
                f'unsupported side-input schema_version: {self.schema_version!r}'
            )
        for name in ('asset', 'market', 'data_version'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f'{name} must be a non-empty string')
        if not _is_int(self.horizon) or self.horizon < 1:
            raise TypeError('horizon must be a positive integer')
        _validate_sha256('csv_sha256', self.csv_sha256)
        _validate_sha256('train_mask_sha256', self.train_mask_sha256)
        if not _is_int(self.train_row_count) or self.train_row_count < 1:
            raise TypeError('train_row_count must be a positive integer')
        if (not _is_int(self.negative_return_count)
                or self.negative_return_count < 20
                or self.negative_return_count > self.train_row_count):
            raise ValueError(
                'negative_return_count must be an integer in '
                '[20, train_row_count]'
            )
        if self.quantile_method != RAPT_QUANTILE_METHOD:
            raise ValueError('quantile_method must be "linear"')
        if not _is_real_number(self.epsilon_n) or self.epsilon_n != RAPT_EPSILON_N:
            raise ValueError('epsilon_n must equal 1e-12')
        if not _is_real_number(self.epsilon_J) or self.epsilon_J != RAPT_EPSILON_J:
            raise ValueError('epsilon_J must equal 1e-12')

        for name in ('negative_return_q95', 'u_bar', 'J_bar', 'n_bar'):
            value = getattr(self, name)
            if not _is_real_number(value) or not math.isfinite(float(value)):
                raise TypeError(f'{name} must be a finite real number')
        if self.negative_return_q95 <= self.epsilon_n:
            raise ValueError('negative_return_q95 must be greater than epsilon_n')
        if not 0.0 <= self.J_bar <= 1.0:
            raise ValueError('J_bar must lie within [0, 1]')
        if not 0.0 < self.n_bar <= 1.0:
            raise ValueError('n_bar must lie within (0, 1]')

    def to_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise TypeError('SideInputStatistics.from_dict requires a mapping')
        expected = tuple(field.name for field in fields(cls))
        actual = set(values)
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        if missing or extra:
            raise ValueError(
                f'invalid SideInputStatistics fields: missing={missing}, extra={extra}'
            )
        return cls(**{name: values[name] for name in expected})


@dataclass(frozen=True)
class FEOStateStatistics:
    """Identity-bound train-only normalization for the FEO loss states."""

    schema_version: str
    asset: str
    market: str
    horizon: int
    data_version: str
    csv_sha256: str
    train_mask_sha256: str
    train_row_count: int
    n_mean: float
    n_std: float
    s_mean: float
    s_std: float
    u_mean: float
    u_std: float

    def __post_init__(self):
        if self.schema_version != FEO_STATE_STATISTICS_SCHEMA_VERSION:
            raise ValueError(
                f'unsupported FEO state schema_version: {self.schema_version!r}'
            )
        for name in ('asset', 'market', 'data_version'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f'{name} must be a non-empty string')
        if not _is_int(self.horizon) or self.horizon < 1:
            raise TypeError('horizon must be a positive integer')
        _validate_sha256('csv_sha256', self.csv_sha256)
        _validate_sha256('train_mask_sha256', self.train_mask_sha256)
        if not _is_int(self.train_row_count) or self.train_row_count < 1:
            raise TypeError('train_row_count must be a positive integer')
        for name in ('n_mean', 's_mean', 'u_mean', 'n_std', 's_std', 'u_std'):
            value = getattr(self, name)
            if not _is_real_number(value) or not math.isfinite(float(value)):
                raise TypeError(f'{name} must be a finite real number')
        for name in ('n_std', 's_std', 'u_std'):
            if getattr(self, name) <= 0.0:
                raise ValueError(f'{name} must be strictly positive')

    def to_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise TypeError('FEOStateStatistics.from_dict requires a mapping')
        expected = tuple(field.name for field in fields(cls))
        actual = set(values)
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        if missing or extra:
            raise ValueError(
                'invalid FEOStateStatistics fields: '
                f'missing={missing}, extra={extra}'
            )
        return cls(**{name: values[name] for name in expected})


@dataclass(frozen=True)
class CBTStateStatistics:
    """Identity-bound train-origin normalization for fixed CBT transport."""

    schema_version: str
    asset: str
    market: str
    horizon: int
    data_version: str
    csv_sha256: str
    train_mask_sha256: str
    train_origin_indices_sha256: str
    train_origin_count: int
    n_mean: float
    n_std: float
    u_mean: float
    u_std: float

    def __post_init__(self):
        if self.schema_version != CBT_STATE_STATISTICS_SCHEMA_VERSION:
            raise ValueError(
                f'unsupported CBT state schema_version: {self.schema_version!r}'
            )
        for name in ('asset', 'market', 'data_version'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f'{name} must be a non-empty string')
        if not _is_int(self.horizon) or self.horizon < 1:
            raise TypeError('horizon must be a positive integer')
        for name in (
            'csv_sha256', 'train_mask_sha256', 'train_origin_indices_sha256',
        ):
            _validate_sha256(name, getattr(self, name))
        if not _is_int(self.train_origin_count) or self.train_origin_count < 1:
            raise TypeError('train_origin_count must be a positive integer')
        for name in ('n_mean', 'n_std', 'u_mean', 'u_std'):
            value = getattr(self, name)
            if not _is_real_number(value) or not math.isfinite(float(value)):
                raise TypeError(f'{name} must be a finite real number')
        for name in ('n_std', 'u_std'):
            if getattr(self, name) <= 0.0:
                raise ValueError(f'{name} must be strictly positive')

    def to_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise TypeError('CBTStateStatistics.from_dict requires a mapping')
        expected = tuple(field.name for field in fields(cls))
        actual = set(values)
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        if missing or extra:
            raise ValueError(
                'invalid CBTStateStatistics fields: '
                f'missing={missing}, extra={extra}'
            )
        return cls(**{name: values[name] for name in expected})


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _train_mask_sha256(train_mask):
    mask_bytes = np.asarray(train_mask, dtype=np.uint8).tobytes(order='C')
    return hashlib.sha256(mask_bytes).hexdigest()


def _single_identity_value(df_raw, column, value_type=str):
    values = df_raw[column].drop_duplicates().tolist()
    if len(values) != 1:
        raise ValueError(f'finance_horizon requires exactly one {column} value')
    value = values[0]
    if pd.isna(value):
        raise ValueError(f'finance_horizon {column} must not be missing')
    if value_type is str:
        value = str(value)
        if not value.strip():
            raise ValueError(f'finance_horizon {column} must be non-empty')
        return value
    if value_type is int:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f'finance_horizon {column} has invalid value {value!r}'
            ) from exc
        if not math.isfinite(numeric_value) or not numeric_value.is_integer():
            raise ValueError(
                f'finance_horizon {column} must be an integer, got {value!r}'
            )
        return int(numeric_value)
    try:
        converted = value_type(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'finance_horizon {column} has invalid value {value!r}') from exc
    return converted


def _validate_unit_interval(name, values):
    if not np.isfinite(values).all():
        raise ValueError(f'finance_horizon {name} contains NaN or infinity')
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError(f'finance_horizon {name} must lie within [0, 1]')


def _read_raw_side_columns(df_raw):
    daily_return = df_raw['daily_return'].to_numpy(dtype=np.float64)
    jump_variation = df_raw['jump_variation'].to_numpy(dtype=np.float64)
    rv_current = df_raw['rv_current'].to_numpy(dtype=np.float64)
    uncertainty = df_raw['log_relative_rq_robust_z'].to_numpy(dtype=np.float64)

    if not np.isfinite(daily_return).all():
        raise ValueError('finance_horizon daily_return contains NaN or infinity')
    if not np.isfinite(jump_variation).all():
        raise ValueError('finance_horizon jump_variation contains NaN or infinity')
    if (jump_variation < 0.0).any():
        raise ValueError('finance_horizon jump_variation must be non-negative')
    if not np.isfinite(rv_current).all():
        raise ValueError('finance_horizon rv_current contains NaN or infinity')
    if (rv_current <= 0.0).any():
        raise ValueError('finance_horizon rv_current must be strictly positive')
    if not np.isfinite(uncertainty).all():
        raise ValueError(
            'finance_horizon reliability side input contains NaN or infinity'
        )
    return daily_return, jump_variation, rv_current, uncertainty


def _compute_raw_side_inputs(df_raw, negative_return_q95):
    daily_return, jump_variation, rv_current, uncertainty = (
        _read_raw_side_columns(df_raw)
    )
    if (not _is_real_number(negative_return_q95)
            or not math.isfinite(float(negative_return_q95))
            or float(negative_return_q95) <= RAPT_EPSILON_N):
        raise ValueError('negative_return_q95 must be finite and greater than 1e-12')

    jump_share = np.clip(
        jump_variation / (rv_current + RAPT_EPSILON_J), 0.0, 1.0
    )
    negative_return_shock = np.clip(
        np.maximum(-daily_return, 0.0)
        / (float(negative_return_q95) + RAPT_EPSILON_N),
        0.0,
        1.0,
    )
    _validate_unit_interval('jump_share', jump_share)
    _validate_unit_interval('negative_return_shock', negative_return_shock)
    return uncertainty, jump_share, negative_return_shock


def _estimate_side_input_statistics(
    df_raw, *, asset, market, horizon, data_version, csv_sha256,
    train_mask, train_mask_sha256,
):
    daily_return, _, _, _ = _read_raw_side_columns(df_raw)
    negative_train = -daily_return[train_mask & (daily_return < 0.0)]
    negative_return_count = int(negative_train.size)
    if negative_return_count < 20:
        raise ValueError(
            'finance_horizon requires at least 20 finite negative train returns'
        )
    negative_return_q95 = float(np.quantile(
        negative_train, 0.95, method=RAPT_QUANTILE_METHOD
    ))
    if (not math.isfinite(negative_return_q95)
            or negative_return_q95 <= RAPT_EPSILON_N):
        raise ValueError('finance_horizon negative-return Q95 must exceed 1e-12')

    uncertainty, jump_share, negative_return_shock = _compute_raw_side_inputs(
        df_raw, negative_return_q95
    )
    u_bar = float(np.mean(uncertainty[train_mask], dtype=np.float64))
    J_bar = float(np.mean(jump_share[train_mask], dtype=np.float64))
    n_bar = float(np.mean(negative_return_shock[train_mask], dtype=np.float64))

    statistics = SideInputStatistics(
        schema_version=RAPT_SIDE_INPUT_SCHEMA_VERSION,
        asset=asset,
        market=market,
        horizon=horizon,
        data_version=data_version,
        csv_sha256=csv_sha256,
        train_mask_sha256=train_mask_sha256,
        train_row_count=int(train_mask.sum()),
        negative_return_count=negative_return_count,
        negative_return_q95=negative_return_q95,
        u_bar=u_bar,
        J_bar=J_bar,
        n_bar=n_bar,
        quantile_method=RAPT_QUANTILE_METHOD,
        epsilon_n=RAPT_EPSILON_N,
        epsilon_J=RAPT_EPSILON_J,
    )
    return statistics, uncertainty, jump_share, negative_return_shock


def _compute_feo_raw_states(df_raw):
    """Return N, S, U using only each row and its prior observed row."""
    daily_return = df_raw['daily_return'].to_numpy(dtype=np.float64)
    current_log_rv = df_raw['current_log_rv'].to_numpy(dtype=np.float64)
    uncertainty = df_raw['log_relative_rq_robust_z'].to_numpy(dtype=np.float64)
    for name, values in (
        ('daily_return', daily_return),
        ('current_log_rv', current_log_rv),
        ('log_relative_rq_robust_z', uncertainty),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f'finance_horizon {name} contains NaN or infinity')
    negative_return = np.maximum(-daily_return, 0.0)
    slope = np.empty_like(current_log_rv)
    slope[0] = 0.0
    slope[1:] = current_log_rv[1:] - current_log_rv[:-1]
    return np.column_stack((negative_return, slope, uncertainty))


def _estimate_feo_state_statistics(
    raw_states, *, asset, market, horizon, data_version, csv_sha256,
    train_mask, train_mask_sha256,
):
    train_states = raw_states[train_mask]
    means = np.mean(train_states, axis=0, dtype=np.float64)
    stds = np.std(train_states, axis=0, dtype=np.float64)
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError('FEO train-only state statistics contain NaN or infinity')
    if (stds <= 0.0).any():
        raise ValueError('FEO train-only state standard deviations must be positive')
    return FEOStateStatistics(
        schema_version=FEO_STATE_STATISTICS_SCHEMA_VERSION,
        asset=asset,
        market=market,
        horizon=horizon,
        data_version=data_version,
        csv_sha256=csv_sha256,
        train_mask_sha256=train_mask_sha256,
        train_row_count=int(train_mask.sum()),
        n_mean=float(means[0]),
        n_std=float(stds[0]),
        s_mean=float(means[1]),
        s_std=float(stds[1]),
        u_mean=float(means[2]),
        u_std=float(stds[2]),
    )


def _normalize_feo_states(raw_states, statistics):
    means = np.asarray(
        (statistics.n_mean, statistics.s_mean, statistics.u_mean),
        dtype=np.float64,
    )
    stds = np.asarray(
        (statistics.n_std, statistics.s_std, statistics.u_std),
        dtype=np.float64,
    )
    normalized = (raw_states - means) / stds
    if not np.isfinite(normalized).all():
        raise ValueError('normalized FEO states contain NaN or infinity')
    return normalized


def _compute_cbt_raw_states(df_raw):
    """Return the fixed CBT N/U states in their raw forecast-origin scale."""
    daily_return = df_raw['daily_return'].to_numpy(dtype=np.float64)
    uncertainty = df_raw['log_relative_rq_robust_z'].to_numpy(dtype=np.float64)
    for name, values in (
        ('daily_return', daily_return),
        ('log_relative_rq_robust_z', uncertainty),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f'finance_horizon {name} contains NaN or infinity')
    return np.column_stack((np.maximum(-daily_return, 0.0), uncertainty))


def _origin_indices_sha256(indices):
    values = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(values.tobytes(order='C')).hexdigest()


def _estimate_cbt_state_statistics(
    raw_states, *, asset, market, horizon, data_version, csv_sha256,
    train_mask_sha256, train_origin_indices,
):
    """Fit N/U only on eligible training forecast origins, never rows in val/test."""
    train_origin_indices = np.asarray(train_origin_indices, dtype=np.int64)
    if train_origin_indices.ndim != 1 or train_origin_indices.size < 1:
        raise ValueError('CBT requires at least one eligible training forecast origin')
    origin_states = raw_states[train_origin_indices]
    means = np.mean(origin_states, axis=0, dtype=np.float64)
    stds = np.std(origin_states, axis=0, dtype=np.float64)
    if not np.isfinite(means).all() or not np.isfinite(stds).all():
        raise ValueError('CBT train-origin state statistics contain NaN or infinity')
    if (stds <= 0.0).any():
        raise ValueError('CBT train-origin state standard deviations must be positive')
    return CBTStateStatistics(
        schema_version=CBT_STATE_STATISTICS_SCHEMA_VERSION,
        asset=asset,
        market=market,
        horizon=horizon,
        data_version=data_version,
        csv_sha256=csv_sha256,
        train_mask_sha256=train_mask_sha256,
        train_origin_indices_sha256=_origin_indices_sha256(train_origin_indices),
        train_origin_count=int(train_origin_indices.size),
        n_mean=float(means[0]),
        n_std=float(stds[0]),
        u_mean=float(means[1]),
        u_std=float(stds[1]),
    )


def _normalize_cbt_states(raw_states, statistics):
    means = np.asarray((statistics.n_mean, statistics.u_mean), dtype=np.float64)
    stds = np.asarray((statistics.n_std, statistics.u_std), dtype=np.float64)
    normalized = (raw_states - means) / stds
    if not np.isfinite(normalized).all():
        raise ValueError('normalized CBT states contain NaN or infinity')
    return normalized


class Dataset_FinanceHorizon(Dataset):
    """Direct-horizon finance dataset with explicit target-row eligibility."""

    split_column = {
        'train': 'use_for_train',
        'val': 'use_for_validation',
        'test': 'use_for_test',
    }

    def __init__(self, root_path, flag='train', size=None,
                 features='MS', data_path=None, target='target', scale=True,
                 timeenc=0, freq='d', seasonal_patterns=None,
                 return_endogenous_side_inputs=None,
                 side_input_contract=None,
                 frozen_side_input_statistics=None,
                 frozen_feo_state_statistics=None,
                 frozen_cbt_state_statistics=None,
                 data_version='09'):
        if side_input_contract is None:
            side_input_contract = (
                I1_6 if return_endogenous_side_inputs is True else LEGACY4
            )
        if side_input_contract not in FINANCE_SIDE_INPUT_CONTRACTS:
            raise ValueError(
                f'unsupported finance side-input contract: {side_input_contract!r}'
            )
        if return_endogenous_side_inputs is not None:
            legacy_contract = I1_6 if return_endogenous_side_inputs else LEGACY4
            if side_input_contract != legacy_contract:
                raise ValueError(
                    'side_input_contract conflicts with '
                    'return_endogenous_side_inputs compatibility alias'
                )
        if not isinstance(data_version, str) or not data_version.strip():
            raise TypeError('data_version must be a non-empty string')

        self.side_input_contract = side_input_contract
        self.return_endogenous_side_inputs = side_input_contract == I1_6
        self.frozen_side_input_statistics = frozen_side_input_statistics
        self.frozen_feo_state_statistics = frozen_feo_state_statistics
        self.frozen_cbt_state_statistics = frozen_cbt_state_statistics
        self.data_version = data_version
        if size is None:
            self.seq_len = 24
            self.label_len = 12
            self.pred_len = 1
        else:
            self.seq_len, self.label_len, self.pred_len = size

        if flag not in self.split_column:
            raise ValueError(f'unsupported finance_horizon split: {flag}')
        if features != 'MS':
            raise ValueError('finance_horizon currently requires features=MS')
        if self.pred_len != 1:
            raise ValueError('finance_horizon direct targets currently require pred_len=1')
        if self.side_input_contract == RAPT_8:
            if (
                frozen_feo_state_statistics is not None
                or frozen_cbt_state_statistics is not None
            ):
                raise ValueError(
                    'non-RAPT frozen state statistics are invalid for contract rapt_8'
                )
            if flag == 'train' and frozen_side_input_statistics is not None:
                raise ValueError(
                    'train split must compute SideInputStatistics and rejects '
                    'frozen_side_input_statistics'
                )
            if flag in ('val', 'test') and frozen_side_input_statistics is None:
                raise ValueError(
                    f'{flag} split requires frozen_side_input_statistics'
                )
            if (frozen_side_input_statistics is not None
                    and not isinstance(
                        frozen_side_input_statistics, SideInputStatistics
                    )):
                raise TypeError(
                    'frozen_side_input_statistics must be SideInputStatistics'
                )
        elif self.side_input_contract == FEO_7:
            if (
                frozen_side_input_statistics is not None
                or frozen_cbt_state_statistics is not None
            ):
                raise ValueError(
                    'non-FEO frozen state statistics are invalid for contract feo_7'
                )
            if flag == 'train' and frozen_feo_state_statistics is not None:
                raise ValueError(
                    'train split must compute FEOStateStatistics and rejects '
                    'frozen_feo_state_statistics'
                )
            if flag in ('val', 'test') and frozen_feo_state_statistics is None:
                raise ValueError(
                    f'{flag} split requires frozen_feo_state_statistics'
                )
            if (
                frozen_feo_state_statistics is not None
                and not isinstance(frozen_feo_state_statistics, FEOStateStatistics)
            ):
                raise TypeError(
                    'frozen_feo_state_statistics must be FEOStateStatistics'
                )
        elif self.side_input_contract == CBT_7:
            if (
                frozen_side_input_statistics is not None
                or frozen_feo_state_statistics is not None
            ):
                raise ValueError(
                    'non-CBT frozen state statistics are invalid for contract cbt_7'
                )
            if flag == 'train' and frozen_cbt_state_statistics is not None:
                raise ValueError(
                    'train split must compute CBTStateStatistics and rejects '
                    'frozen_cbt_state_statistics'
                )
            if flag in ('val', 'test') and frozen_cbt_state_statistics is None:
                raise ValueError(
                    f'{flag} split requires frozen_cbt_state_statistics'
                )
            if (
                frozen_cbt_state_statistics is not None
                and not isinstance(frozen_cbt_state_statistics, CBTStateStatistics)
            ):
                raise TypeError(
                    'frozen_cbt_state_statistics must be CBTStateStatistics'
                )
        elif frozen_side_input_statistics is not None:
            raise ValueError(
                'frozen_side_input_statistics is only valid for contract rapt_8'
            )
        elif frozen_feo_state_statistics is not None:
            raise ValueError(
                'frozen_feo_state_statistics is only valid for contract feo_7'
            )
        elif frozen_cbt_state_statistics is not None:
            raise ValueError(
                'frozen_cbt_state_statistics is only valid for contract cbt_7'
            )

        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.feature_columns = list(FINANCE_HORIZON_FEATURE_COLUMNS)
        self.data_cols = list(self.feature_columns)
        self.target_col_idx = self.feature_columns.index('current_log_rv')
        self.scaler = StandardScaler()
        self._side_input_statistics = None
        self._feo_state_statistics = None
        self._cbt_state_statistics = None
        self.__read_data__()

    @property
    def side_input_statistics(self):
        return self._side_input_statistics

    @property
    def feo_state_statistics(self):
        return self._feo_state_statistics

    @property
    def cbt_state_statistics(self):
        return self._cbt_state_statistics

    def _time_marks(self, dates):
        dates = pd.to_datetime(pd.Series(dates), errors='raise')
        if self.timeenc == 0:
            return np.column_stack([
                dates.dt.month.to_numpy(),
                dates.dt.day.to_numpy(),
                dates.dt.weekday.to_numpy(),
                np.zeros(len(dates), dtype=np.int64),
            ])
        return time_features(pd.DatetimeIndex(dates), freq=self.freq).transpose(1, 0)

    def __read_data__(self):
        data_file = os.path.join(self.root_path, self.data_path)
        csv_sha256 = _file_sha256(data_file)
        df_raw = pd.read_csv(data_file)
        required_columns = {
            'date', 'target_start_date', 'split', 'context_only', self.target,
            *self.split_column.values(), *self.feature_columns,
            *FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS,
        }
        if self.side_input_contract in (I1_6, RAPT_8, CBT_7):
            required_columns.add('log_relative_rq_robust_z')
        if self.side_input_contract == RAPT_8:
            required_columns.update({
                'symbol', 'market', 'horizon', 'rv_current',
                'daily_return', 'jump_variation', 'use_for_train', 'date',
            })
        if self.side_input_contract == FEO_7:
            required_columns.update({
                'symbol', 'market', 'horizon', 'daily_return',
                'use_for_train', 'date',
            })
        if self.side_input_contract == CBT_7:
            required_columns.update({
                'symbol', 'market', 'horizon', 'daily_return',
                'use_for_train', 'date',
            })
        missing = sorted(required_columns - set(df_raw.columns))
        if missing:
            raise ValueError(f'finance_horizon missing required columns: {missing}')

        # Feature order is checked by the registered input contract.
        assert len(self.feature_columns) == 15
        assert self.feature_columns[-1] == 'current_log_rv'
        assert 'target' not in self.feature_columns
        assert 'target_rv' not in self.feature_columns

        observed_dates = pd.to_datetime(df_raw['date'], errors='raise')
        target_dates = pd.to_datetime(df_raw['target_start_date'], errors='raise')
        if not observed_dates.is_monotonic_increasing or observed_dates.duplicated().any():
            raise ValueError('finance_horizon observation dates must be strictly increasing')
        if not (target_dates > observed_dates).all():
            raise ValueError('finance_horizon target_start_date must follow date')

        train_mask = df_raw['use_for_train'].to_numpy(dtype=np.int64) == 1
        if not train_mask.any():
            raise ValueError('finance_horizon has no eligible training rows for scaler fitting')
        train_mask_sha256 = _train_mask_sha256(train_mask)

        reliability_values = None
        jump_share_values = None
        negative_return_shock_values = None
        feo_state_values = None
        cbt_raw_states = None
        cbt_state_values = None
        if self.side_input_contract == RAPT_8:
            asset = _single_identity_value(df_raw, 'symbol')
            market = _single_identity_value(df_raw, 'market')
            horizon = _single_identity_value(df_raw, 'horizon', int)
            if horizon < 1:
                raise ValueError('finance_horizon horizon must be positive')

            if self.flag == 'train':
                (
                    self._side_input_statistics,
                    reliability_values,
                    jump_share_values,
                    negative_return_shock_values,
                ) = _estimate_side_input_statistics(
                    df_raw,
                    asset=asset,
                    market=market,
                    horizon=horizon,
                    data_version=self.data_version,
                    csv_sha256=csv_sha256,
                    train_mask=train_mask,
                    train_mask_sha256=train_mask_sha256,
                )
            else:
                frozen = self.frozen_side_input_statistics
                identity = {
                    'asset': asset,
                    'market': market,
                    'horizon': horizon,
                    'data_version': self.data_version,
                    'csv_sha256': csv_sha256,
                    'train_mask_sha256': train_mask_sha256,
                    'train_row_count': int(train_mask.sum()),
                }
                mismatches = [
                    name for name, actual in identity.items()
                    if getattr(frozen, name) != actual
                ]
                if mismatches:
                    raise ValueError(
                        'frozen SideInputStatistics identity mismatch: '
                        + ', '.join(mismatches)
                    )
                (
                    reliability_values,
                    jump_share_values,
                    negative_return_shock_values,
                ) = _compute_raw_side_inputs(
                    df_raw, frozen.negative_return_q95
                )
                self._side_input_statistics = frozen

        if self.side_input_contract == FEO_7:
            asset = _single_identity_value(df_raw, 'symbol')
            market = _single_identity_value(df_raw, 'market')
            horizon = _single_identity_value(df_raw, 'horizon', int)
            if horizon < 1:
                raise ValueError('finance_horizon horizon must be positive')
            raw_feo_states = _compute_feo_raw_states(df_raw)
            if self.flag == 'train':
                statistics = _estimate_feo_state_statistics(
                    raw_feo_states,
                    asset=asset,
                    market=market,
                    horizon=horizon,
                    data_version=self.data_version,
                    csv_sha256=csv_sha256,
                    train_mask=train_mask,
                    train_mask_sha256=train_mask_sha256,
                )
            else:
                statistics = self.frozen_feo_state_statistics
                identity = {
                    'asset': asset,
                    'market': market,
                    'horizon': horizon,
                    'data_version': self.data_version,
                    'csv_sha256': csv_sha256,
                    'train_mask_sha256': train_mask_sha256,
                    'train_row_count': int(train_mask.sum()),
                }
                mismatches = [
                    name for name, actual in identity.items()
                    if getattr(statistics, name) != actual
                ]
                if mismatches:
                    raise ValueError(
                        'frozen FEOStateStatistics identity mismatch: '
                        + ', '.join(mismatches)
                    )
            self._feo_state_statistics = statistics
            feo_state_values = _normalize_feo_states(raw_feo_states, statistics)

        if self.side_input_contract == CBT_7:
            cbt_raw_states = _compute_cbt_raw_states(df_raw)

        feature_values = df_raw[self.feature_columns].to_numpy(dtype=np.float64)
        target_values = df_raw[self.target].to_numpy(dtype=np.float64)
        if self.side_input_contract in (I1_6, FEO_7, CBT_7):
            reliability_values = df_raw[
                'log_relative_rq_robust_z'
            ].to_numpy(dtype=np.float64)
        if not np.isfinite(feature_values).all():
            raise ValueError('finance_horizon base inputs contain NaN or infinity')
        if not np.isfinite(target_values).all():
            raise ValueError('finance_horizon target contains NaN or infinity')
        if (reliability_values is not None
                and not np.isfinite(reliability_values).all()):
            raise ValueError('finance_horizon reliability side input contains NaN or infinity')

        self.scaler_fit_row_indices = np.flatnonzero(train_mask)
        self.scaler.fit(feature_values[train_mask])

        if self.scale:
            self.data_x = self.scaler.transform(feature_values)
            target_mean = self.scaler.mean_[self.target_col_idx]
            target_scale = self.scaler.scale_[self.target_col_idx]
            self.data_target = (target_values - target_mean) / target_scale
        else:
            self.data_x = feature_values
            self.data_target = target_values

        eligibility = df_raw[self.split_column[self.flag]].to_numpy(dtype=np.int64) == 1
        context_only = df_raw['context_only'].to_numpy(dtype=np.int64) == 1
        embargo = df_raw['split'].astype(str).str.lower().eq('embargo').to_numpy()
        candidate_indices = np.flatnonzero(eligibility & ~context_only & ~embargo)
        self.target_candidate_count = int(candidate_indices.size)
        self.sample_indices = candidate_indices[candidate_indices >= self.seq_len - 1]

        if self.side_input_contract == CBT_7:
            asset = _single_identity_value(df_raw, 'symbol')
            market = _single_identity_value(df_raw, 'market')
            horizon = _single_identity_value(df_raw, 'horizon', int)
            if horizon < 1:
                raise ValueError('finance_horizon horizon must be positive')
            train_eligibility = (
                train_mask & ~context_only & ~embargo
            )
            train_candidates = np.flatnonzero(train_eligibility)
            train_origin_indices = train_candidates[
                train_candidates >= self.seq_len - 1
            ]
            if self.flag == 'train':
                statistics = _estimate_cbt_state_statistics(
                    cbt_raw_states,
                    asset=asset,
                    market=market,
                    horizon=horizon,
                    data_version=self.data_version,
                    csv_sha256=csv_sha256,
                    train_mask_sha256=train_mask_sha256,
                    train_origin_indices=train_origin_indices,
                )
            else:
                statistics = self.frozen_cbt_state_statistics
                identity = {
                    'asset': asset,
                    'market': market,
                    'horizon': horizon,
                    'data_version': self.data_version,
                    'csv_sha256': csv_sha256,
                    'train_mask_sha256': train_mask_sha256,
                    'train_origin_indices_sha256': _origin_indices_sha256(
                        train_origin_indices
                    ),
                    'train_origin_count': int(train_origin_indices.size),
                }
                mismatches = [
                    name for name, actual in identity.items()
                    if getattr(statistics, name) != actual
                ]
                if mismatches:
                    raise ValueError(
                        'frozen CBTStateStatistics identity mismatch: '
                        + ', '.join(mismatches)
                    )
            self._cbt_state_statistics = statistics
            cbt_state_values = _normalize_cbt_states(cbt_raw_states, statistics)

        self.observed_date_values = observed_dates.dt.strftime('%Y-%m-%d %H:%M:%S').to_numpy()
        self.target_date_values = target_dates.dt.strftime('%Y-%m-%d %H:%M:%S').to_numpy()
        observed_days = observed_dates.to_numpy(dtype='datetime64[D]')
        unix_epoch = np.datetime64('1970-01-01', 'D')
        self.observed_day_ordinal_values = (observed_days - unix_epoch).astype(np.int64)
        self.reliability_side_values = reliability_values
        self.jump_share_values = jump_share_values
        self.negative_return_shock_values = negative_return_shock_values
        self.feo_state_values = feo_state_values
        self.cbt_state_values = cbt_state_values
        self.observed_marks = self._time_marks(observed_dates)
        self.target_marks = self._time_marks(target_dates)
        self.evaluation_metadata = df_raw[
            FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS
        ].reset_index(drop=True)
        self.raw_target_values = target_values

    def __getitem__(self, index):
        target_index = int(self.sample_indices[index])
        x_begin = target_index - self.seq_len + 1
        x_end = target_index + 1
        history_begin = target_index - self.label_len + 1

        seq_x = self.data_x[x_begin:x_end]
        seq_x_mark = self.observed_marks[x_begin:x_end]

        history_y = self.data_x[
            history_begin:x_end,
            self.target_col_idx:self.target_col_idx + 1,
        ]
        target_y = np.asarray([[self.data_target[target_index]]], dtype=np.float64)
        seq_y = np.concatenate([history_y, target_y], axis=0)
        seq_y_mark = np.concatenate([
            self.observed_marks[history_begin:x_end],
            self.target_marks[target_index:target_index + 1],
        ], axis=0)
        if self.side_input_contract in (I1_6, RAPT_8, FEO_7, CBT_7):
            reliability_side = self.reliability_side_values[x_begin:x_end, None]
            observed_day_ordinal = self.observed_day_ordinal_values[x_begin:x_end, None]
            if self.side_input_contract == RAPT_8:
                jump_share = self.jump_share_values[x_begin:x_end, None]
                negative_return_shock = self.negative_return_shock_values[
                    x_begin:x_end, None
                ]
                return (
                    seq_x, seq_y, seq_x_mark, seq_y_mark,
                    reliability_side, observed_day_ordinal,
                    jump_share, negative_return_shock,
                )
            if self.side_input_contract == FEO_7:
                feo_states = self.feo_state_values[x_begin:x_end]
                return (
                    seq_x, seq_y, seq_x_mark, seq_y_mark,
                    reliability_side, observed_day_ordinal, feo_states,
                )
            if self.side_input_contract == CBT_7:
                cbt_states = self.cbt_state_values[x_begin:x_end]
                return (
                    seq_x, seq_y, seq_x_mark, seq_y_mark,
                    reliability_side, observed_day_ordinal, cbt_states,
                )
            return (
                seq_x, seq_y, seq_x_mark, seq_y_mark,
                reliability_side, observed_day_ordinal,
            )
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return int(self.sample_indices.size)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def inverse_transform_target(self, data):
        if not self.scale:
            return data
        return (
            data * self.scaler.scale_[self.target_col_idx]
            + self.scaler.mean_[self.target_col_idx]
        )

    def get_prediction_dates(self):
        return self.target_date_values[self.sample_indices].reshape(-1, 1)

    def get_prediction_metadata(self):
        return self.evaluation_metadata.iloc[
            self.sample_indices
        ].reset_index(drop=True).copy()

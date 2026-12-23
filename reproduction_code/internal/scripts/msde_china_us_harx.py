"""Isolated China HAR-X candidate; fixed SOURCE_SPEC_V1, no current-model routing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ARMS = ('LOCAL_JOINT', 'US_ADD', 'US_INTERACT', 'CHINA_INTERACT', 'US_OLD5_INTERACT')
EXTRA = {'LOCAL_JOINT': (None, 0), 'US_ADD': ('us', 2), 'US_INTERACT': ('us', 3),
         'CHINA_INTERACT': ('china', 3), 'US_OLD5_INTERACT': ('old5', 3)}
LOG_EPS = float(np.log(1e-12))
RIDGE, GAP_TOL, MAX_NEWTON, MAX_EVALUATIONS = 1e-5, 1e-7, 300, 12605
SCHEMA = 'msde_china_us_harx_source_spec_v1'


def _finite(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite numeric input')
    return a


@dataclass(frozen=True)
class Observations:
    dates: np.ndarray
    log_rv: np.ndarray
    returns: np.ndarray

    def __post_init__(self):
        if not (self.dates.ndim == self.log_rv.ndim == self.returns.ndim == 1
                and len(self.dates) == len(self.log_rv) == len(self.returns)):
            raise ValueError('observable shapes')
        if len(self.dates) and not np.all(self.dates[1:] > self.dates[:-1]):
            raise ValueError('strict observation dates required')


def local_har(values, indices):
    x, ix = np.asarray(values, dtype=np.float64), np.asarray(indices, dtype=np.int64)
    if ix.ndim != 1 or (len(ix) and (ix.min() < 95 or ix.max() >= len(x))):
        raise ValueError('original96 interface and row indices required')
    b = np.column_stack((np.ones(len(ix)), x[ix],
                         [x[j-4:j+1].mean() for j in ix],
                         [x[j-21:j+1].mean() for j in ix]))
    return _finite(b)


def pool_summary(sources: dict[str, Observations], origin: str, *, china=False, lag=0):
    """Only observations are accepted; source targets/split-fitted scalers cannot enter."""
    if lag not in (0, 5) or (china and lag):
        raise ValueError('fixed source control only')
    end = datetime.combine(date.fromisoformat(origin), time(15, 30), ZoneInfo('Asia/Shanghai'))
    vals = []
    for _, source in sorted(sources.items()):
        anchor = int(np.searchsorted(source.dates, origin, side='right' if china else 'left')) - 1
        j = anchor - lag
        if j < 21:
            continue
        day = date.fromisoformat(str(source.dates[anchor]))
        age = (date.fromisoformat(origin) - day).days
        ready = datetime.combine(day, time(15) if china else time(17, 5),
                                 ZoneInfo('Asia/Shanghai' if china else 'America/New_York'))
        if age > 7 or ready.astimezone(timezone.utc) >= end.astimezone(timezone.utc):
            continue
        x, ret = source.log_rv[j-21:j+1], source.returns[j]
        if (len(x) != 22 or not np.isfinite(x).all() or not np.isfinite(ret)
                or np.any((x < LOG_EPS) | (x > 50.))):
            continue
        vals.append((float(x[-1] - x.mean()), float(min(ret, 0.))))
    valid = len(vals) >= int(np.ceil(.8 * len(sources))) and bool(sources)
    return (np.mean(vals, axis=0) if valid else np.zeros(2)), valid, len(vals)


@dataclass(frozen=True)
class FeatureBatch:
    asset: np.ndarray
    local: np.ndarray
    extras: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]

    def __post_init__(self):
        n = len(self.asset)
        if self.asset.ndim != 1 or self.local.shape != (n, 4) or not np.all(self.local[:, 0] == 1.):
            raise ValueError('local feature shape/intercept')
        _finite(self.local)
        if set(self.extras) != {'us', 'china', 'old5'} or set(self.masks) != set(self.extras):
            raise ValueError('fixed source feature families')
        for k, value in self.extras.items():
            if value.shape != (n, 3) or self.masks[k].shape != (n,) or self.masks[k].dtype != np.bool_:
                raise ValueError('extra feature/mask shape')
            _finite(value)


def make_features(keys, china_sources, us_sources):
    """Consume asset/row_index/origin only, preserving arbitrary order and duplicates."""
    assets, b = [], []
    extras, masks, cache = {k: [] for k in ('us', 'china', 'old5')}, {k: [] for k in ('us', 'china', 'old5')}, {}
    for key in keys:
        asset, ix, origin = key['asset'], key['row_index'], key['origin']
        if isinstance(ix, bool) or not isinstance(ix, (int, np.integer)):
            raise ValueError('integer source row index required')
        obs = china_sources[asset]
        if not 0 <= ix < len(obs.dates) or str(obs.dates[ix]) != origin:
            raise ValueError('observable identity mismatch')
        raw = local_har(obs.log_rv, [ix])[0]
        assets.append(asset); b.append(raw)
        for name in extras:
            ck = name, origin
            if ck not in cache:
                cache[ck] = pool_summary(china_sources if name == 'china' else us_sources,
                                         origin, china=name == 'china', lag=5 if name == 'old5' else 0)
            u, valid, _ = cache[ck]
            extras[name].append([u[0], u[1], (raw[1] - raw[3]) * u[0]])
            masks[name].append(valid)
    return FeatureBatch(np.asarray(assets), np.asarray(b, dtype=np.float64).reshape(-1, 4),
                        {k: np.asarray(v, dtype=np.float64).reshape(-1, 3) for k, v in extras.items()},
                        {k: np.asarray(v, dtype=bool) for k, v in masks.items()})


def asset_weights(assets, names=None):
    names = tuple(sorted(set(assets))) if names is None else tuple(names)
    if not len(assets) or set(assets) != set(names):
        raise ValueError('all fitted assets required in TRAIN')
    counts = {a: np.count_nonzero(assets == a) for a in names}
    return np.asarray([1. / (len(names) * counts[a]) for a in assets], dtype=np.float64)


@dataclass
class Coordinates:
    names: tuple[str, ...]
    local_mean: np.ndarray
    local_scale: np.ndarray
    extra_mean: dict[str, np.ndarray]
    extra_scale: dict[str, np.ndarray]

    @classmethod
    def fit(cls, train: FeatureBatch):
        names = tuple(sorted(set(train.asset)))
        weight = asset_weights(train.asset, names)
        means, scales = [], []
        for asset in names:
            x = train.local[train.asset == asset, 1:]
            means.append(x.mean(0)); scales.append(np.maximum(x.std(0), 1e-6))
        em, es = {}, {}
        for k in train.extras:
            valid = train.masks[k]
            if not valid.any():
                raise ValueError('no valid TRAIN external observations')
            w = weight[valid] / weight[valid].sum(); x = train.extras[k][valid]
            em[k] = w @ x
            es[k] = np.maximum(np.sqrt(w @ ((x-em[k])**2)), 1e-6)
        return cls(names, np.asarray(means), np.asarray(scales), em, es)

    def matrix(self, batch: FeatureBatch, arm: str):
        if arm not in EXTRA or not set(batch.asset).issubset(self.names):
            raise ValueError('unknown arm/asset')
        family, n_extra = EXTRA[arm]; n_base = 4 * len(self.names)
        d = np.zeros((len(batch.asset), n_base+n_extra), dtype=np.float64)
        for i, a in enumerate(self.names):
            ix = batch.asset == a
            d[ix, 4*i] = 1.
            d[ix, 4*i+1:4*i+4] = (batch.local[ix, 1:]-self.local_mean[i]) / self.local_scale[i]
        if family:
            d[:, n_base:] = (batch.masks[family][:, None]
                             * (batch.extras[family][:, :n_extra]-self.extra_mean[family][:n_extra])
                             / self.extra_scale[family][:n_extra])
        return _finite(d)

    def initial(self, raw_ols: dict[str, list[float]], arm: str):
        values = []
        for i, a in enumerate(self.names):
            beta = _finite(raw_ols[a])
            if beta.shape != (4,):
                raise ValueError('OLS coefficient shape')
            values.extend([beta[0] + self.local_mean[i] @ beta[1:],
                           *(beta[1:] * self.local_scale[i])])
        return np.r_[values, np.zeros(EXTRA[arm][1])]

    def record(self):
        return dict(names=list(self.names), local_mean=self.local_mean.tolist(),
                    local_scale=self.local_scale.tolist(),
                    extra_mean={k: v.tolist() for k, v in self.extra_mean.items()},
                    extra_scale={k: v.tolist() for k, v in self.extra_scale.items()})

    @classmethod
    def restore(cls, state):
        return cls(tuple(state['names']), _finite(state['local_mean']), _finite(state['local_scale']),
                   {k: _finite(v) for k, v in state['extra_mean'].items()},
                   {k: _finite(v) for k, v in state['extra_scale'].items()})


def fit_local_ols(batch, target, event=lambda *args: None):
    y = _finite(target)
    if y.shape != (len(batch.asset),):
        raise ValueError('target shape')
    result = {}
    for asset in sorted(set(batch.asset)):
        event('OLS_initializations', 1)
        ix = batch.asset == asset
        result[asset] = np.linalg.lstsq(batch.local[ix], y[ix], rcond=None)[0].tolist()
    return result


def persistence_scales(batch, target):
    y = _finite(target); w = asset_weights(batch.asset)
    if y.shape != w.shape or np.any((y < LOG_EPS) | (y > 50.)):
        raise ValueError('TRAIN target shape/domain')
    d = y-batch.local[:, 1]
    scales = float(w @ d**2), float(w @ (np.expm1(d)-d))
    if not np.isfinite(scales).all() or min(scales) <= 1e-8:
        raise ValueError('TRAIN persistence scales')
    return scales


def objective(theta, design, target, weight, scales):
    """No clipping: globally strongly convex extension, exact on canonical domain."""
    mse_scale, q_scale = scales
    with np.errstate(over='raise', invalid='raise'):
        z = design @ theta; error = z-target; d = -error; e = np.exp(d)
        f = .5*(weight @ error**2)/mse_scale + .5*(weight @ (np.expm1(d)-d))/q_scale + .5*RIDGE*(theta @ theta)
        g = design.T @ (weight*(error/mse_scale + .5*(1.-e)/q_scale)) + RIDGE*theta
        h = design.T @ ((weight*(1./mse_scale + .5*e/q_scale))[:, None]*design) + RIDGE*np.eye(len(theta))
    if not np.isfinite(f) or not np.isfinite(g).all() or not np.isfinite(h).all():
        raise FloatingPointError('nonfinite objective/gradient/curvature')
    return float(f), g, h


class JointHARX:
    deterministic = True

    def __init__(self, arm, coordinates):
        if arm not in ARMS:
            raise ValueError('fixed five arms only')
        self.arm, self.coordinates = arm, coordinates
        self.theta, self.info = None, None
        self._fit_started = False

    def fit(self, batch, target, scales, raw_ols, *, event: Callable = lambda *args: None,
            trace: Callable = lambda item: None, max_newton=MAX_NEWTON, max_evaluations=MAX_EVALUATIONS):
        if self._fit_started or self.theta is not None:
            raise RuntimeError('no refit or automatic retry')
        self._fit_started = True
        event('joint_fits', 1)
        d = self.coordinates.matrix(batch, self.arm); y = _finite(target)
        w = asset_weights(batch.asset, self.coordinates.names)
        if y.shape != w.shape or np.any((y < LOG_EPS) | (y > 50.)):
            raise ValueError('TRAIN target shape/domain')
        if len(scales) != 2 or not np.isfinite(scales).all() or min(scales) <= 1e-8:
            raise ValueError('TRAIN scales')
        theta = self.coordinates.initial(raw_ols, self.arm); evaluations = updates = rejects = 0
        history = []

        def evaluate(value):
            nonlocal evaluations
            if evaluations >= max_evaluations:
                raise RuntimeError('joint evaluation cap')
            event('joint_evaluations', 1); evaluations += 1
            try:
                return objective(value, d, y, w, scales)
            except FloatingPointError:
                return None

        current = evaluate(theta)
        if current is None:
            raise FloatingPointError('nonfinite initial objective')
        while True:
            f, g, h = current
            gap = float(g @ g / (2*RIDGE))
            item = dict(iteration=updates, objective=f, gradient_norm=float(np.linalg.norm(g)),
                        gap_bound=gap, evaluations=evaluations, rejected_trials=rejects)
            history.append(item); trace(item)
            if gap <= GAP_TOL:
                current = evaluate(theta)  # final certificate recomputation is counted
                if current is None or current[1] @ current[1] / (2*RIDGE) > GAP_TOL:
                    raise RuntimeError('final certificate failed')
                break
            if updates >= max_newton:
                raise RuntimeError('Newton update cap')
            step = cho_solve(cho_factor(h, lower=True, check_finite=False), -g, check_finite=False)
            slope = float(g @ step)
            if not np.isfinite(slope) or slope >= 0.:
                raise RuntimeError('invalid Newton descent')
            rate = 1.
            for _ in range(40):
                trial_theta = theta + rate*step; trial = evaluate(trial_theta)
                if trial is not None and trial[0] <= f + 1e-4*rate*slope:
                    event('Newton_iterations', 1); updates += 1
                    theta, current = trial_theta, trial
                    break
                rejects += 1; rate *= .5
            else:
                raise RuntimeError('Armijo line search failed')
        train_prediction = d @ theta
        if np.any((train_prediction < LOG_EPS) | (train_prediction > 50.)):
            raise RuntimeError('NUMERICAL_DOMAIN_FAILURE')
        f, g, _ = current
        self.theta = theta
        self.info = dict(objective=f, gradient=g.tolist(), gap_bound=float(g @ g/(2*RIDGE)),
                         numeric_lower_bound=float(f-g @ g/(2*RIDGE)), scales=list(scales),
                         TRAIN_prediction_min=float(train_prediction.min()), TRAIN_prediction_max=float(train_prediction.max()),
                         joint_evaluations=evaluations, Newton_iterations=updates,
                         rejected_trials=rejects, history=history, parameter_count=len(theta))
        return self

    def predict(self, batch):
        if self.theta is None:
            raise RuntimeError('unfitted joint readout')
        return _finite(self.coordinates.matrix(batch, self.arm) @ self.theta)

    def diagnostics(self):
        if self.info is None:
            raise RuntimeError('unfitted joint readout')
        return {**self.info, 'arm': self.arm, 'deterministic': True, 'schema': SCHEMA}

    def state(self):
        return dict(schema=SCHEMA, arm=self.arm, coordinates=self.coordinates.record(),
                    theta=_finite(self.theta).tolist(), diagnostics=self.diagnostics())

    @classmethod
    def restore(cls, state):
        if state['schema'] != SCHEMA:
            raise ValueError('state schema')
        obj = cls(state['arm'], Coordinates.restore(state['coordinates']))
        obj.theta, obj.info = _finite(state['theta']), state['diagnostics']
        obj._fit_started = True
        if obj.theta.shape != (4*len(obj.coordinates.names)+EXTRA[obj.arm][1],):
            raise ValueError('state coefficient shape')
        return obj

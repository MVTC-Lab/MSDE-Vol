"""Fixed V1 array operators and ARTIFICIAL-only readout qualification.

No data loading, split changes, financial fitting entry point or output registry.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

RADIUS = 0.15
LOW, HIGH = math.log(1e-12), 50.0
COUNTS = dict(artificial_fits=0, objective_evaluations=0)


def clock_basis():
    u = (2*np.arange(1, 49, dtype=np.float64)-49)/48
    p = np.stack((u, (3*u*u-1)/2, (5*u**3-3*u)/2))
    p -= p.mean(axis=1, keepdims=True)
    return p/np.max(np.abs(p), axis=1, keepdims=True)


PHI = clock_basis()


def energy_features(returns):
    r = np.asarray(returns, dtype=np.float64)
    if r.shape[-1:] != (48,) or not np.isfinite(r).all():
        raise ValueError('48 finite observed returns required')
    energy = r*r
    total = energy.sum(axis=-1)
    if (total <= 0).any() or not np.isfinite(total).all():
        raise ValueError('positive finite daily energy required')
    shares = energy/total[..., None]
    c = shares@PHI.T
    if np.max(np.abs(c)) > 1+2e-15:
        raise ArithmeticError('projection range')
    return c, total, shares


def window_features(daily, valid, indices):
    daily = np.asarray(daily, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    indices = np.asarray(indices, dtype=np.int64)
    if daily.ndim != 2 or daily.shape[1] != 3 or valid.shape != (len(daily),):
        raise ValueError('daily three-mode input shape')
    if (indices < 4).any() or (indices >= len(daily)).any():
        raise ValueError('five observed days required')
    x = np.zeros((len(indices), 6), dtype=np.float64)
    q = np.zeros(len(indices), dtype=bool)
    for j, i in enumerate(indices):
        if valid[i-4:i+1].all():
            if not np.isfinite(daily[i-4:i+1]).all():
                raise ValueError('nonfinite qualified input')
            x[j] = np.r_[daily[i], daily[i-4:i].mean(axis=0)]
            q[j] = True
    return x, q


def energy_permutation(asset, source_date):
    def key(i):
        return hashlib.sha256(f'{asset}|{source_date}|CLOCK_PERM_2026|{i}'.encode()).digest(), i
    return np.asarray(sorted(range(48), key=key), dtype=np.int64)


def permuted_features(returns, assets, dates):
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2 or len(r) != len(assets) or len(r) != len(dates):
        raise ValueError('per-day permutation metadata')
    return energy_features(np.stack([v[energy_permutation(a, d)] for v, a, d in zip(r, assets, dates)]))


def artificial_daily_statistics(log_rv, ids, train_mask, *, scope):
    if scope != 'ARTIFICIAL':
        raise PermissionError('real learned statistics are outside qualification')
    values, ids, mask = np.asarray(log_rv), np.asarray(ids), np.asarray(train_mask, dtype=bool)
    stats = {}
    for a in sorted(set(ids)):
        v = values[(ids == a)&mask]
        if not len(v) or not np.isfinite(v).all() or np.std(v) <= 1e-12:
            raise ValueError('TRAIN-only daily coordinate not identified')
        stats[str(a)] = (float(v.mean()), float(v.std()))
    return stats


def daily_features(log_rv, ids, statistics):
    h = np.asarray([np.tanh((v-statistics[str(a)][0])/statistics[str(a)][1])
                    for v, a in zip(log_rv, ids)])
    return np.stack((h, h*h, h*h*h), axis=1)


def artificial_tod_statistics(shares, ids, train_mask, *, scope):
    if scope != 'ARTIFICIAL':
        raise PermissionError('real TOD statistics are outside qualification')
    p, ids, mask = np.asarray(shares), np.asarray(ids), np.asarray(train_mask, dtype=bool)
    means = []
    for a in sorted(set(ids)):
        v = p[(ids == a)&mask]
        if not len(v) or not np.isfinite(v).all():
            raise ValueError('missing asset TRAIN TOD days')
        means.append(v.mean(axis=0))
    v = np.mean(means, axis=0)
    w = 1/(v+1e-8)
    return w/w.mean()


def tod_features(shares, weights):
    h = np.tanh(np.log(np.asarray(shares)@np.asarray(weights)))
    if not np.isfinite(h).all():
        raise ValueError('TOD log domain')
    return np.stack((h, h*h, h*h*h), axis=1)


def predict(anchor, features, quality, beta):
    m, x, q, b = (np.asarray(v, dtype=np.float64) for v in (anchor, features, quality, beta))
    if x.shape != (len(m), len(b)-1) or q.shape != m.shape or not np.isin(q, (0, 1)).all():
        raise ValueError('prediction input shape/mask')
    if not all(np.isfinite(v).all() for v in (m, x, q, b)):
        raise ValueError('finite prediction inputs')
    return m+q*(b[0]+x@b[1:])


def check_domain(anchor, target, quality):
    m, y, q = (np.asarray(v, dtype=np.float64) for v in (anchor, target, quality))
    if not all(np.isfinite(v).all() for v in (m, y, q)) or not np.isin(q, (0, 1)).all():
        raise ValueError('nonfinite or invalid domain mask')
    if (y < LOW).any() or (y > HIGH).any() or (m-RADIUS*q < LOW).any() or (m+RADIUS*q > HIGH).any():
        raise ValueError('official truth and full-action prediction domain qualification failed')


class ArtificialReadout:
    def __init__(self, design, anchor, target, weights, penalty, *, scope):
        if scope != 'ARTIFICIAL':
            raise PermissionError('no financial fitting entry point in this qualification')
        self.d, self.m, self.y, self.w, self.penalty = [np.asarray(v, dtype=np.float64)
            for v in (design, anchor, target, weights, penalty)]
        n, k = self.d.shape
        if self.m.shape != (n,) or self.y.shape != (n,) or self.w.shape != (n,) or self.penalty.shape != (k,):
            raise ValueError('artificial problem shape')
        if not all(np.isfinite(v).all() for v in (self.d, self.m, self.y, self.w, self.penalty)):
            raise ValueError('nonfinite artificial problem')
        if (self.w <= 0).any() or abs(self.w.sum()-1) > 1e-12 or (self.penalty < 0).any():
            raise ValueError('weights/penalty')
        e = self.y-self.m
        self.sM = float(np.sum(self.w*e*e))
        self.sQ = float(np.sum(self.w*(np.expm1(e)-e)))
        if min(self.sM, self.sQ) <= 0:
            raise ValueError('positive artificial TRAIN scales required')

    def evaluate(self, beta):
        COUNTS['objective_evaluations'] += 1
        if COUNTS['objective_evaluations'] > 100000:
            raise RuntimeError('artificial evaluation budget')
        b = np.asarray(beta, dtype=np.float64)
        z = self.m+self.d@b
        e = z-self.y
        v = np.exp(-e)
        f = .5*np.sum(self.w*e*e)/self.sM+.5*np.sum(self.w*(np.expm1(-e)+e))/self.sQ
        f += .01*np.sum(self.penalty*b*b)
        h = e/self.sM+.5*(1-v)/self.sQ
        g = self.d.T@(self.w*h)+.02*self.penalty*b
        curvature = self.w*(1/self.sM+.5*v/self.sQ)
        H = self.d.T@(curvature[:, None]*self.d)+np.diag(.02*self.penalty)
        if not np.isfinite(f) or not np.isfinite(g).all() or not np.isfinite(H).all():
            raise ArithmeticError('nonfinite artificial objective')
        return float(f), g, H

    def gradient_error_estimate(self, beta):
        """Conservative FP64 estimate, not an interval-certified libm proof.

        Inputs/scales/design treated as fixed doubles; validated with Decimal on
        artificial cases. Assumes exp relative error <=4eps and standard dot bounds.
        """
        eps = np.finfo(np.float64).eps
        gamma = lambda n: n*eps/(1-n*eps)
        b = np.asarray(beta)
        z = self.m+self.d@b
        e = z-self.y
        v = np.exp(-e)
        ez = gamma(len(b)+3)*(np.abs(self.m)+np.abs(self.d)@np.abs(b))
        ee = ez+gamma(2)*(np.abs(z)+np.abs(self.y))
        ev = np.abs(v)*(np.expm1(ee)+4*eps*np.exp(ee))
        h = e/self.sM+.5*(1-v)/self.sQ
        eh = ee/self.sM+.5*ev/self.sQ+gamma(8)*(np.abs(e)/self.sM+.5*(1+np.abs(v))/self.sQ)
        bound = np.abs(self.d).T@(self.w*eh)
        bound += gamma(len(z)+6)*(np.abs(self.d).T@(self.w*np.abs(h)))
        bound += gamma(4)*.02*self.penalty*np.abs(b)
        return np.nextafter(2*bound+1e-300, np.inf)

    def gap(self, beta, geometry):
        b = np.asarray(beta, dtype=np.float64)
        if geometry == 'l1':
            if math.fsum(abs(float(x)) for x in b) > RADIUS:
                raise ValueError('certificate requires feasible L1 point')
        elif geometry == 'box':
            if (np.abs(b) > RADIUS).any():
                raise ValueError('certificate requires feasible box point')
        else:
            raise ValueError('unknown geometry')
        f, g, _ = self.evaluate(b)
        eg = self.gradient_error_estimate(b)
        if geometry == 'l1':
            raw = float(g@b+RADIUS*np.max(np.abs(g)))
            margin = (np.abs(b).sum()+RADIUS)*np.max(eg)
        else:
            raw = float(g@b+RADIUS*np.abs(g).sum())
            margin = float(np.abs(b)@eg+RADIUS*eg.sum())
        eps = np.finfo(float).eps
        margin += 16*(len(b)+2)*eps*(np.abs(g*b).sum()+RADIUS*np.abs(g).sum())+1e-300
        if raw < -margin:
            raise ArithmeticError('negative gap outside roundoff estimate')
        return dict(objective=f, raw_gap=raw, roundoff_margin=float(margin),
                    gap_upper_estimate=float(raw+margin),
                    gradient_roundoff_estimate=eg.tolist(),
                    scope='conservative FP64 estimate under documented dot/exp assumptions; not interval proof')


def fit_artificial(problem, geometry='l1'):
    COUNTS['artificial_fits'] += 1
    if COUNTS['artificial_fits'] > 64:
        raise RuntimeError('artificial fit budget')
    k = len(problem.penalty)
    constraints = ()
    if geometry == 'l1':
        if k > 7:
            raise ValueError('V1 L1 readout dimension')
        signs = np.asarray(list(itertools.product((-1., 1.), repeat=k)))
        constraints = (LinearConstraint(signs, -np.inf, RADIUS),)
    elif geometry != 'box':
        raise ValueError('unknown geometry')
    def fg(b):
        f, g, _ = problem.evaluate(b)
        return f, g
    initial = np.zeros(k)
    result = minimize(fg, initial, jac=True, method='SLSQP',
                      bounds=Bounds(-RADIUS, RADIUS), constraints=constraints,
                      options=dict(maxiter=500, ftol=1e-12))
    b = np.asarray(result.x, dtype=float)
    violation = (math.fsum(abs(float(x)) for x in b)-RADIUS if geometry == 'l1'
                 else float(np.max(np.abs(b)))-RADIUS)
    if not result.success or violation > 1e-9:
        raise ArithmeticError(f'artificial solve stopped: {result.message}; violation={violation}')
    repair = False
    safe = np.nextafter(RADIUS, 0.)
    if geometry == 'l1' and math.fsum(abs(float(x)) for x in b) > safe:
        b *= np.nextafter(safe/math.fsum(abs(float(x)) for x in b), 0.)
        repair = True
    elif geometry == 'box' and (np.abs(b) > safe).any():
        b = np.clip(b, -safe, safe)
        repair = True
    cert = problem.gap(b, geometry)
    f0 = problem.evaluate(initial)[0]
    if cert['gap_upper_estimate'] > 1e-7 or cert['objective'] > f0+1e-10:
        raise ArithmeticError(f'artificial certification failed: {cert}')
    return b, dict(certificate=cert, iterations=int(result.nit), feasible_repair=repair,
                   scipy_success=bool(result.success), new_financial_fits=0)

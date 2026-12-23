"""One-dimensional frozen-expert integration; no import-time data access."""
from __future__ import annotations

import math
import numpy as np

ASSETS = ('BNBUSDT', 'BTCUSDT', 'ETCUSDT', 'SOLUSDT', 'XRPUSDT')
HS = ('H1', 'H5_POINT', 'H22_POINT')
SEEDS = (2026, 2027, 2028)
SCHEMA = 'msde_crypto_full_expert_scalar_v1'
GAP_TOL = 1e-10
MAX_EVAL = 82


def finite(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('finite frozen prediction arrays required')
    return x


def combine(private, public, weight):
    k, u = finite(private), finite(public)
    if k.shape != u.shape or k.ndim != 1:
        raise ValueError('aligned one-dimensional endpoints required')
    if isinstance(weight, (bool, np.bool_)) or not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('scalar simplex weight required')
    # Preserve the original endpoint bits, including at a coincident loss.
    if weight == 0:
        return k.copy()
    if weight == 1:
        return u.copy()
    return finite((1-float(weight))*k+float(weight)*u)


class ScalarProblem:
    """TRAIN-only, five-asset balanced original normalized MSE/QLIKE loss."""
    def __init__(self, private, public, target, assets, scales, *, role, event=None):
        if role != 'TRAIN':
            raise PermissionError('scalar fitting is restricted to original TRAIN')
        self.k, self.u, self.y = map(finite, (private, public, target))
        a = np.asarray(assets)
        if self.k.ndim != 1 or not len(self.k) or self.k.shape != self.u.shape or self.k.shape != self.y.shape or a.shape != self.k.shape:
            raise ValueError('aligned complete five-asset TRAIN arrays')
        if set(a.tolist()) != set(ASSETS):
            raise ValueError('complete original Crypto5 TRAIN required')
        self.scales = finite(scales)
        if self.scales.shape != (2,) or min(self.scales) <= 0:
            raise ValueError('two positive inherited persistence scales required')
        for values in (self.k, self.u, self.y):
            if values.min() < math.log(1e-12) or values.max() > 50:
                raise ValueError('official finite natural log-RV domain')
        self.w = np.array([1/(5*np.count_nonzero(a == name)) for name in a])
        self.d = self.u-self.k
        self.evaluations = 0
        self.event = event or (lambda *_: None)

    def evaluate(self, weight):
        p = combine(self.k, self.u, weight)
        self.evaluations += 1
        if self.evaluations > MAX_EVAL:
            raise RuntimeError('scalar derivative budget exceeded')
        self.event('scalar_evaluations', 1)
        e = p-self.y
        em = np.expm1(-e)
        sm, sq = self.scales
        value = math.fsum((self.w*(.5*e*e/sm+.5*(em+e)/sq)).tolist())
        terms = self.w*self.d*(e/sm-.5*em/sq)
        gradient = math.fsum(terms.tolist())
        hessian = math.fsum((self.w*self.d*self.d*(1/sm+.5*np.exp(-e)/sq)).tolist())
        # Conservative arithmetic allowance under standard float64 elementary
        # functions. This is a numerical certificate, not a statistical bound.
        magnitude = math.fsum((self.w*abs(self.d)*(abs(e)/sm+.5*(1+np.exp(-e))/sq)).tolist())
        error = 64*np.finfo(float).eps*magnitude
        p_error = 8*np.finfo(float).eps*(abs(self.k)+abs(self.u)+abs(self.y)+1)
        error += math.fsum((self.w*abs(self.d)*p_error*(1/sm+.5*np.exp(-e+p_error)/sq)).tolist())
        gap = gradient*weight-min(0., gradient)
        # Supremum of the convex FW gap over the gradient error interval.
        # A known outward endpoint derivative has exact zero FW gap; its
        # magnitude alone must not create an artificial convergence failure.
        upper_terms = ((gradient+error)*weight, -(gradient-error)*(1-weight))
        gap_upper = max(0., *upper_terms)*(1+8*np.finfo(float).eps)
        result = dict(value=value, gradient=gradient, hessian=hessian,
                      gap=gap, gap_upper=gap_upper, gradient_roundoff_bound=error)
        if not all(math.isfinite(v) for v in result.values()):
            raise ArithmeticError('nonfinite original objective; no clipping')
        return result

    def solve(self):
        left, right = self.evaluate(0.), self.evaluate(1.)
        if left['gradient'] >= 0:
            weight, result = 0., left
        elif right['gradient'] <= 0:
            weight, result = 1., right
        else:
            lo, hi = 0., 1.
            for _ in range(80):
                weight = (lo+hi)/2
                result = self.evaluate(weight)
                if result['gap_upper'] <= GAP_TOL:
                    break
                if result['gradient'] >= 0:
                    hi = weight
                else:
                    lo = weight
            else:
                raise ArithmeticError('scalar certificate not reached; no retry')
        if result['gap_upper'] > GAP_TOL:
            raise ArithmeticError('endpoint certificate not reached; no retry')
        return dict(schema=SCHEMA, fit_role='TRAIN', weight=float(weight),
                    scales=self.scales.tolist(), diagnostics=dict(**result,
                    evaluations=self.evaluations, certificate='one-dimensional convex FW upper bound',
                    elementary_function_assumption='standard float64 exp/expm1 forward accuracy'))


class IntegratedPredictor:
    """Explicit opt-in router. Other markets call the unchanged predictor."""
    def __init__(self, baseline_predict, experts, weight, *, role):
        if role not in experts.allowed_roles:
            raise PermissionError('role not approved for this adapter')
        combine(np.zeros(1), np.zeros(1), weight)
        self.baseline_predict, self.experts = baseline_predict, experts
        self.weight, self.role = float(weight), role

    def predict(self, inputs):
        clean = []
        for q in inputs:
            ix = q['row_index']
            if isinstance(ix, (bool, np.bool_)) or not isinstance(ix, (int, np.integer)) or ix < 95:
                raise ValueError('original observation row index required')
            clean.append(dict(asset=q['asset'], row_index=int(ix)))
        if not clean:
            return []
        output = np.empty(len(clean))
        private = [i for i, q in enumerate(clean) if q['asset'] in ASSETS]
        other = [i for i, q in enumerate(clean) if q['asset'] not in ASSETS]
        if other:
            values = finite(self.baseline_predict([clean[i] for i in other]))
            if values.shape != (len(other),):
                raise ValueError('unchanged route output contract')
            output[other] = values
        if private:
            keys = sorted({(clean[i]['asset'], clean[i]['row_index']) for i in private})
            packet = self.experts.extract([dict(asset=a, row_index=ix) for a, ix in keys], role=self.role)
            values = combine(packet['K'], packet['U'], self.weight)
            lookup = dict(zip(keys, values))
            for i in private:
                output[i] = lookup[clean[i]['asset'], clean[i]['row_index']]
        return finite(output).tolist()

"""Opt-in H1 convex integration. No I/O, model restoration or work at import.

This is a same-family integration test, not a new fusion algorithm. The positive
dual loss is centered, never divided by its anchor. All reported gaps retain J
units. Final performance/participation gates belong to the frozen run contract.
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.optimize import linprog

ASSETS = ('BNBUSDT', 'BTCUSDT', 'ETCUSDT', 'SOLUSDT', 'XRPUSDT')
NODES = ('OCT21', 'JAN22', 'JUL22')
ARMS = ('JOINT', 'K_HC', 'FIXED_R')
SCHEMA = 'msde_crypto_h1_joint_path_v1'
GUARD = 1e-8
GAP = 1e-7
MAX_ITER = 1000
# initial + <=(raw,inward,41 recovery) per iteration + final
MAX_EVALUATIONS = 43002
RAY_STEPS = 40
LOG_MIN = math.log(1e-12)
EPS = np.finfo(np.float64).eps


def finite(x):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('finite FP64 values required')
    return a


def domain(*arrays):
    for a in arrays:
        a = finite(a)
        if np.any((a < LOG_MIN) | (a > 50)):
            raise ValueError('unclipped canonical log-RV domain required')


def predict(k, hc, bounded, coefficients):
    k, h, b = map(finite, (k, hc, bounded))
    x = finite(coefficients)
    if k.shape != h.shape or k.shape != b.shape or x.shape != (2,):
        raise ValueError('aligned K/HC/BOUNDED and two coefficients required')
    if np.min(x) < 0 or math.fsum(map(float, x)) > 1:
        raise ValueError('exact nonnegative simplex coefficients required')
    domain(k, h, b)
    p = k + x[0] * (h-k) + x[1] * (b-k)
    domain(p)
    return p


def finite_box_bound(c, a, b, marginals, lo, hi):
    """Conservative numerical LP dual bound for the *actual* finite box.

    Bound multipliers for A*x<=b are nonpositive. Minimizing the remaining
    linear form over the box handles reduced-cost roundoff without assuming
    exact stationarity. This is FP64 arithmetic, not an interval proof.
    """
    c, a, b, dual, lo, hi = map(finite, (c, a, b, marginals, lo, hi))
    if a.shape != (len(b), len(c)) or dual.shape != b.shape or lo.shape != c.shape or hi.shape != c.shape or np.any(lo > hi):
        raise ValueError('finite-box certificate shape/bounds')
    dual = np.minimum(dual, 0.)
    reduced = c-a.T@dual
    raw = float(dual@b + np.minimum(reduced*lo, reduced*hi).sum())
    magnitude = float(1 + np.sum(abs(dual*b)) + np.maximum(abs(lo), abs(hi)) @ (abs(c)+abs(a).T@abs(dual)))
    safety = 256*EPS*(1+len(c)+len(b))*magnitude
    lower = raw-safety
    if not np.isfinite([raw, safety, lower]).all():
        raise ArithmeticError('nonfinite finite-box certificate')
    return lower, dict(A=a.tolist(), b=b.tolist(), dual=dual.tolist(),
                      lo=lo.tolist(), hi=hi.tolist(), objective=c.tolist(),
                      raw_lower=raw, safety=safety, lower=lower)


class JointSolveError(RuntimeError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


class Problem:
    def __init__(self, cells, arm, *, fixed_r=None, scope='ARTIFICIAL', event=None):
        if scope not in ('ARTIFICIAL', 'FINANCIAL') or arm not in ARMS:
            raise ValueError('explicit scope/arm required')
        self.scope, self.arm = scope, arm
        self.event = event or (lambda *_: None)
        if arm == 'FIXED_R':
            if fixed_r is None or not np.isfinite(fixed_r) or not 0 <= fixed_r <= 1:
                raise ValueError('saved same-seed HC ratio required')
            self.transform = np.array([[fixed_r], [1-fixed_r]], float)
        else:
            self.transform = np.eye(2) if arm == 'JOINT' else np.array([[1.], [0.]])
        self.size = self.transform.shape[1]
        self.cells = []
        if len(cells) != 3 or tuple(c['node'] for c in cells) != NODES:
            raise ValueError('all three historical cells in original order required')
        for cell in cells:
            k, h, b, y = [finite(cell[n]).copy() for n in ('K', 'HC', 'BOUNDED', 'target')]
            asset = np.asarray(cell['asset'])
            scales = finite(cell['train_scales'])
            if k.ndim != 1 or not len(k) or any(a.shape != k.shape for a in (h, b, y, asset)):
                raise ValueError('complete aligned historical arrays required')
            if set(asset.tolist()) != set(ASSETS) or scales.shape != (2,) or min(scales) <= 0:
                raise ValueError('five coins and positive issuance TRAIN scales required')
            domain(k, h, b, y)
            w = np.array([1/(5*np.count_nonzero(asset == name)) for name in asset])
            e = k-y
            m = float(w@(e*e)); mae = float(w@abs(e))
            q = float(w@(np.expm1(-e)+e))
            self.cells.append(dict(node=cell['node'], K=k, y=y, w=w, e=e,
                d=np.column_stack((h-k, b-k))@self.transform,
                scales=scales, M=m, A=mae, Q=q))
        self.anchor_j = float(math.fsum(.5*c['M']/c['scales'][0]+.5*c['Q']/c['scales'][1] for c in self.cells)/3)
        if not np.isfinite(self.anchor_j) or self.anchor_j < 0:
            raise ValueError('finite nonnegative anchor dual loss required')

    def coefficients(self, x):
        x = finite(x)
        if x.shape != (self.size,):
            raise ValueError('arm coordinate shape')
        return self.transform@x

    def evaluate(self, x):
        x = finite(x)
        self.coefficients(x)
        f, grad, con, jac = [], [], [], []
        for c in self.cells:
            d, w, e0 = c['d'], c['w'], c['e']
            delta = d@x; e = e0+delta
            # Difference forms avoid subtracting two nearly equal full losses.
            dm = float(w@(delta*(2*e0+delta)))
            dq = float(w@(np.exp(-e0)*np.expm1(-delta)+delta))
            da = float(w@(abs(e)-abs(e0)))
            gm = d.T@(2*w*e)
            gq = d.T@(w*(-np.expm1(-e)))
            ga = d.T@(w*np.sign(e))  # valid zero subgradient at the MAE kink
            sm, sq = c['scales']
            f.append(.5*dm/sm+.5*dq/sq)
            grad.append(.5*gm/sm+.5*gq/sq)
            for value, derivative, base in ((dm, gm, c['M']), (da, ga, c['A'])):
                denom = max(base, 1e-8)
                con.append(value/denom-GUARD)
                jac.append(derivative/denom)
        result = (float(math.fsum(f)/3), np.mean(grad, axis=0), np.array(con), np.array(jac))
        if not all(np.isfinite(a).all() for a in result):
            raise ArithmeticError('nonfinite original objective/constraints')
        return result

    def residual(self, x, result):
        return float(max(0., max(result[2]), -min(x), float(self.coefficients(x).sum())-1))

    def solve(self, *, financial_approved=False, trace=None):
        if self.scope == 'FINANCIAL' and not financial_approved:
            raise PermissionError('financial meta-fitting needs the sealed full-run approval')
        trace = trace or (lambda *_: None)
        started = time.monotonic()
        calls = iterations = recovery_calls = 0
        best = np.zeros(self.size)
        best_f = 0.
        lower = -self.anchor_j
        witness = dict(kind='nonnegative_original_dual_loss', shifted_lower=lower,
                       original_lower=0., anchor_j=self.anchor_j)
        planes, rhs = [], []
        last = {}

        def evaluate(x):
            nonlocal calls
            if calls >= MAX_EVALUATIONS:
                raise RuntimeError('outer objective-call cap')
            self.event('outer_evaluations', 1); calls += 1
            return self.evaluate(x)

        def add(x, result):
            f, g, con, jac = result
            trace(dict(event='SUPPORT',coordinates=np.asarray(x).tolist(),objective=float(f),
                       gradient=g.tolist(),constraints=con.tolist(),jacobian=jac.tolist()))
            for value, derivative, epigraph in [(f, g, -1.)] + [(v, j, 0.) for v, j in zip(con, jac)]:
                # Conservative FP64 slack for support-plane formation only.
                # Actual candidate feasibility remains strict con<=0.
                slack = 256*EPS*(1+abs(value)+sum(abs(derivative)))
                planes.append(np.r_[derivative, epigraph])
                rhs.append(float(derivative@x-value+slack))

        try:
            self.event('outer_fits', 1)
            initial = evaluate(best)
            if initial[0] != 0 or self.residual(best, initial) != 0:
                raise ValueError('K must be exactly feasible with centered objective zero')
            add(best, initial)
            c = np.r_[np.zeros(self.size), 1.]
            lo = np.r_[np.zeros(self.size), -self.anchor_j]
            hi = np.r_[np.ones(self.size), 0.]
            if self.anchor_j > GAP:
                for iterations in range(1, MAX_ITER+1):
                    a = np.vstack([np.r_[self.transform.sum(axis=0), 0.], planes])
                    b = np.r_[1., rhs]
                    self.event('outer_lp_solves', 1)
                    lp = linprog(c, A_ub=a, b_ub=b, bounds=list(zip(lo, hi)), method='highs',
                        options=dict(time_limit=10., primal_feasibility_tolerance=1e-9,
                                     dual_feasibility_tolerance=1e-9))
                    if not lp.success:
                        raise ArithmeticError('outer LP failed: '+str(lp.message))
                    lb, cert = finite_box_bound(c, a, b, lp.ineqlin.marginals, lo, hi)
                    if lb > lower:
                        lower, witness = lb, dict(cert, kind='centered_finite_box_LP', iteration=iterations)
                    raw = np.asarray(lp.x[:-1]); result = evaluate(raw)
                    add(raw, result)
                    x = np.maximum(raw, 0.)
                    total = float(self.coefficients(x).sum())
                    if total > 1:
                        x /= np.nextafter(total, np.inf)
                    if not np.array_equal(x, raw):
                        result = evaluate(x)
                    if self.residual(x, result) > 0 and result[0] < best_f:
                        good_x, good_r = np.zeros(self.size), initial
                        low, high = 0., 1.
                        for alpha in [1-1e-10] + [None]*RAY_STEPS:
                            alpha = (low+high)/2 if alpha is None else alpha
                            trial_x = alpha*x; trial = evaluate(trial_x); recovery_calls += 1
                            if self.residual(trial_x, trial) == 0:
                                low, good_x, good_r = alpha, trial_x, trial
                                if alpha == 1-1e-10 or trial[0]-lower <= GAP:
                                    break
                            else:
                                high = alpha
                        x, result = good_x, good_r
                    if self.residual(x, result) == 0 and result[0] < best_f:
                        best, best_f = x.copy(), float(result[0])
                    last = dict(iteration=iterations, incumbent=best.tolist(), shifted_objective=best_f,
                                shifted_lower=lower, gap=best_f-lower, evaluations=calls)
                    trace(last)
                    if best_f-lower < -1e-8:
                        raise ArithmeticError('lower certificate exceeds feasible objective')
                    if best_f-lower <= GAP:
                        break
                else:
                    raise RuntimeError('outer cutting-plane cap')
            final = evaluate(best)
            gap = final[0]-lower
            if self.residual(best, final) != 0 or gap > GAP or gap < -1e-8:
                raise ArithmeticError('final original-contract certificate failed')
            coefficients = self.coefficients(best)
            if min(coefficients) < 0 or math.fsum(map(float, coefficients)) > 1:
                raise ArithmeticError('output coefficients violate exact simplex')
            return dict(schema=SCHEMA, arm=self.arm, coordinates=best.tolist(),
                coefficients=coefficients.tolist(), anchor_j=self.anchor_j,
                original_objective=self.anchor_j+final[0], shifted_objective=final[0],
                original_lower=self.anchor_j+lower, shifted_lower=lower,
                gap=max(0., float(gap)), cell_constraints=final[2].tolist(),
                evaluations=calls, iterations=iterations, recovery_evaluations=recovery_calls,
                lower_bound_witness=witness, seconds=time.monotonic()-started,
                certificate_kind='FP64 convex supporting planes and actual finite-box dual; not interval arithmetic')
        except BaseException as exc:
            diagnostics = dict(error=repr(exc), evaluations=calls, iterations=iterations,
                recovery_evaluations=recovery_calls, last=last, incumbent=best.tolist(),
                shifted_objective=best_f, shifted_lower=lower, seconds=time.monotonic()-started)
            trace(dict(event='FAILED', **diagnostics))
            raise JointSolveError(str(exc), diagnostics) from exc


def check_nested(results):
    """Optimization consistency only. Gap is not an individual metric bound."""
    if set(results) != set(ARMS):
        raise ValueError('all same-contract nested controls required')
    joint = results['JOINT']['original_objective']
    for arm in ARMS[1:]:
        other = results[arm]['original_objective']
        roundoff = 256*EPS*(1+abs(joint)+abs(other))
        if joint > other+2*GAP+roundoff:
            raise ArithmeticError('JOINT worse than nested control '+arm)

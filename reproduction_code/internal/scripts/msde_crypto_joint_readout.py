"""Opt-in frozen-expert joint crypto readout. No I/O or work at import."""
from __future__ import annotations
from collections import deque
from itertools import combinations
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from internal.scripts import msde_crypto_h1_bounded_readout as inherited

ASSETS = inherited.ASSETS
ARMS = ('LEVEL_HC', 'HAR_HC', 'STATE_NO_HC', 'STATE_HC')
BASE_ARMS = dict(LEVEL_HC='LEVEL', HAR_HC='HAR', STATE_NO_HC='HAR_STATE', STATE_HC='HAR_STATE')
SIZES = dict(LEVEL_HC=6, HAR_HC=21, STATE_NO_HC=22, STATE_HC=23)
SCHEMA = 'msde_crypto_frozen_joint_readout_v1'
GUARD, GAP = inherited.GUARD, inherited.GAP
MAX_ITER, MAX_EVALUATIONS = 500, 12002
finite, domain, basis, EPS = inherited.finite, inherited.domain, inherited.basis, inherited.EPS


def has_hc(arm):
    if arm not in ARMS:
        raise ValueError('registered joint readout arm')
    return arm != 'STATE_NO_HC'


def design(features, assets, hc_delta, arm):
    d = inherited.matrix(features, assets, BASE_ARMS[arm])
    h = finite(hc_delta)
    if h.shape != (len(d),):
        raise ValueError('aligned frozen HC-K direction')
    return np.column_stack((d, h)) if has_hc(arm) else d


def penalty(arm):
    r = np.zeros((SIZES[arm], SIZES[arm]))
    old = inherited.regularizer(BASE_ARMS[arm])
    r[:len(old), :len(old)] = old
    return r


def predict(k, hc, features, assets, state):
    if state.get('schema') != SCHEMA or state['arm'] not in ARMS:
        raise ValueError('joint frozen readout identity')
    k, hc, coef = map(finite, (k, hc, state['coefficients']))
    d = design(features, assets, hc-k, state['arm'])
    if coef.shape != (d.shape[1],) or (has_hc(state['arm']) and not 0 <= coef[-1] <= 1):
        raise ValueError('coefficient shape or original HC box')
    p = k+d@coef
    domain(k, hc, p)
    return p


def lagrange_bound(values, mu, n):
    """All 2/4 convex constraints, not just the two error guards."""
    f, g, con, jac = values
    f, mu = float(f), float(mu)
    g, con, jac = map(finite, (g, con, jac))
    if not mu > 0 or con.ndim != 1 or len(con) not in (2, 4) or jac.shape != (len(con), len(g)):
        raise ValueError('positive curvature and two or four constraints')
    gram = jac@jac.T/mu
    rhs = con-jac@g/mu
    candidates = [np.zeros(len(con))]
    for size in range(1, len(con)+1):
        for ids_tuple in combinations(range(len(con)), size):
            ids = list(ids_tuple)
            try:
                v = np.linalg.solve(gram[np.ix_(ids, ids)], rhs[ids])
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(v).all() and np.min(v) >= 0:
                eta = np.zeros(len(con)); eta[ids] = v; candidates.append(eta)
    records = []
    for eta in candidates:
        residual = g+jac.T@eta
        normterm = float(residual@residual/(2*mu))
        raw = float(-eta@con+normterm)
        safety = float(512*EPS*(1+n+len(g))*(1+abs(f)+np.sum(abs(eta*con))+normterm))
        records.append(dict(multipliers=eta.tolist(), raw_gap=raw, safety=safety,
                            gap=raw+safety, lower=f-raw-safety))
    result = min(records, key=lambda x:x['gap'])
    result.update(objective=f, mu=mu, g=g.tolist(), con=con.tolist(), jac=jac.tolist(),
                  active_subsets_considered=2**len(con), multiplier_candidates=len(candidates),
                  scope='FP64 strong-convex Lagrange lower bound, not interval proof')
    return result


def cross_support_bound(upper, values, mu, n):
    upper = float(upper)
    inner = lagrange_bound(values, mu, n)
    f = float(values[0])
    safety = float(512*EPS*(1+n+len(values[1]))*(1+abs(upper)+abs(f)+abs(upper-f)))
    gap = float((upper-f)+inner['gap']+safety)
    if not np.isfinite(gap):
        raise ArithmeticError('nonfinite cross-support lower bound')
    return dict(gap=gap, lower=upper-gap, objective=upper,
                support=inner, subtraction_safety=safety,
                method='cross-support strong-convex Lagrange bound')


def record(u, values):
    f, g, con, jac = values
    return dict(coordinates=finite(u).tolist(), objective=float(f), g=finite(g).tolist(),
                con=finite(con).tolist(), jac=finite(jac).tolist())


class Problem:
    def __init__(self, packet, features, arm, scales, *, role, scope='ARTIFICIAL', event=None):
        if role != 'TRAIN' or scope not in ('ARTIFICIAL', 'FINANCIAL') or arm not in ARMS:
            raise PermissionError('original TRAIN and explicit registered scope/arm required')
        self.scope, self.arm = scope, arm
        self.event = event or (lambda *_:None)
        self.asset = np.asarray(packet['asset'])
        self.k, self.hc, self.y = [finite(packet[x]).copy() for x in ('K', 'hc', 'target')]
        if self.k.ndim != 1 or not len(self.k) or any(x.shape != self.k.shape for x in (self.hc, self.y, self.asset)):
            raise ValueError('nonempty aligned original arrays')
        domain(self.k, self.hc, self.y)
        self.scales = finite(scales).copy()
        if self.scales.shape != (2,) or min(self.scales) <= 0:
            raise ValueError('inherited positive TRAIN loss scales')
        self.d = design(features, self.asset, self.hc-self.k, arm)
        self.w = inherited.asset_weights(self.asset)
        self.r = penalty(arm)
        h0 = self.d.T@(self.w[:, None]*self.d)/self.scales[0]+2*self.r
        # Upper triangular whitening preserves scalar box on physical a last.
        lower = np.linalg.cholesky(h0)
        self.white = solve_triangular(lower.T, np.eye(len(lower)), lower=False)
        self.z = self.d@self.white
        self.rw = self.white.T@self.r@self.white
        white_h0 = self.z.T@(self.w[:, None]*self.z)/self.scales[0]+2*self.rw
        self.curvature_safety = float(512*EPS*(1+len(self.k)+len(lower))*
                                      max(1., float(np.linalg.norm(white_h0, 2))))
        self.mu = float(np.linalg.eigvalsh(white_h0)[0]-self.curvature_safety)
        if self.mu <= 0:
            raise ArithmeticError('nonpositive numerical global curvature lower bound')
        self.e0 = self.k-self.y
        self.mk, self.ak = float(self.w@(self.e0*self.e0)), float(self.w@abs(self.e0))
        self.anchor_j = float(.5*self.mk/self.scales[0]+.5*(self.w@(np.expm1(-self.e0)+self.e0))/self.scales[1])
        self.a_row = self.white[-1].copy() if has_hc(arm) else None
        self.a_upper = None
        if has_hc(arm):
            if np.any(self.a_row[:-1] != 0.) or self.a_row[-1] <= 0:
                raise ArithmeticError('triangular last-a whitening contract')
            top = 1/self.a_row[-1]
            self.a_upper = float(np.nextafter(top, 0.)) if top*self.a_row[-1] > 1 else float(top)
        self.event('target_initializations', 1)

    def evaluate(self, u):
        u = finite(u)
        if u.shape != (self.d.shape[1],):
            raise ValueError('joint whitened coordinate shape')
        delta = self.z@u
        e = self.e0+delta
        sm, sq = self.scales
        with np.errstate(over='raise', invalid='raise'):
            dm = float(self.w@(delta*(2*self.e0+delta)))
            dq = float(self.w@(np.exp(-self.e0)*np.expm1(-delta)+delta))
            f = .5*dm/sm+.5*dq/sq+float(u@self.rw@u)
            g = self.z.T@(self.w*(e/sm-.5*np.expm1(-e)/sq))+2*self.rw@u
        con = [(self.w@(delta*(2*self.e0+delta)))/max(self.mk, 1e-8)-GUARD,
               (self.w@(abs(e)-abs(self.e0)))/max(self.ak, 1e-8)-GUARD]
        jac = [self.z.T@(2*self.w*e)/max(self.mk, 1e-8),
               self.z.T@(self.w*np.sign(e))/max(self.ak, 1e-8)]
        if has_hc(self.arm):
            a = float(self.a_row@u)
            con.extend([-a, a-1.]); jac.extend([-self.a_row, self.a_row])
        if not np.isfinite(f):
            raise ArithmeticError('nonfinite original joint objective')
        return float(f), finite(g), finite(con), finite(jac)

    def solve(self, *, financial_approved=False, trace=None, diagnostic=None):
        if self.scope == 'FINANCIAL' and not financial_approved:
            raise PermissionError('full financial readout approval required')
        trace, diagnostic = trace or (lambda *_:None), diagnostic or (lambda *_:None)
        started, iterations, calls = time.monotonic(), 0, 0
        memo_u, memo_values = None, None
        supports = deque(maxlen=8)
        report = dict(arm=self.arm, scope=self.scope, recovery=[], certificate_candidates=[],
                      mu=self.mu, curvature_safety=self.curvature_safety)
        def evaluate(u):
            nonlocal calls, memo_u, memo_values
            if memo_u is not None and np.array_equal(u, memo_u):
                return memo_values
            if calls >= MAX_EVALUATIONS:
                raise RuntimeError('perfit12002 joint evaluations')
            self.event('objective_calls', 1); calls += 1
            report['evaluation_in_progress'] = np.asarray(u).tolist()
            memo_u, memo_values = np.asarray(u).copy(), self.evaluate(u)
            report['evaluation_in_progress'] = None
            return memo_values
        def finish(status, error=None):
            report.update(status=status, error=error, iterations=iterations, objective_calls=calls,
                          seconds=time.monotonic()-started,
                          last_evaluation=None if memo_values is None else record(memo_u, memo_values),
                          supports=[dict(label=k, **record(u, v)) for k, u, v in supports])
            diagnostic(report)
        try:
            zero = np.zeros(self.d.shape[1])
            initial = evaluate(zero); report['initial'] = record(zero, initial)
            if initial[0] != 0 or np.max(initial[2]) > 0:
                raise ArithmeticError('zero joint state must exactly restore feasible K')
            def callback(u):
                nonlocal iterations
                self.event('iterations', 1); iterations += 1
                values = evaluate(u)
                supports.append((f'callback_{iterations}', finite(u).copy(), values))
                trace(dict(iteration=iterations, **record(u, values)))
            bounds = None
            if has_hc(self.arm):
                bounds = [(None, None)]*(len(zero)-1)+[(0., self.a_upper)]
            self.event('readout_fits', 1)
            solution = minimize(lambda u:evaluate(u)[0], zero,
                jac=lambda u:evaluate(u)[1], method='SLSQP', bounds=bounds,
                constraints=[dict(type='ineq', fun=lambda u:-evaluate(u)[2],
                                  jac=lambda u:-evaluate(u)[3])],
                callback=callback, options=dict(maxiter=MAX_ITER, ftol=1e-12, disp=False))
            report['solver'] = dict(success=bool(solution.success), status=int(solution.status),
                                    message=str(solution.message), nit=int(solution.nit))
            raw = finite(solution.x).copy(); raw_values = evaluate(raw)
            report['raw_final'] = record(raw, raw_values)
            if not solution.success:
                raise ArithmeticError('single SLSQP failed: '+str(solution.message))
            selected = raw.copy()
            if has_hc(self.arm):
                selected[-1] = np.clip(selected[-1], 0., self.a_upper)
            values = evaluate(selected)
            if np.max(values[2]) > 0:
                best, low, high = zero.copy(), 0., 1.
                for alpha in [1-1e-10]+[None]*40:
                    alpha = (low+high)/2 if alpha is None else alpha
                    trial = alpha*selected; item = evaluate(trial)
                    report['recovery'].append(dict(alpha=alpha, **record(trial, item)))
                    if np.max(item[2]) <= 0:
                        low, best = alpha, trial
                        if alpha == 1-1e-10:
                            break
                    else:
                        high = alpha
                selected, values = best, evaluate(best)
            report['selected_final'] = record(selected, values)
            for label, support_u, support in [('initial', zero, initial), *list(supports), ('selected', selected, values)]:
                self.event('support_bounds', 1)
                cert = cross_support_bound(values[0], support, self.mu, len(self.k))
                cert.update(support_label=label, support_coordinates=support_u.tolist())
                report['certificate_candidates'].append(cert)
            cert = min(report['certificate_candidates'], key=lambda x:x['gap']).copy()
            cert.update(selected_values=record(selected, values), mu=self.mu)
            report['certificate'] = cert
            coefficients = self.white@selected
            if (np.max(values[2]) > 0 or not 0 <= cert['gap'] <= GAP or
                    (has_hc(self.arm) and not 0 <= coefficients[-1] <= 1)):
                raise ArithmeticError('strict joint feasibility/gap certificate failure')
            domain(self.k+self.d@coefficients)
            state = dict(schema=SCHEMA, arm=self.arm, coefficients=coefficients.tolist(),
                         a=float(coefficients[-1]) if has_hc(self.arm) else 0.,
                         fit_role='TRAIN', train_scales=self.scales.tolist(),
                         white=self.white.tolist(), penalty=self.r.tolist(),
                         curvature_safety=self.curvature_safety, certificate=cert,
                         anchor_objective=self.anchor_j, original_objective=self.anchor_j+values[0],
                         whitened_coordinates=selected.tolist(), iterations=iterations,
                         objective_calls=calls, recovery_calls=len(report['recovery']),
                         solver_message=str(solution.message), seconds=time.monotonic()-started)
            self.event('certificates', 1)
            finish('ACCEPTED')
            return state
        except BaseException as exc:
            finish('FAILED', repr(exc))
            raise


def metric_error(state, packet, features):
    d = design(features, packet['asset'], finite(packet['hc'])-packet['K'], state['arm'])
    white = finite(state['white'])
    radius = float(np.sqrt(2*state['certificate']['gap']/state['certificate']['mu']))
    delta = np.linalg.norm(d@white, axis=1)*radius
    p = predict(packet['K'], packet['hc'], features, packet['asset'], state)
    e = p-packet['target']
    records = []
    for a in ASSETS:
        at = packet['asset'] == a
        z, er = delta[at], e[at]
        with np.errstate(over='raise', invalid='raise'):
            records.append([np.mean(2*abs(er)*z+z*z), np.sqrt(np.mean(z*z)),
                            np.mean(z), np.mean(z*(1+np.exp(-er+z)))])
    bound = np.mean(records, axis=0)
    finite(bound)
    return dict(zip(('log_mse','log_rmse','log_mae','qlike'), map(float, bound)))


def conditional_projection(d, target, *, role):
    """Input-only TRAIN projection; never alters predictive features."""
    if role != 'TRAIN':
        raise PermissionError('projection fit only on TRAIN inputs')
    a, b = finite(d), finite(target)
    if b.ndim == 1:
        b = b[:, None]
    rcond = 512*EPS*max(a.shape)
    # Role rows are equal per asset in this contract; caller supplies sqrt(w).
    transform, _, rank, singular = np.linalg.lstsq(a, b, rcond=rcond)
    if rank != a.shape[1]:
        raise ArithmeticError('conditional contribution projection rank failure')
    condition = float(singular[0]/singular[-1])
    tau = float(2048*EPS*(len(a)+a.shape[1])*max(1., float(np.linalg.norm(b, 2)))*(1+condition))
    return dict(coefficients=transform.tolist(), rank=int(rank), condition=condition,
                rcond=float(rcond), tolerance=tau, role='TRAIN_INPUT_ONLY', targets_used=False)

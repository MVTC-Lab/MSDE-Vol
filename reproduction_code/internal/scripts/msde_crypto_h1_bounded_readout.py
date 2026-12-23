"""Opt-in, frozen-basis crypto readout adaptation. No I/O or fitting at import."""
from __future__ import annotations
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from internal.scripts.msde_crypto_h1_joint_path import ASSETS, finite, domain, EPS

SCHEMA = 'msde_crypto_h1_bounded_readout_v1'
ARMS = ('LEVEL', 'HAR', 'HAR_STATE')
SIZES = dict(LEVEL=5, HAR=20, HAR_STATE=22)
GUARD, GAP = 1e-8, 1e-7
MAX_ITER, MAX_EVALUATIONS = 500, 12002


from models.MSDE_Vol import (
    crypto_bounded_basis as basis,
)


def matrix(features, assets, arm):
    assets = np.asarray(assets)
    if arm not in ARMS or assets.ndim != 1 or set(assets) != set(ASSETS):
        raise ValueError('registered arm and all five assets required')
    d = np.zeros((len(assets), SIZES[arm]))
    for i, name in enumerate(ASSETS):
        at = assets == name
        x = finite(features[name])
        if x.shape != (int(at.sum()), 6):
            raise ValueError('aligned four HAR and two inherited state columns')
        if arm == 'LEVEL':
            d[at, i] = x[:, 0]
        else:
            d[at, 4*i:4*i+4] = x[:, :4]
            if arm == 'HAR_STATE':
                d[at, -2:] = x[:, 4:]
    return d


def regularizer(arm):
    r = np.zeros((SIZES[arm], SIZES[arm]))
    if arm != 'LEVEL':
        slope = np.diag([0., 1., 1., 1.])
        share = np.eye(5)-np.ones((5, 5))/5
        r[:20, :20] = np.kron(1e-5*np.eye(5)+.1*share, slope)/5
        if arm == 'HAR_STATE':
            r[-2:, -2:] = np.eye(2)*1e-5
    return r


def asset_weights(assets):
    assets = np.asarray(assets)
    return np.array([1/(5*np.count_nonzero(assets == a)) for a in assets])


def input_projection(d, assets, *, diagnostics=False):
    """TRAIN input-only diagnostic; never changes predictions or uses targets."""
    d = finite(d)
    if d.shape != (len(assets), 22):
        raise ValueError('full TRAIN HAR/state basis required')
    w = asset_weights(assets)
    h, s = d[:, :20], d[:, 20:]
    gram = h.T@(w[:, None]*h)
    eig = np.linalg.eigvalsh(gram)
    threshold = 512*EPS*(1+len(d)+20)*max(1., float(np.linalg.norm(gram, 2)))
    if eig[0] <= threshold:
        raise ValueError('TRAIN HAR projection requires numerically full-rank input basis')
    cross = h.T@(w[:, None]*s)
    t = finite(np.linalg.solve(gram, cross))
    info = dict(rank=20, gram_min_eigenvalue=float(eig[0]), rank_threshold=threshold,
        gram_condition=float(eig[-1]/eig[0]), normal_equation_inf=float(np.max(abs(gram@t-cross))),
        fit_role='TRAIN_INPUT_ONLY', target_used=False)
    return (t, info) if diagnostics else t


def predict(anchor, features, assets, state):
    if state['schema'] != SCHEMA or state['arm'] not in ARMS:
        raise ValueError('candidate state identity')
    d = matrix(features, assets, state['arm'])
    c = finite(state['coefficients'])
    if c.shape != (d.shape[1],):
        raise ValueError('candidate coefficient shape')
    p = finite(anchor)+d@c
    domain(p)
    return p


def lagrange_certificate(f, g, con, jac, mu, n):
    """Two nonnegative multipliers, strong-convex lower bound in J units."""
    f = float(f)
    g, con, jac = map(finite, (g, con, jac))
    if mu <= 0 or con.shape != (2,) or jac.shape != (2, len(g)):
        raise ValueError('positive curvature and two convex constraints')
    candidates = [np.zeros(2)]
    gram = jac@jac.T/mu
    rhs = con-jac@g/mu
    for ids in ([0], [1], [0, 1]):
        try:
            v = np.linalg.solve(gram[np.ix_(ids, ids)], rhs[ids])
        except np.linalg.LinAlgError:
            continue
        if np.min(v) >= 0 and np.isfinite(v).all():
            lam = np.zeros(2); lam[ids] = v; candidates.append(lam)
    records = []
    for lam in candidates:
        residual = g+jac.T@lam
        normterm = float(residual@residual/(2*mu))
        raw = float(-lam@con+normterm)
        safety = 512*EPS*(1+n+len(g))*(1+abs(f)+np.sum(abs(lam*con))+normterm)
        records.append(dict(multipliers=lam.tolist(), raw_gap=raw,
            safety=float(safety), gap=float(raw+safety), lower=float(f-raw-safety)))
    cert = min(records, key=lambda x:x['gap'])
    cert.update(g=g.tolist(), con=con.tolist(), jac=jac.tolist(), mu=float(mu),
                objective=f, scope='FP64 strong-convex Lagrange bound; not interval proof')
    return cert


class Problem:
    def __init__(self, packet, features, arm, scales, alpha, *, role,
                 scope='ARTIFICIAL', event=None):
        if role != 'TRAIN':
            raise PermissionError('fitting only on original TRAIN')
        if scope not in ('ARTIFICIAL', 'FINANCIAL') or arm not in ARMS:
            raise ValueError('explicit scope/arm')
        self.scope, self.arm = scope, arm
        self.event = event or (lambda *_:None)
        self.asset = np.asarray(packet['asset'])
        self.k, hc, self.y = [finite(packet[k]).copy() for k in ('K', 'hc', 'target')]
        if (self.k.ndim != 1 or not len(self.k) or hc.shape != self.k.shape
                or self.y.shape != self.k.shape or self.asset.shape != self.k.shape):
            raise ValueError('aligned scalar predictions/targets/assets')
        if not np.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError('saved nondegenerate K_HC coefficient')
        self.alpha = float(alpha)
        self.anchor = self.k+self.alpha*(hc-self.k)
        domain(self.k, hc, self.y, self.anchor)
        self.scales = finite(scales).copy()
        if self.scales.shape != (2,) or min(self.scales) <= 0:
            raise ValueError('inherited positive TRAIN scales')
        self.d = matrix(features, self.asset, arm)
        self.w = asset_weights(self.asset)
        self.r = regularizer(arm)
        h0 = self.d.T@(self.w[:, None]*self.d)/self.scales[0]+2*self.r
        l = np.linalg.cholesky(h0)
        self.white = solve_triangular(l.T, np.eye(len(l)), lower=False)
        self.z = self.d@self.white
        self.rw = self.white.T@self.r@self.white
        hwhite = self.z.T@(self.w[:, None]*self.z)/self.scales[0]+2*self.rw
        safety = 512*EPS*(1+len(self.k)+len(l))*max(1., float(np.linalg.norm(hwhite, 2)))
        self.mu = float(np.linalg.eigvalsh(hwhite)[0]-safety)
        if self.mu <= 0:
            raise ValueError('positive numerical curvature certificate required')
        self.ea, self.ek = self.anchor-self.y, self.k-self.y
        self.mk, self.ak = float(self.w@(self.ek*self.ek)), float(self.w@abs(self.ek))
        self.anchor_j = float(.5*(self.w@(self.ea*self.ea))/self.scales[0]
            +.5*(self.w@(np.expm1(-self.ea)+self.ea))/self.scales[1])
        self.event('target_initializations', 1)
        self.projection = self.projection_diagnostics = None
        if arm == 'HAR_STATE':
            self.projection, self.projection_diagnostics = input_projection(
                matrix(features, self.asset, 'HAR_STATE'), self.asset, diagnostics=True)
            self.event('projection_solves', 1)

    def evaluate(self, u):
        u = finite(u)
        if u.shape != (self.d.shape[1],):
            raise ValueError('whitened parameter shape')
        delta = self.z@u
        e = self.ea+delta
        sm, sq = self.scales
        with np.errstate(over='raise', invalid='raise'):
            dm = float(self.w@(delta*(2*self.ea+delta)))
            dq = float(self.w@(np.exp(-self.ea)*np.expm1(-delta)+delta))
            f = .5*dm/sm+.5*dq/sq+float(u@self.rw@u)
            g = self.z.T@(self.w*(e/sm-.5*np.expm1(-e)/sq))+2*self.rw@u
        change = self.anchor-self.k+delta
        gm = float(self.w@(change*(2*self.ek+change)))/max(self.mk, 1e-8)-GUARD
        ga = float(self.w@(abs(e)-abs(self.ek)))/max(self.ak, 1e-8)-GUARD
        jac = np.array([self.z.T@(2*self.w*e)/max(self.mk, 1e-8),
                        self.z.T@(self.w*np.sign(e))/max(self.ak, 1e-8)])
        result = (float(f), finite(g), finite([gm, ga]), finite(jac))
        if not np.isfinite(f):
            raise ArithmeticError('nonfinite convex objective')
        return result

    def solve(self, *, financial_approved=False, trace=None):
        if self.scope == 'FINANCIAL' and not financial_approved:
            raise PermissionError('sealed full-run approval required for financial fitting')
        trace = trace or (lambda *_:None)
        calls = iterations = recovery = 0
        started = time.monotonic()
        memo_u, memo_value = None, None
        def evaluate(u):
            nonlocal calls, memo_u, memo_value
            if memo_u is not None and np.array_equal(u, memo_u):
                return memo_value
            if calls >= MAX_EVALUATIONS:
                raise RuntimeError('per-fit full objective-call cap')
            self.event('objective_calls', 1); calls += 1
            memo_u, memo_value = np.asarray(u).copy(), self.evaluate(u)
            return memo_value
        zero = np.zeros(self.d.shape[1])
        initial = evaluate(zero)
        if initial[0] != 0 or np.max(initial[2]) > 0:
            raise ValueError('saved A must be strictly TRAIN-feasible with centered zero objective')
        def callback(u):
            nonlocal iterations
            self.event('iterations', 1); iterations += 1
            f, _, c, _ = evaluate(u)
            trace(dict(iteration=iterations, shifted_objective=f, constraints=c.tolist()))
        self.event('readout_fits', 1)
        result = minimize(lambda u:evaluate(u)[0], zero,
            jac=lambda u:evaluate(u)[1], method='SLSQP', callback=callback,
            constraints=[dict(type='ineq', fun=lambda u:-evaluate(u)[2], jac=lambda u:-evaluate(u)[3])],
            options=dict(maxiter=MAX_ITER, ftol=1e-12, disp=False))
        if not result.success:
            raise RuntimeError('single SLSQP fit failed: '+str(result.message))
        selected = finite(result.x).copy()
        values = evaluate(selected)
        if np.max(values[2]) > 0:
            best = zero.copy(); low, high = 0., 1.
            for alpha in [1-1e-10]+[None]*40:
                alpha = (low+high)/2 if alpha is None else alpha
                trial = selected*alpha; item = evaluate(trial); recovery += 1
                if np.max(item[2]) <= 0:
                    low, best = alpha, trial
                    if alpha == 1-1e-10:
                        break
                else:
                    high = alpha
            selected, values = best, evaluate(best)
        f, g, con, jac = values
        cert = lagrange_certificate(f, g, con, jac, self.mu, len(self.k))
        if np.max(con) > 0 or cert['gap'] > GAP or cert['gap'] < 0:
            raise ArithmeticError('original-unit feasibility/gap certificate failed')
        coefficients = self.white@selected
        domain(self.anchor+self.d@coefficients)
        self.event('certificates', 1)
        return dict(schema=SCHEMA, arm=self.arm, coefficients=coefficients.tolist(),
            alpha=self.alpha, fit_role='TRAIN', train_scales=self.scales.tolist(),
            anchor_objective=self.anchor_j, original_objective=self.anchor_j+f,
            certificate=cert, white=self.white.tolist(), penalty=self.r.tolist(),
            projection=None if self.projection is None else self.projection.tolist(),
            projection_diagnostics=self.projection_diagnostics,
            whitened_coordinates=selected.tolist(), objective_calls=calls,
            iterations=iterations, recovery_calls=recovery,
            solver_message=str(result.message), seconds=time.monotonic()-started)


def activity(anchor, features, assets, state, e_replay):
    if state['arm'] != 'HAR_STATE':
        raise ValueError('state diagnostic for full arm only')
    d = matrix(features, assets, 'HAR_STATE')
    c, t = finite(state['coefficients']), finite(state['projection'])
    prediction = finite(anchor)+d@c
    tau = max(64*EPS*float(np.max(1+abs(prediction))), 10*e_replay)
    raw = d[:, 20:]@c[20:]
    conditional = (d[:, 20:]-d[:, :20]@t)@c[20:]
    rms = lambda x:float(np.sqrt(np.mean(x*x)))
    return dict(tau=tau, raw_state_RMS=rms(raw), conditional_state_RMS=rms(conditional),
                effective_state=bool(rms(conditional)>tau), projection_fit_role='TRAIN_INPUT_ONLY')


def metric_error(features, assets, state, prediction, target):
    d = matrix(features, assets, state['arm'])@finite(state['white'])
    radius = np.sqrt(2*state['certificate']['gap']/state['certificate']['mu'])
    dp = np.linalg.norm(d, axis=1)*radius
    e = finite(prediction)-finite(target)
    out = []
    for a in ASSETS:
        at = np.asarray(assets) == a
        z, r = dp[at], e[at]
        with np.errstate(over='raise', invalid='raise'):
            out.append([np.mean(2*abs(r)*z+z*z), np.sqrt(np.mean(z*z)),
                        np.mean(z), np.mean(z*(1+np.exp(-r+z)))])
    bounds = np.mean(out, axis=0)+128*EPS*(1+len(e))*(1+np.max(abs(e))**2+np.max(np.exp(-e)))
    return dict(zip(('log_mse', 'log_rmse', 'log_mae', 'qlike'), map(float, bounds)))

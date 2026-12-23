"""Isolated numerical repair; statistical functions are inherited without changes."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import linprog
from internal.scripts import h22_frozen_market_robust_fusion as original

POINT_TOL = original.POINT_TOL
GAP_TOL = original.GAP_TOL
MAX_ITER = original.MAX_ITER
MAX_EVALUATIONS = 6002
RAY_STEPS = 40
METHOD = 'original_cutting_planes_with_verified_anchor_ray_v1'


class PoolSolveError(RuntimeError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def residual(problem, x, result):
    return float(max(0., np.max(result[2]), np.max(problem.simplex() @ x - 1), -np.min(x)))


def simplex_inward(problem, x):
    """Remove LP bound roundoff. Every changed point is evaluated again."""
    x = np.maximum(np.asarray(x, float), 0.).copy()
    for row in x.reshape(problem.groups, len(problem.names)):
        if row.sum() > 1.:
            row /= np.nextafter(row.sum(), np.inf)
    return x


def ray_recovery(problem, x, result, evaluate, anchor_result, lower):
    """Find an actually feasible point on [anchor,x], without changing constraints.

    Convexity and the exact anchor justify a feasible initial bracket. No recovered
    point supplies a lower certificate; the original relaxed LP alone supplies it.
    """
    if residual(problem, x, result) <= POINT_TOL:
        return x, result, 0
    low, high = 0., 1.
    feasible_x, feasible_result = np.zeros(problem.size), anchor_result
    steps = 0
    # A tiny inward move usually suffices for a rounded active constraint.
    for alpha in [1. - 1e-10] + [None] * RAY_STEPS:
        alpha = (low + high) / 2 if alpha is None else alpha
        candidate = alpha * x
        trial = evaluate(candidate)
        steps += 1
        if residual(problem, candidate, trial) <= POINT_TOL:
            low, feasible_x, feasible_result = alpha, candidate, trial
            if alpha == 1. - 1e-10 or trial[0] - lower <= GAP_TOL:
                break
        else:
            high = alpha
    return feasible_x, feasible_result, steps


def box_dual_bound(objective, a, b, marginals):
    """The same conservative finite-box dual formula as the sealed parent."""
    dual = np.minimum(np.asarray(marginals, float), 0.)
    reduced = objective - a.T @ dual
    lo = np.r_[np.zeros(len(objective) - 1), -1.]
    hi = np.r_[np.ones(len(objective) - 1), 0.]
    raw = float(dual @ b + np.minimum(reduced * lo, reduced * hi).sum())
    safety = float(1e-10 * (1 + abs(dual @ b) + np.sum(abs(reduced))))
    return raw - safety, dict(A=a.tolist(), b=b.tolist(), dual=dual.tolist(),
        raw_lower=raw, safety=safety, lower=raw - safety)


class Problem(original.Problem):
    def solve(self, event=None, trace=None):
        event = event or (lambda *_: None)
        trace = trace or (lambda *_: None)
        start = time.monotonic()
        calls = iterations = recoveries = recovery_evaluations = 0
        planes, rhs = [], []
        best = np.zeros(self.size)
        best_value, lower, feasibility = 0., -1., 0.
        last = dict(event='INITIALIZING', coordinates=best.tolist())
        witness = dict(kind='nonnegative_QLIKE', lower=-1.)

        def evaluate(x):
            nonlocal calls
            if calls >= MAX_EVALUATIONS:
                raise RuntimeError('Pool evaluation cap')
            event('pool_evaluations', 1)
            calls += 1
            result = self.evaluate(x)
            if not all(np.isfinite(v).all() for v in result):
                raise FloatingPointError('Nonfinite original evaluation')
            trace(dict(event='EVALUATION', call=calls, coordinates=np.asarray(x).tolist(),
                objective=float(result[0]), constraints=result[2].tolist()))
            return result

        def add(x, result):
            f, g, con, jac, _ = result
            planes.append(np.r_[g, -1.]); rhs.append(float(g @ x - f))
            for value, grad in zip(con, jac):
                planes.append(np.r_[grad, 0.])
                rhs.append(float(grad @ x - value + POINT_TOL))

        try:
            event('pool_solves', 1)
            initial = evaluate(best)
            if abs(initial[0]) > 1e-10 or np.max(initial[2]) > 1e-10:
                raise ValueError('Anchor must be feasible and zero objective')
            add(best, initial)
            base = np.c_[self.simplex(), np.zeros(self.groups)]
            bounds = [(0., 1.)] * self.size + [(-1., 0.)]
            objective = np.r_[np.zeros(self.size), 1.]
            for iteration in range(1, MAX_ITER + 1):
                iterations = iteration
                event('pool_lp_solves', 1)
                a = np.vstack([base, np.asarray(planes)])
                b = np.r_[np.ones(self.groups), rhs]
                lp = linprog(objective, A_ub=a, b_ub=b, bounds=bounds, method='highs',
                    options=dict(time_limit=original.MAX_LP_SECONDS,
                        primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
                if not lp.success:
                    raise RuntimeError('Pool LP failed: ' + str(lp.message))
                certified, new_witness = box_dual_bound(objective, a, b, lp.ineqlin.marginals)
                if certified > lower:
                    lower, witness = certified, dict(new_witness, kind='original_relaxed_LP', iteration=iteration)
                raw_x = np.asarray(lp.x[:-1])
                result = evaluate(raw_x)
                raw_result = result
                raw_residual = residual(self, raw_x, result)
                last = dict(event='LP_CANDIDATE', iteration=iteration, coordinates=raw_x.tolist(),
                    objective=float(result[0]), residual=raw_residual, lower=lower,
                    incumbent_objective=best_value, gap=best_value-lower)
                trace(last)
                x = simplex_inward(self, raw_x)
                if not np.array_equal(x, raw_x):
                    result = evaluate(x)
                recovered_steps = 0
                if residual(self, x, result) > POINT_TOL and result[0] < best_value:
                    x, result, recovered_steps = ray_recovery(self, x, result, evaluate, initial, lower)
                    recoveries += 1
                    recovery_evaluations += recovered_steps
                feasible = residual(self, x, result)
                if feasible <= POINT_TOL and result[0] < best_value:
                    best, best_value, feasibility = x.copy(), float(result[0]), feasible
                gap = best_value - lower
                last = dict(last, event='ITERATION', accepted_coordinates=x.tolist(),
                    accepted_residual=feasible, recovery_steps=recovered_steps,
                    incumbent_objective=best_value, lower=lower, gap=gap)
                trace(last)
                if gap < -1e-8:
                    raise RuntimeError('Lower certificate exceeds feasible objective')
                if gap <= GAP_TOL:
                    break
                # The support point remains the original LP point, not a proxy.
                add(raw_x, raw_result)
            else:
                raise RuntimeError('Pool cutting-plane iteration cap')
            final = evaluate(best)
            final_residual = residual(self, best, final)
            final_gap = float(final[0] - lower)
            if final_residual > POINT_TOL or final_gap > GAP_TOL or final_gap < -1e-8:
                raise RuntimeError('Final original-contract verification failed')
            diagnostics = dict(objective=float(final[0]), conservative_lower_bound=lower,
                gap=max(0., final_gap), feasibility=final_residual, iterations=iterations,
                evaluations=calls, seconds=time.monotonic()-start, method=METHOD,
                certificate='unchanged convex supporting planes and finite-box LP dual; numerical safety, not interval arithmetic',
                anchor_only=bool(np.max(abs(best)) <= 1e-10),
                cell_constraints=final[2].tolist(), cell_relative_qlike=final[4].tolist(),
                recoveries=recoveries, recovery_evaluations=recovery_evaluations)
            trace(dict(event='COMPLETE', **diagnostics))
            return dict(schema=original.SCHEMA, arm=self.arm, market_names=self.market_names,
                expert_names=['BOUNDED']+self.names, weights=self.weights(best), coordinates=best.tolist(),
                diagnostics=diagnostics, lower_bound_witness=witness)
        except BaseException as exc:
            failure = dict(event='FAILED', error=repr(exc), last_iteration=last,
                incumbent_coordinates=best.tolist(), incumbent_objective=best_value,
                conservative_lower_bound=lower, gap=best_value-lower, evaluations=calls,
                iterations=iterations, recoveries=recoveries,
                recovery_evaluations=recovery_evaluations, seconds=time.monotonic()-start)
            trace(failure)
            raise PoolSolveError(str(exc), failure) from exc


"""Isolated fixed-state system criterion. No data I/O or fitting at import.

P is a score metric; its principal blocks are NOT marginal precisions.
Only ``solve`` optimizes. All predictors/HC offsets and nuisance P stay fixed.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

SCHEMA = "h22_joint_asset_error_v1"
LOWER, UPPER = float(np.log(1e-12)), 50.
SOLVER = dict(maxiter=1000, maxfun=6002, ftol=1e-15, gtol=1e-10,
              maxls=50, maxcor=20)
GAP_TOL = 1e-9


def finite(value):
    a = np.asarray(value, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite numerical input")
    return a


def metric_check(matrix):
    p = finite(matrix)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or not len(p):
        raise ValueError("nonempty square metric required")
    if np.max(abs(p-p.T)) > 1e-10 or np.max(abs(p.diagonal()-1)) > 1e-10:
        raise ValueError("symmetric unit-diagonal metric required")
    eigen = np.linalg.eigvalsh(p)
    if eigen[0] <= 1e-10 or eigen[-1]/eigen[0] > (len(p)+1)**2*(1+1e-8):
        raise ValueError("metric SPD/condition refusal")
    return dict(min_eigenvalue=float(eigen[0]), max_eigenvalue=float(eigen[-1]),
                condition=float(eigen[-1]/eigen[0]))


def residual_metric(residuals, nodes, assets):
    """One frozen half-identity metric; caller qualifies legal source first.

    Does not select shrinkage, fill missing dates, or update from refit errors.
    Rows must be the complete, source-qualified market-date vectors.
    """
    r = finite(residuals)
    names = list(assets)
    node = np.asarray(nodes).astype(str)
    if (r.ndim != 2 or r.shape != (len(node), len(names)) or not len(r)
            or names != sorted(set(names)) or np.any(node == "")):
        raise ValueError("complete residual panel/node/asset identity")
    centered = r.copy()
    means = {}
    for label in sorted(set(node)):
        keep = node == label
        if int(keep.sum()) < 2:
            raise ValueError("source node has insufficient dates")
        means[label] = r[keep].mean(0)
        centered[keep] -= means[label]
    S = centered.T @ centered / len(r)
    if not np.isfinite(S).all() or np.min(S.diagonal()) <= 1e-12:
        raise ValueError("source residual variance refusal")
    C = S / np.sqrt(S.diagonal()[:, None]*S.diagonal()[None, :])
    C = (C+C.T)/2
    ce = np.linalg.eigvalsh(C)
    if (np.max(abs(C.diagonal()-1)) > 1e-10
            or ce[0] < -1e-10*max(1., float(np.max(abs(ce))))):
        raise ValueError("source correlation PSD/diagonal refusal")
    R = .5*C+.5*np.eye(len(names))
    re = np.linalg.eigvalsh(R)
    if re[0] <= 0 or re[-1]/re[0] > (len(names)+1)*(1+1e-8):
        raise ValueError("shrunk correlation condition refusal")
    Q = cho_solve(cho_factor(R, lower=True), np.eye(len(names)))
    P = Q / np.sqrt(Q.diagonal()[:, None]*Q.diagonal()[None, :])
    diagnostic = metric_check(P)
    return dict(assets=names, source_dates=len(r), source_node_means={k:v.tolist() for k,v in means.items()},
                S=S.tolist(), C=C.tolist(), R=R.tolist(), Q=Q.tolist(), P=P.tolist(),
                shrinkage=.5, R_condition=float(re[-1]/re[0]), **diagnostic)


def permute_metrics(metrics):
    result, distances = {}, {}
    for market, item in sorted(metrics.items()):
        p = finite(item["P"])
        order = np.roll(np.arange(len(p)), -1)
        perm = p[np.ix_(order, order)]
        distances[market] = float(np.linalg.norm(perm-p)/max(1., float(np.linalg.norm(p))))
        result[market] = dict(assets=list(item["assets"]), P=perm.tolist())
    return result, distances, all(x <= 1e-10 for x in distances.values())


def point_operator(assets, markets, target_dates, metrics):
    """Sparse W^.5 P[S,S] W^.5 with every provided row exactly once."""
    a, m, dates = (np.asarray(v).astype(str) for v in (assets, markets, target_dates))
    if not (a.ndim == m.ndim == dates.ndim == 1 and len(a) == len(m) == len(dates) and len(a)):
        raise ValueError("row identity dimensions")
    if any(np.any(v == "") for v in (a, m, dates)) or len(set(zip(a, dates))) != len(a):
        raise ValueError("duplicate/empty asset-target identity")
    names, counts = np.unique(a, return_counts=True)
    count = dict(zip(names, counts))
    weights = np.array([1/(len(names)*count[x]) for x in a])
    roots = np.sqrt(weights)
    if set(m) != set(metrics):
        raise ValueError("metric market coverage")
    row_parts, col_parts, value_parts, info = [], [], [], {}
    seen_assets = set()
    for market in sorted(metrics):
        item = metrics[market]
        order = list(item["assets"])
        take = np.flatnonzero(m == market)
        actual = sorted(set(a[take]))
        if order != actual or seen_assets.intersection(order):
            raise ValueError("metric asset order/membership")
        seen_assets.update(order)
        p = finite(item["P"])
        if p.shape != (len(order), len(order)):
            raise ValueError("metric asset dimension")
        metric_check(p)
        date_names, di = np.unique(dates[take], return_inverse=True)
        local = {name:j for j,name in enumerate(order)}
        index = np.full((len(date_names), len(order)), -1, dtype=np.int64)
        index[di, [local[x] for x in a[take]]] = take
        shape = (len(date_names), len(order), len(order))
        rr = np.broadcast_to(index[:, :, None], shape).reshape(-1)
        cc = np.broadcast_to(index[:, None, :], shape).reshape(-1)
        keep = (rr >= 0) & (cc >= 0)
        values = np.broadcast_to(p, shape).reshape(-1)[keep]
        rr, cc = rr[keep], cc[keep]
        row_parts.append(rr); col_parts.append(cc)
        value_parts.append(values*roots[rr]*roots[cc])
        sizes, frequencies = np.unique((index >= 0).sum(1), return_counts=True)
        info[market] = dict(rows=len(take), dates=len(date_names), assets=len(order),
                            subset_sizes={str(k):int(v) for k,v in zip(sizes, frequencies)})
    K = sparse.coo_matrix((np.concatenate(value_parts),
        (np.concatenate(row_parts), np.concatenate(col_parts))), shape=(len(a),len(a))).tocsr()
    if not np.allclose(K.diagonal(), weights, rtol=0, atol=1e-14):
        raise ValueError("all-row metric diagonal identity")
    return K, weights, info


class CoupledProblem:
    """Arbitrary frozen sparse J allows independent artificial checks.

    Production adapter fixes qweight=.1 and the original Lambda/scales.
    """
    def __init__(self, J, offset, target, assets, markets, target_dates, metrics,
                 penalty, sM, sQ, *, qweight=.1):
        self.J = sparse.csr_matrix(J, dtype=np.float64)
        self.offset, self.y = finite(offset).reshape(-1), finite(target).reshape(-1)
        self.penalty = finite(penalty)
        n, d = self.J.shape
        if (not np.isfinite(self.J.data).all() or len(self.offset) != n or len(self.y) != n
                or self.penalty.shape != (d,d) or np.max(abs(self.penalty-self.penalty.T)) > 1e-12):
            raise ValueError("frozen design/offset/penalty dimensions")
        if np.min(np.linalg.eigvalsh(self.penalty)) < -1e-12:
            raise ValueError("penalty must be PSD")
        if not n or not d or np.any((self.y < LOWER) | (self.y > UPPER)):
            raise ValueError("target domain/empty design")
        self.sM, self.sQ, self.qweight = map(float, (sM, sQ, qweight))
        if not np.isfinite([self.sM,self.sQ,self.qweight]).all() or min(self.sM,self.sQ) <= 0 or self.qweight < 0:
            raise ValueError("objective scales")
        self.K, self.weights, self.coverage = point_operator(assets, markets, target_dates, metrics)
        if self.K.shape[0] != n:
            raise ValueError("training metadata rows")
        H0 = 2*(self.J.T @ (self.K @ self.J)).toarray()/self.sM+2*self.penalty
        self.H0 = (H0+H0.T)/2
        eigen = np.linalg.eigvalsh(self.H0)
        if eigen[0] <= 0 or eigen[-1]/eigen[0] > 1e12:
            raise ValueError("new coupled H0 SPD/condition refusal")
        self.factor = cho_factor(self.H0, lower=True)
        # Triangular operations must not read the undefined upper cho_factor half.
        self.L = np.tril(self.factor[0])
        gram = (self.J.T @ self.J.multiply(self.weights[:,None])).toarray()
        ge = np.linalg.eigvalsh((gram+gram.T)/2)
        if ge[-1] <= 0 or ge[0] < -1e-10*max(1.,float(ge[-1])):
            raise ValueError("predictive Gram numerical refusal")
        active = ge[ge > ge[-1]*1e-10]
        self.diagnostics = dict(nominal_readouts=d, predictive_rank=len(active),
            predictive_gram_max=float(ge[-1]), predictive_gram_min_active=float(active[0]),
            H0_min=float(eigen[0]), H0_max=float(eigen[-1]), H0_condition=float(eigen[-1]/eigen[0]),
            rows=n, point_operator_nnz=int(self.K.nnz), coverage=self.coverage)

    def prediction(self, theta):
        x = finite(theta).reshape(-1)
        if len(x) != self.J.shape[1]:
            raise ValueError("readout dimension")
        return finite(self.offset+self.J@x)

    def value_gradient(self, theta):
        x = finite(theta).reshape(-1)
        z = self.prediction(x)
        e = z-self.y
        Ke = self.K@e
        with np.errstate(over="raise", invalid="raise"):
            delta = self.y-z
            expm = np.expm1(delta)
            point = float(e@Ke/self.sM)
            q = float(self.qweight/self.sQ*np.dot(self.weights, expm-delta))
            px = self.penalty@x
            value = point+q+float(x@px)
            row = 2*Ke/self.sM-self.qweight/self.sQ*self.weights*expm
            grad = np.asarray(self.J.T@row).reshape(-1)+2*px
        if not np.isfinite(value):
            raise ValueError("nonfinite objective")
        return float(value), finite(grad)

    def certificate(self, theta):
        value, grad = self.value_gradient(theta)
        gap = float(.5*grad@cho_solve(self.factor,grad))
        if not np.isfinite(gap) or gap < 0:
            raise ValueError("invalid new coupled gap")
        return dict(objective=value, extension_gap_bound=gap,
                    certificate_scope="fixed-state fixed-P convex TRAIN extension; finite precision")

    def solve(self, warm, event=None):
        event = event or (lambda *_:None)
        event("readout_solves",1)
        started = time.monotonic()
        counts = dict(iterations=0,calls=0)
        def objective(u):
            if counts["calls"] >= SOLVER["maxfun"]:
                raise RuntimeError("per-readout objective cap")
            event("objective_calls",1); counts["calls"] += 1
            x = solve_triangular(self.L.T, u, lower=False)
            f,g = self.value_gradient(x)
            return f,solve_triangular(self.L,g,lower=True)
        def callback(_):
            if counts["iterations"] >= SOLVER["maxiter"]:
                raise RuntimeError("per-readout iteration cap")
            event("readout_iterations",1); counts["iterations"] += 1
        u0 = self.L.T@finite(warm).reshape(-1)
        result = minimize(objective,u0,jac=True,method="L-BFGS-B",callback=callback,options=SOLVER)
        value,gwhite = objective(result.x)  # Included in the same hard call cap.
        gap = float(.5*gwhite@gwhite)
        if not result.success or not np.isfinite(gap) or gap > GAP_TOL:
            raise RuntimeError(f"readout convergence/certificate failure: {result.message}; gap={gap}")
        x = solve_triangular(self.L.T,result.x,lower=False)
        z = self.prediction(x)
        if np.any((z < LOWER) | (z > UPPER)):
            raise ValueError("final TRAIN prediction outside official domain")
        return x, dict(**counts,objective=value,extension_gap_bound=gap,
            seconds=time.monotonic()-started,success=True,**self.diagnostics)

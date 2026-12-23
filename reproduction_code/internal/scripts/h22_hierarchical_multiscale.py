"""Fixed-basis direct multiscale regression. No import-time fitting or Torch.

The certificate concerns the untruncated convex TRAIN extension. Official
finance metrics, including their clipping, remain the reporting authority.
"""
from __future__ import annotations
import json
import time
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import minimize

SCHEMA = "h22_hierarchical_multiscale_direct_v1"
LOWER, UPPER = float(np.log(1e-12)), 50.
QUANTILES = (.05, .275, .5, .725, .95)
RIDGE, ROUGHNESS, QWEIGHT = 1e-5, .01, .1
GRID = (.001, .01, .1)
SOLVER = dict(maxiter=1000, maxfun=2000, maxls=30, maxcor=30,
              gtol=1e-10, ftol=1e-14)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def finite(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite core value")
    return x


def statistics_from_windows(windows):
    x = finite(windows)
    if x.ndim != 3 or x.shape[1:] != (96, 15):
        raise ValueError("production96/Base15 windows required")
    rv = x[:, :, 14]
    return np.column_stack((rv[:, -1], rv[:, -5:].mean(1), rv[:, -22:].mean(1)))


def weighted_quantiles(x, weights):
    order = np.argsort(x, kind="stable")
    values, w = x[order], weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    return values[np.searchsorted(cdf, QUANTILES, side="left")]


def natural_raw(u, knots, derivative=0):
    """Three nonlinear natural cubic columns, explicit linear extrapolation."""
    u, k = finite(u).reshape(-1), finite(knots)
    if k.shape != (5,) or np.min(np.diff(k)) <= 1e-6:
        raise ValueError("degenerate knots")
    if derivative not in (0, 1, 2):
        raise ValueError("derivative")

    def inside(v, degree):
        # For degree 0/1/2 evaluate h, h', h'' respectively.
        p = 3-degree
        multiplier = (1., 3., 6.)[degree]
        diff = np.maximum(v[:, None]-k[:4], 0.)**p
        right = np.maximum(v[:, None]-k[4], 0.)**p
        d = multiplier*(diff-right)/(k[4]-k[:4])
        return d[:, :3]-d[:, 3, None]

    clipped = np.clip(u, k[0], k[-1])
    result = inside(clipped, derivative)
    if derivative == 0:
        result += (u-clipped)[:, None]*inside(clipped, 1)
    elif derivative == 2:
        result[(u < k[0]) | (u > k[-1])] = 0.
    return result


def spline_columns(u, state, derivative=0):
    u = finite(u).reshape(-1)
    projection, transform = np.asarray(state["projection"]), np.asarray(state["transform"])
    raw = natural_raw(u, state["knots"], derivative)
    if derivative == 0:
        raw -= np.column_stack((np.ones(len(u)), u)) @ projection
    elif derivative == 1:
        raw -= projection[1]
    return raw @ transform


def fit_spline(u, weights):
    k = weighted_quantiles(u, weights)
    if np.min(np.diff(k)) <= 1e-6:
        raise ValueError("TRAIN repeated/near-repeated knots")
    linear = np.column_stack((np.ones(len(u)), u))
    raw = natural_raw(u, k)
    projection = np.linalg.solve(linear.T @ (weights[:, None]*linear),
                                 linear.T @ (weights[:, None]*raw))
    residual = raw-linear @ projection
    gram = residual.T @ (weights[:, None]*residual)
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues[0] <= 1e-10 or eigenvalues[-1]/eigenvalues[0] > 1e10:
        raise ValueError("TRAIN residual spline rank/condition")
    transform = np.linalg.solve(np.linalg.cholesky(gram).T, np.eye(3))
    state = dict(knots=k.tolist(), projection=projection.tolist(), transform=transform.tolist())
    nodes, quadrature_weights = np.polynomial.legendre.leggauss(4)
    rough = np.zeros((3, 3))
    for lo, hi in zip(k[:-1], k[1:]):
        v = (lo+hi)/2+(hi-lo)/2*nodes
        second = spline_columns(v, state, 2)
        rough += second.T @ (quadrature_weights[:, None]*(hi-lo)/2*second)
    state["roughness"] = ((rough+rough.T)/2).tolist()
    # Exact endpoint/extrapolation identities, without approximate differentiation.
    for boundary, direction in ((k[0], -1.), (k[-1], 1.)):
        points = boundary+direction*np.array([0., 1., 2.])
        val, der, sec = (spline_columns(points, state, j) for j in range(3))
        errors = (np.max(abs(val[2]-2*val[1]+val[0])),
                  np.max(abs(der-der[0])), np.max(abs(sec)))
        if max(errors) > 1e-9:
            raise ValueError("natural boundary numerical identity")
    return state


def fit_preprocessing(features):
    names = sorted(features)
    stats, standardized, weights = {}, [], []
    for name in names:
        x = finite(features[name])
        if x.ndim != 2 or x.shape[1] != 3 or not len(x):
            raise ValueError("three nonempty statistics required")
        mean, std = x.mean(0), x.std(0)
        if np.any(std < 1e-8):
            raise ValueError("TRAIN feature variance")
        stats[name] = dict(mean=mean.tolist(), std=std.tolist(), train_rows=len(x))
        standardized.append((x-mean)/std)
        weights.append(np.full(len(x), 1/(len(names)*len(x))))
    u, w = np.concatenate(standardized), np.concatenate(weights)
    return dict(schema=SCHEMA, assets=names, statistics=stats,
                splines=[fit_spline(u[:, j], w) for j in range(3)],
                fit_role="TRAIN", effective_history=22, input_support=96)


def design(features, preprocessing, nonlinear):
    result = {}
    for name, value in features.items():
        st = preprocessing["statistics"][name]
        u = (finite(value)-np.asarray(st["mean"]))/np.asarray(st["std"])
        columns = [np.ones((len(u), 1)), u]
        if nonlinear:
            columns.extend(spline_columns(u[:, j], preprocessing["splines"][j]) for j in range(3))
        result[name] = finite(np.column_stack(columns))
    return result


def sharing_operator(markets):
    """Asset-equal normalized quadratic operator, with eigenvalues 0/.25/1."""
    labels, count = np.asarray(markets), len(markets)
    group = np.zeros((count, count))
    for label in sorted(set(markets)):
        loc = np.flatnonzero(labels == label)
        group[np.ix_(loc, loc)] = 1/len(loc)
    return np.eye(count)-group+.25*(group-np.ones((count, count))/count)


def q_extension(target, prediction):
    with np.errstate(over="raise", invalid="raise"):
        difference = np.clip(finite(target), LOWER, UPPER)-finite(prediction)
        return finite(np.expm1(difference)-difference)


def clipping_diagnostic(target, prediction, official_pointwise, *, require_equal=False):
    z = finite(prediction)
    q = q_extension(target, z)
    official = finite(official_pointwise(z, finite(target)))
    result = dict(predictions_below=int(np.sum(z < LOWER)), predictions_above=int(np.sum(z > UPPER)),
                  min_prediction=float(z.min()), max_prediction=float(z.max()),
                  max_QLIKE_difference=float(np.max(abs(q-official))))
    if require_equal and (result["predictions_below"] or result["predictions_above"]
                          or result["max_QLIKE_difference"] > 1e-12):
        raise ValueError("sealed TRAIN/VAL QLIKE extension domain/difference")
    return result


class ConvexProblem:
    def __init__(self, features, targets, markets, preprocessing, arm, sharing,
                 *, qweight=QWEIGHT, ridge=RIDGE, roughness=ROUGHNESS):
        if arm not in "ABCD" or (arm in "AC" and sharing != 0):
            raise ValueError("arm/sharing identity")
        self.arm, self.sharing = arm, float(sharing)
        self.names = sorted(features)
        if set(targets) != set(features) or set(markets) != set(features):
            raise ValueError("TRAIN asset mismatch")
        self.preprocessing = preprocessing
        cells = design(features, preprocessing, arm in "CD")
        self.n, self.p = len(cells), next(iter(cells.values())).shape[1]
        self.lengths = np.array([len(cells[a]) for a in self.names])
        self.starts = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.ids = np.repeat(np.arange(self.n), self.lengths)
        self.x = np.concatenate([cells[a] for a in self.names])
        self.y = finite(np.concatenate([targets[a] for a in self.names])).reshape(-1)
        if len(self.y) != len(self.x):
            raise ValueError("TRAIN target length")
        self.weights = 1/(self.n*self.lengths[self.ids])
        self.initial = np.zeros((self.n, self.p))
        self.initial[:, 0] = [np.mean(targets[a]) for a in self.names]
        constant = self.initial[self.ids, 0]
        self.sM = float(np.dot(self.weights, (constant-self.y)**2))
        self.sQ = float(np.dot(self.weights, q_extension(self.y, constant)))
        if not np.isfinite(self.sM+self.sQ) or min(self.sM, self.sQ) <= 0:
            raise ValueError("degenerate TRAIN objective scales")
        self.qweight = float(qweight)
        slope = np.diag(np.r_[0., np.ones(self.p-1)])
        penalty_per_asset = ridge*slope
        if self.p == 13:
            rough = block_diag(*[np.asarray(s["roughness"]) for s in preprocessing["splines"]])
            penalty_per_asset[4:, 4:] += roughness*rough
        self.penalty = np.kron(np.eye(self.n), penalty_per_asset)/self.n
        self.penalty += self.sharing/self.n*np.kron(
            sharing_operator([markets[a] for a in self.names]), slope)
        mse_blocks = [2*cells[a].T @ cells[a]/(self.n*len(cells[a])*self.sM) for a in self.names]
        self.h0 = block_diag(*mse_blocks)+2*self.penalty
        self.factor = cho_factor(self.h0, lower=True, check_finite=True)

    def prediction(self, coefficients):
        theta = np.asarray(coefficients).reshape(self.n, self.p)
        return np.einsum("ij,ij->i", self.x, theta[self.ids])

    def value_gradient(self, coefficients):
        theta = finite(coefficients).reshape(-1)
        prediction = self.prediction(theta)
        residual = prediction-self.y
        diff = np.clip(self.y, LOWER, UPPER)-prediction
        with np.errstate(over="raise", invalid="raise"):
            expm1 = np.expm1(diff)
            loss = np.dot(self.weights, residual**2)/self.sM
            loss += self.qweight/self.sQ*np.dot(self.weights, expm1-diff)
            ptheta = self.penalty @ theta
            loss += np.dot(theta, ptheta)
            row_gradient = self.weights*(2*residual/self.sM-self.qweight/self.sQ*expm1)
            gradient = np.add.reduceat(self.x*row_gradient[:, None], self.starts, axis=0).reshape(-1)
            gradient += 2*ptheta
        if not np.isfinite(loss):
            raise ValueError("nonfinite exact objective")
        return float(loss), finite(gradient)

    def certificate(self, coefficients):
        value, gradient = self.value_gradient(coefficients)
        gap = float(.5*np.dot(gradient, cho_solve(self.factor, gradient)))
        if not np.isfinite(gap) or gap < -1e-14:
            raise ValueError("invalid convex-extension certificate")
        return dict(objective=value, extension_gap_bound=max(gap, 0.),
                    gradient_inf=float(np.max(abs(gradient))),
                    certificate_scope="untruncated convex TRAIN extension only")

    def solve(self, event=None):
        event = event or (lambda *_: None)
        calls, iterations, start = 0, 0, time.monotonic()
        event("solves", 1)

        def objective(theta):
            nonlocal calls
            if calls >= SOLVER["maxfun"]:
                raise RuntimeError("per-solve objective call cap")
            event("objective_calls", 1)
            calls += 1
            return self.value_gradient(theta)

        def callback(_):
            nonlocal iterations
            if iterations >= SOLVER["maxiter"]:
                raise RuntimeError("per-solve iteration cap")
            event("iterations", 1)
            iterations += 1

        result = minimize(objective, self.initial.reshape(-1), jac=True,
                          method="L-BFGS-B", callback=callback, options=SOLVER)
        # A verification pass is counted in the same hard objective-call cap.
        value, gradient = objective(result.x)
        gap = float(.5*np.dot(gradient, cho_solve(self.factor, gradient)))
        if not np.isfinite(gap) or gap < -1e-14:
            raise ValueError("invalid convex-extension certificate")
        certificate = dict(objective=value, extension_gap_bound=max(gap, 0.),
            gradient_inf=float(np.max(abs(gradient))),
            certificate_scope="untruncated convex TRAIN extension only")
        record = dict(success=bool(result.success), message=str(result.message),
                      iterations=iterations, objective_calls=calls,
                      seconds=time.monotonic()-start, sM=self.sM, sQ=self.sQ,
                      coefficients=self.n*self.p, **certificate)
        if not result.success or certificate["extension_gap_bound"] > 1e-7:
            raise RuntimeError("solver/certificate failure: "+encode(record))
        state = dict(schema=SCHEMA, arm=self.arm, sharing_lambda=self.sharing,
                     preprocessing=self.preprocessing, assets=self.names,
                     coefficients=result.x.reshape(self.n, self.p).tolist(),
                     diagnostics=record, qweight=self.qweight,
                     fit_role="TRAIN", refit_after_selection=False)
        return state


def predict(state, features):
    if state["schema"] != SCHEMA:
        raise ValueError("state schema")
    cells = design(features, state["preprocessing"], state["arm"] in "CD")
    theta = dict(zip(state["assets"], np.asarray(state["coefficients"])))
    return {a: finite(x @ theta[a]) for a, x in cells.items()}

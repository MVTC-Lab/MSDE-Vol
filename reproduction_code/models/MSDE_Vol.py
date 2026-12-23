"""Frozen MSDE-Vol model for the 65-asset manuscript release.

The sections follow the forecast from the temporal and statistical experts to
the three market readouts. PaperMSDEVol is the entry point for a horizon and a
seed. Each section keeps the original operators and the selected states.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import time
from collections import Counter
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cholesky, cho_factor, cho_solve, solve_triangular
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize
from scipy.special import expit, logit
from torch import Tensor, nn
from torch.nn import functional as F

from internal.scripts import h22_hierarchical_multiscale as har_core
from internal.scripts import h22_china_intraday_core as qualified
from internal.scripts import msde_china_us_harx as china_harx
from internal.scripts import msde_china_anchored_us as china_us_offset
from internal.scripts.msde_crypto_full_expert import ASSETS, HS, SEEDS, finite
from tools.release_runtime import LazyBundle, ROOT, checked, load_support, query_metadata, read

__all__ = ["PaperMSDEVol", "load_model", "query_metadata"]

VERSION = "msde_vol_v10"


# Neural temporal expert (NE)
# ---------------------------
# Map normalized lagged features and the current quarticity signal to log variance.


class C0(nn.Module):
    """Frozen POOLED-NORM-BASE15-GRU model body (5,617 trainable parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(15, 16), nn.GELU())
        self.gru = nn.GRU(16, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(33, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x: Tensor, q: Tensor) -> Tensor:
        h, _ = self.gru(self.input(x))
        return self.head(torch.cat((h[:, -1], q), 1))


NE = C0


# Decomposition-based linear expert (DLE) and the shared decomposition
# --------------------------------------------------------------------
# Apply the same moving average to the temporal histories before the frozen affine heads.


class WindowDLE(nn.Module):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.seasonal = nn.Linear(window, 1)
        self.trend = nn.Linear(window, 1)

    def forward(self, x):
        pad = 12
        padded = torch.cat((x[:, :1].repeat(1, pad, 1), x, x[:, -1:].repeat(1, pad, 1)), dim=1)
        trend = F.avg_pool1d(padded.transpose(1, 2), 25, 1).transpose(1, 2)
        seasonal_part = self.seasonal((x - trend).transpose(1, 2))
        trend_part = self.trend(trend.transpose(1, 2))
        return (seasonal_part + trend_part)[:, 14, :]


class SharedTemporalDecomposition(nn.Module):
    """The existing kernel25/replication12 operator, without learned parameters."""

    def __init__(self):
        super().__init__()
        self.calls, self.rows = Counter(), Counter()

    def forward(self, x: torch.Tensor, *, usage: str):
        if usage not in ("hc_dle", "crypto_dlinear"):
            raise ValueError("explicit decomposition consumer required")
        if x.ndim != 3 or x.shape[1] != 96 or x.shape[2] < 1 or not x.is_floating_point():
            raise ValueError("floating Nx96xC observed history required")
        self.calls[usage] += 1
        self.rows[usage] += len(x)
        padded = torch.cat((x[:, :1].repeat(1, 12, 1), x, x[:, -1:].repeat(1, 12, 1)), dim=1)
        trend = F.avg_pool1d(padded.transpose(1, 2), kernel_size=25, stride=1).transpose(1, 2)
        return x - trend, trend

    def diagnostics(self):
        return dict(
            kernel=25,
            endpoint_replication=12,
            learned_parameters=0,
            calls=dict(self.calls),
            rows=dict(self.rows),
        )


class FrozenTemporalReadout(nn.Module):
    """Reuse exact old Linear weights; preserve DLE/DLinear output conventions."""

    def __init__(self, original, decomposition: SharedTemporalDecomposition, *, mode: str):
        super().__init__()
        if mode not in ("hc_dle", "crypto_dlinear"):
            raise ValueError("registered temporal readout only")
        if not isinstance(decomposition, SharedTemporalDecomposition):
            raise TypeError("shared fixed component required")
        if mode == "hc_dle":
            if not isinstance(original, WindowDLE) or original.window != 96:
                raise ValueError("original WindowDLE96 contract required")
            self.window = original.window
        else:
            from publication_benchmark.easy_batch import _DLinear

            if not isinstance(original, _DLinear):
                raise ValueError("original DLinear contract required")
            cfg = original.config
            if (
                cfg.sequence_length != 96
                or cfg.pred_length != 1
                or cfg.individual
                or cfg.moving_average_kernel != 25
            ):
                raise ValueError("fixed DLinear96/kernel25/single output required")
            self.config = copy.deepcopy(cfg)
        for head in (original.seasonal, original.trend):
            if (
                not isinstance(head, nn.Linear)
                or head.weight.shape != (1, 96)
                or head.bias is None
            ):
                raise ValueError("unchanged private96-to1 heads required")
        # Copying existing modules preserves every value without initialization.
        self.seasonal = copy.deepcopy(original.seasonal)
        self.trend = copy.deepcopy(original.trend)
        self.decomposition, self.mode = decomposition, mode
        # Preserve native requires_grad flags: CPU Linear dispatch can change
        # rounding when these flags are changed, even inside inference_mode.
        # Runtime callers use inference_mode/no_grad and never an optimizer.
        self.eval()
        before, after = original.state_dict(), self.state_dict()
        if set(before) != set(after) or any(not torch.equal(before[k], after[k]) for k in before):
            raise ValueError("state keys or values changed during integration")

    def forward(self, x):
        if self.mode == "hc_dle" and x.shape[-1] != 15:
            raise ValueError("preserve original DLE15-channel linear operations")
        if self.mode == "crypto_dlinear" and x.shape[-1] != 1:
            raise ValueError("preserve adopted crypto one-channel time core")
        seasonal, trend = self.decomposition(x, usage=self.mode)
        value = self.seasonal(seasonal.transpose(1, 2)) + self.trend(trend.transpose(1, 2))
        return value[:, 14, :] if self.mode == "hc_dle" else value.permute(0, 2, 1)


def attach_crypto(model, decomposition):
    """Modify only this loaded instance; preserve outer scaling/direction/bias."""
    from internal.scripts.msde_crypto_signed_joint import SignedDLinear

    if not isinstance(model, SignedDLinear):
        raise TypeError("adopted crypto model required")
    if isinstance(model.net, FrozenTemporalReadout):
        if model.net.decomposition is not decomposition:
            raise ValueError("different shared component already installed")
        return model
    model.net = FrozenTemporalReadout(model.net, decomposition, mode="crypto_dlinear")
    model.eval()
    return model


def attach_dle(adapter, decomposition):
    """Preserve DeepAdapter statistics and all raw-forward affine operations."""
    if getattr(adapter, "model", None) != "dle" or adapter.net is None:
        raise ValueError("restored native DLE adapter required")
    adapter.net = FrozenTemporalReadout(adapter.net, decomposition, mode="hc_dle")
    return adapter


# Horizon-calibrated temporal expert (HC)
# ---------------------------------------
# Combine NE and DLE outputs at the given horizon and add the calibrated market shift.


def fit_router_numeric_safe(records):
    """Same native TRAIN objective/solver, retain a valid visited float iterate.

    At finite mathematical a,b the native gates are strictly increasing in H.
    Floating sigmoid saturation can erase this order. If the final iterate
    saturates, use the lowest-TRAIN-loss valid iterate from this SAME solve;
    no second fit, clipping, changed objective, or VAL-based repair is used.
    """
    steps = {"H1": 1, "H5_POINT": 5, "H22_POINT": 22}
    coefficients = {}
    for h in steps:
        row = records[h]["TRAIN"]
        cells = []
        for asset_id in np.unique(row["asset_id"]):
            use = row["asset_id"] == asset_id
            e = row["c0"][use] - row["target"][use]
            d = row["dle"][use] - row["c0"][use]
            cells.append([np.mean(e * e), np.mean(e * d), np.mean(d * d)])
        coefficients[h] = np.mean(cells, axis=0)
        if not np.isfinite(coefficients[h]).all() or coefficients[h][0] <= 0:
            raise ValueError("degenerate router TRAIN objective")
    a = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    best_valid = None

    def objective():
        nonlocal best_valid
        gates = {
            h: torch.sigmoid(b + torch.nn.functional.softplus(a) * math.log(step))
            for h, step in steps.items()
        }
        value = torch.stack(
            [
                (c[0] + 2 * gates[h] * c[1] + gates[h] * gates[h] * c[2]) / c[0]
                for h, c in coefficients.items()
            ]
        ).mean()
        g = {h: float(v.detach()) for h, v in gates.items()}
        loss = float(value.detach())
        if np.isfinite(loss) and 0 < g["H1"] < g["H5_POINT"] < g["H22_POINT"] < 1:
            if best_valid is None or loss < best_valid["J_final"]:
                best_valid = {
                    "a": float(a.detach()),
                    "b": float(b.detach()),
                    "J_final": loss,
                    "gates": g,
                }
        return value

    initial = float(objective().detach())
    optimizer = torch.optim.LBFGS(
        [a, b],
        max_iter=500,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
    )

    def closure():
        optimizer.zero_grad()
        value = objective()
        value.backward()
        return value

    optimizer.step(closure)
    final = float(objective().detach())
    g = {
        h: float(torch.sigmoid(b + torch.nn.functional.softplus(a) * math.log(step)).detach())
        for h, step in steps.items()
    }
    valid = (
        np.isfinite(final)
        and final <= initial + 1e-10
        and 0 < g["H1"] < g["H5_POINT"] < g["H22_POINT"] < 1
    )
    chosen = (
        {"a": float(a.detach()), "b": float(b.detach()), "J_final": final, "gates": g}
        if valid
        else best_valid
    )
    if chosen is None or chosen["J_final"] > initial + 1e-10:
        raise ValueError("router has no valid improving TRAIN iterate")
    return chosen["gates"], {
        **chosen,
        "J_initial": initial,
        "numerical_boundary_recovered": not valid,
        "coefficients": {h: c.tolist() for h, c in coefficients.items()},
    }


def fit_hc_calibration(records, seed):
    """Original router on TRAIN; original per-market SHIFT on TRAIN/VAL.

    records[h] has TRAIN and VAL aligned C0/DLE predictions. Router receives
    TRAIN under the old API's SELECT key, intentionally never VAL labels.
    """
    from internal.scripts import full65_horizonbridge as bridge

    gates, router = fit_router_numeric_safe(records)
    shifts = {}
    for h, parts in records.items():
        gate = gates[h]
        prepared = {
            role: {**row, "v1c": (1 - gate) * row["c0"] + gate * row["dle"]}
            for role, row in parts.items()
        }
        val = prepared["VAL"]
        for market in sorted(set(val["market"])):
            train = bridge.subset(prepared["TRAIN"], prepared["TRAIN"]["market"] == market)
            selected = bridge.subset(val, val["market"] == market)
            shifts[h + "/" + market] = bridge.fit_shift(train, selected, gate, seed)
    return {
        "schema": 1,
        "model": "hc_no_center_fullsplit",
        "seed": seed,
        "gates": gates,
        "router": router,
        "shifts": shifts,
        "router_fit_role": "TRAIN",
        "shift_fit_role": "TRAIN",
        "shift_selection_role": "VAL",
        "center": False,
        "refit_after_selection": False,
    }


def hc_prediction(calibration, horizon, markets, c0, dle, target_std):
    gate = calibration["gates"][horizon]
    shift = np.asarray(
        [
            calibration["shifts"][horizon + "/" + str(m)]["selected"]["standardized_shift"]
            for m in markets
        ]
    )
    return (1 - gate) * np.asarray(c0) + gate * np.asarray(dle) + np.asarray(target_std) * shift


# Bounded-score statistical expert (BO) and frozen H22 features
# -------------------------------------------------------------
# Turn observed log-variance histories into HAR features and bounded innovation states.


BO_SCHEMA = "h22_bounded_score_direct_v1"
BO_ARMS = ("STAT_MATCHED", "LINEAR_SCORE", "BOUNDED_SCORE")
BO_STATE_ARMS = BO_ARMS[1:]
BO_EPOCHS = 30
BO_ADAM = dict(lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8)
BO_SOLVER = dict(har_core.SOLVER)
BO_GAP_TOL = 1e-9
BO_GAMMA_RIDGE = 1e-5
BO_POINT_TOL = 1e-8
bo_finite = har_core.finite


def bo_initial_parameters():
    rho = np.array([0.7, 0.98])
    kappa = np.array([0.15, 0.04])
    return np.r_[logit(rho[0] / 0.95), logit((rho[1] - 0.95) / 0.049), logit(kappa / (2 * rho))]


def bo_decode(parameters):
    p = bo_finite(parameters)
    if p.shape != (4,):
        raise ValueError("four shared state parameters required")
    s = expit(p)
    rho = np.array([0.95 * s[0], 0.95 + 0.049 * s[1]])
    dr = np.zeros((2, 4))
    dr[0, 0] = 0.95 * s[0] * (1 - s[0])
    dr[1, 1] = 0.049 * s[1] * (1 - s[1])
    kappa = 2 * rho * s[2:]
    dk = 2 * s[2:, None] * dr
    dk[0, 2] = 2 * rho[0] * s[2] * (1 - s[2])
    dk[1, 3] = 2 * rho[1] * s[3] * (1 - s[3])
    return rho, kappa, dr, dk


def bo_encode(values, parameters, arm, *, derivatives=False, batch_size=4096):
    """Each Nx96 row resets independently; derivatives concern four raw parameters."""
    x = bo_finite(values)
    if arm not in BO_STATE_ARMS or x.ndim != 2 or x.shape[1] != 96 or len(x) == 0:
        raise ValueError("state arm and nonempty Nx96 history required")
    rho, kappa, dr, dk = bo_decode(parameters)
    states = np.empty((len(x), 2))
    jac = np.empty((len(x), 2, 4)) if derivatives else None
    for start in range(0, len(x), batch_size):
        xx = x[start : start + batch_size]
        h = np.zeros((len(xx), 2))
        dh = np.zeros((len(xx), 2, 4)) if derivatives else None
        for i in range(96):
            error = xx[:, i] - h.sum(axis=1)
            u = np.tanh(error / 2) if arm == "BOUNDED_SCORE" else error / 2
            if derivatives:
                w = 0.5 * (1 - u * u) if arm == "BOUNDED_SCORE" else np.full(len(xx), 0.5)
                du = -w[:, None] * dh.sum(axis=1)
                dh = (
                    rho[None, :, None] * dh
                    + h[:, :, None] * dr[None, :, :]
                    + kappa[None, :, None] * du[:, None, :]
                    + u[:, None, None] * dk[None, :, :]
                )
            h = rho * h + kappa * u[:, None]
        states[start : start + len(xx)] = h
        if derivatives:
            jac[start : start + len(xx)] = dh
    bo_finite(states)
    if derivatives:
        return states, bo_finite(jac)
    return states


def bo_features(histories):
    result = {}
    for asset, history in histories.items():
        x = bo_finite(history)
        if x.ndim != 2 or x.shape[1] != 96 or not len(x):
            raise ValueError("complete96 history required")
        result[asset] = np.column_stack((x[:, -1], x[:, -5:].mean(1), x[:, -22:].mean(1)))
    return result


def bo_baseline_state(reference, markets, arm):
    if (
        arm not in BO_ARMS
        or reference["arm"] != "B"
        or reference["sharing_lambda"] != 0.1
        or reference["qweight"] != 0.1
    ):
        raise ValueError("matched B identity")
    if set(reference["assets"]) != set(markets):
        raise ValueError("market membership")
    return dict(
        schema=BO_SCHEMA,
        arm=arm,
        epoch=0,
        reference=copy.deepcopy(reference),
        assets=list(reference["assets"]),
        market_by_asset=dict(markets),
        market_names=sorted(set(markets.values())),
        coefficients=copy.deepcopy(reference["coefficients"]),
        gamma=np.zeros((len(set(markets.values())), 2)).tolist(),
        parameters=bo_initial_parameters().tolist(),
        refit_after_selection=False,
        parameter_count=(
            4 * len(markets)
            if arm == "STAT_MATCHED"
            else 4 * len(markets) + 2 * len(set(markets.values())) + 4
        ),
    )


def bo_predict(state, histories):
    if state["schema"] != BO_SCHEMA or state["arm"] not in BO_ARMS:
        raise ValueError("state schema/arm")
    raw = bo_features(histories)
    if state["epoch"] == 0:
        return har_core.predict(state["reference"], raw)
    if state["arm"] not in BO_STATE_ARMS:
        raise ValueError("statistical control must retain original B")
    design = har_core.design(raw, state["reference"]["preprocessing"], False)
    theta = dict(zip(state["assets"], bo_finite(state["coefficients"])))
    gammas = dict(zip(state["market_names"], bo_finite(state["gamma"])))
    result = {}
    for asset, x in design.items():
        st = state["reference"]["preprocessing"]["statistics"][asset]
        center, scale = st["mean"][0], st["std"][0]
        h = bo_encode(
            (bo_finite(histories[asset]) - center) / scale, state["parameters"], state["arm"]
        )
        result[asset] = bo_finite(
            x @ theta[asset] + scale * (h @ gammas[state["market_by_asset"][asset]])
        )
    return result


class BOTrainingData:
    """Original B coordinates, penalty and fixed TRAIN-only loss scales."""

    def __init__(self, histories, targets, markets, reference):
        self.reference = copy.deepcopy(reference)
        self.markets = dict(markets)
        bo_baseline_state(reference, markets, "BOUNDED_SCORE")
        self.raw_features = bo_features(histories)
        self.base = har_core.ConvexProblem(
            self.raw_features, targets, markets, reference["preprocessing"], "B", 0.1
        )
        q = self.base
        if q.names != reference["assets"] or not np.allclose(
            [q.sM, q.sQ],
            [reference["diagnostics"]["sM"], reference["diagnostics"]["sQ"]],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError("original B TRAIN scales or asset order differ")
        self.market_names = sorted(set(markets.values()))
        self.market_ids = np.array([self.market_names.index(markets[a]) for a in q.names])
        self.row_markets = self.market_ids[q.ids]
        centers = np.array(
            [reference["preprocessing"]["statistics"][a]["mean"][0] for a in q.names]
        )
        scales = np.array(
            [reference["preprocessing"]["statistics"][a]["std"][0] for a in q.names]
        )
        self.scales = scales[q.ids]
        self.values = (
            np.concatenate([bo_finite(histories[a]) for a in q.names]) - centers[q.ids, None]
        ) / self.scales[:, None]
        self.n_theta = 4 * len(q.names)
        self.n_gamma = 2 * len(self.market_names)
        self.size = self.n_theta + self.n_gamma
        self.penalty = np.zeros((self.size, self.size))
        self.penalty[: self.n_theta, : self.n_theta] = q.penalty
        self.penalty[self.n_theta :, self.n_theta :] = (
            np.eye(self.n_gamma) * BO_GAMMA_RIDGE / len(self.market_names)
        )

    def unpack_predictions(self, values):
        return {
            a: values[start : start + length].copy()
            for a, start, length in zip(self.base.names, self.base.starts, self.base.lengths)
        }


class BOProfile:
    def __init__(self, data, parameters, arm, event=None):
        self.data, self.parameters, self.arm = data, bo_finite(parameters).copy(), arm
        self.event = event or (lambda *_: None)
        self.event("train_state_passes", 1)
        self.event("train_state_rows", len(data.values))
        h, jac = bo_encode(data.values, parameters, arm, derivatives=True)
        self.h = h * data.scales[:, None]
        self.jac = jac * data.scales[:, None, None]
        q, nt = data.base, data.n_theta
        h0 = 2 * data.penalty.copy()
        h0[:nt, :nt] = q.h0
        for i, (start, length) in enumerate(zip(q.starts, q.lengths)):
            sl = slice(start, start + length)
            gm = nt + 2 * data.market_ids[i]
            cross = 2 * q.x[sl].T @ (self.h[sl] * q.weights[sl, None]) / q.sM
            h0[4 * i : 4 * i + 4, gm : gm + 2] += cross
            h0[gm : gm + 2, 4 * i : 4 * i + 4] += cross.T
            h0[gm : gm + 2, gm : gm + 2] += (
                2 * self.h[sl].T @ (self.h[sl] * q.weights[sl, None]) / q.sM
            )
        self.chol = cholesky(h0, lower=True)

    def prediction(self, coefficients):
        d = self.data
        return d.base.prediction(coefficients[: d.n_theta]) + np.einsum(
            "ij,ij->i", self.h, coefficients[d.n_theta :].reshape(-1, 2)[d.row_markets]
        )

    def value_gradient(self, coefficients):
        d, q = self.data, self.data.base
        c = bo_finite(coefficients)
        p = self.prediction(c)
        residual = p - q.y
        diff = np.clip(q.y, har_core.LOWER, har_core.UPPER) - p
        with np.errstate(over="raise", invalid="raise"):
            ex = np.expm1(diff)
            value = np.dot(q.weights, residual**2) / q.sM + 0.1 / q.sQ * np.dot(
                q.weights, ex - diff
            )
            pc = d.penalty @ c
            value += np.dot(c, pc)
            row = q.weights * (2 * residual / q.sM - 0.1 / q.sQ * ex)
            gradient = 2 * pc
            gradient[: d.n_theta] += np.add.reduceat(
                q.x * row[:, None], q.starts, axis=0
            ).reshape(-1)
            for j in range(len(d.market_names)):
                keep = d.row_markets == j
                gradient[d.n_theta + 2 * j : d.n_theta + 2 * j + 2] += self.h[keep].T @ row[keep]
        return float(value), bo_finite(gradient)

    def state_gradient(self, coefficients):
        d, q = self.data, self.data.base
        p = self.prediction(coefficients)
        with np.errstate(over="raise", invalid="raise"):
            row = q.weights * (
                2 * (p - q.y) / q.sM
                - 0.1 / q.sQ * np.expm1(np.clip(q.y, har_core.LOWER, har_core.UPPER) - p)
            )
        gammas = coefficients[d.n_theta :].reshape(-1, 2)[d.row_markets]
        dz = np.einsum("nij,ni->nj", self.jac, gammas)
        return bo_finite(row @ dz)

    def solve(self, warm):
        """Whiten with MSE curvature; fixed-state convex gap is .5||g_white||²."""
        self.event("readout_solves", 1)
        counts = dict(iterations=0, calls=0)
        started = time.monotonic()

        def objective(u):
            if counts["calls"] >= BO_SOLVER["maxfun"]:
                raise RuntimeError("per-readout objective cap")
            self.event("objective_calls", 1)
            counts["calls"] += 1
            coeff = solve_triangular(self.chol.T, u, lower=False)
            value, grad = self.value_gradient(coeff)
            return value, solve_triangular(self.chol, grad, lower=True)

        def callback(_):
            self.event("readout_iterations", 1)
            counts["iterations"] += 1

        u0 = self.chol.T @ bo_finite(warm)
        result = minimize(
            objective, u0, jac=True, method="L-BFGS-B", callback=callback, options=BO_SOLVER
        )
        value, gradient = objective(result.x)
        gap = float(0.5 * np.dot(gradient, gradient))
        if not result.success or gap > BO_GAP_TOL:
            raise RuntimeError(
                "readout convergence/certificate failure: "
                + har_core.encode(
                    dict(
                        success=bool(result.success),
                        message=str(result.message),
                        gap=gap,
                        **counts,
                    )
                )
            )
        coeff = bo_finite(solve_triangular(self.chol.T, result.x, lower=False))
        return coeff, dict(
            objective=value,
            extension_gap_bound=gap,
            gradient_white_inf=float(abs(gradient).max()),
            certificate_scope="fixed-state untruncated convex TRAIN extension only",
            seconds=time.monotonic() - started,
            success=True,
            **counts,
        )

    def model_state(self, coeff, diagnostics, epoch):
        d = self.data
        state = bo_baseline_state(d.reference, d.markets, self.arm)
        state.update(
            epoch=epoch,
            coefficients=coeff[: d.n_theta].reshape(-1, 4).tolist(),
            gamma=coeff[d.n_theta :].reshape(-1, 2).tolist(),
            parameters=self.parameters.tolist(),
            diagnostics=diagnostics,
            parameter_count=d.size + 4,
            optimizer=BO_ADAM,
        )
        return state


def bo_train(data, arm, event, save_epoch, save_initial_profile, *, epochs=BO_EPOCHS):
    """Only the caller may authorize real-data training; this function has no IO."""
    if arm not in BO_ARMS or not 1 <= epochs <= BO_EPOCHS:
        raise ValueError("training contract")
    state0 = bo_baseline_state(data.reference, data.markets, arm)
    # Exact original coefficient predictions, without fitting or state injection.
    pred0 = har_core.predict(data.reference, data.raw_features)
    save_epoch(0, state0, pred0)
    if arm == "STAT_MATCHED":
        return
    parameters = bo_initial_parameters()
    profile = BOProfile(data, parameters, arm, event)
    warm = np.r_[np.asarray(data.reference["coefficients"]).reshape(-1), np.zeros(data.n_gamma)]
    coeff, diagnostics = profile.solve(warm)
    save_initial_profile(profile.model_state(coeff, diagnostics, -1))
    first, second = np.zeros(4), np.zeros(4)
    for epoch in range(1, epochs + 1):
        event("state_updates", 1)
        gradient = profile.state_gradient(coeff)
        first = BO_ADAM["beta1"] * first + (1 - BO_ADAM["beta1"]) * gradient
        second = BO_ADAM["beta2"] * second + (1 - BO_ADAM["beta2"]) * gradient**2
        parameters -= (
            BO_ADAM["lr"]
            * (first / (1 - BO_ADAM["beta1"] ** epoch))
            / (np.sqrt(second / (1 - BO_ADAM["beta2"] ** epoch)) + BO_ADAM["eps"])
        )
        profile = BOProfile(data, parameters, arm, event)
        coeff, diagnostics = profile.solve(coeff)
        diagnostics.update(
            previous_state_gradient=gradient.tolist(),
            adam_first=first.tolist(),
            adam_second=second.tolist(),
        )
        save_epoch(
            epoch,
            profile.model_state(coeff, diagnostics, epoch),
            data.unpack_predictions(profile.prediction(coeff)),
        )


def bo_h22_features(state, histories, *, expected_epoch=20):
    """Four original HAR columns plus two original scaled bounded states."""
    from internal.scripts.h22_joint_asset_error_adapter import check_frozen
    from internal.scripts.h22_joint_asset_error import finite as joint_finite

    check_frozen(state, expected_epoch=expected_epoch)
    if not histories or not set(histories).issubset(state["assets"]):
        raise ValueError("prediction asset support")
    x = har_core.design(bo_features(histories), state["reference"]["preprocessing"], False)
    result = {}
    for name, history in histories.items():
        st = state["reference"]["preprocessing"]["statistics"][name]
        center, scale = st["mean"][0], st["std"][0]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("frozen scale")
        h = bo_encode(
            (joint_finite(history) - center) / scale, state["parameters"], "BOUNDED_SCORE"
        )
        result[name] = np.column_stack((x[name], scale * h))
    return result


# US equity readout and risk composition
# --------------------------------------
# Use the aligned US panel to compute the risk composition and relative reversion terms.


US_RISK_ARMS = ("COMPOSITION", "PEER_RV", "SIGN_BLIND", "LEVEL")
US_RISK_RADIUS = 0.15


def us_rolling(value):
    """22 observed days, invalid windows retained as unavailable, not imputed."""
    v = np.asarray(value, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 7:
        raise ValueError("RV/BV/J/up/down/return/logRV required")
    rv, bv, jump, up, down, ret, logrv = v.T
    valid = (
        np.isfinite(v).all(axis=1) & (rv > 0) & (bv > 0) & (jump >= 0) & (up >= 0) & (down >= 0)
    )
    daily = np.zeros((len(v), 8))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        s = (down[valid] - up[valid]) / rv[valid]
        daily[valid] = np.column_stack(
            (
                np.log(bv[valid] / rv[valid]),
                np.log1p(jump[valid] / rv[valid]),
                s,
                abs(s),
                logrv[valid],
                ret[valid] > 0,
                rv[valid],
                bv[valid],
            )
        )
    out = np.zeros_like(daily)
    q = np.zeros(len(v), dtype=bool)
    if len(v) >= 22:
        out[21:] = np.lib.stride_tricks.sliding_window_view(daily, 22, axis=0).mean(axis=-1)
        q[21:] = np.lib.stride_tricks.sliding_window_view(valid, 22).all(axis=-1)
    return out, q


def us_raw_features(store, record):
    """Uses only dates/observations; labels are deliberately not inspected."""
    names = sorted(store)
    if len(names) != 40 or not set(record["asset"]) <= set(names):
        raise ValueError("exact US40 universe required")
    n = len(record["asset"])
    q = np.zeros(n, dtype=bool)
    packs = {a: dict(u=np.zeros((n, 3)), v=np.zeros((n, 3))) for a in US_RISK_ARMS[:-1]}
    prepared = {}
    for name in names:
        date = np.asarray(store[name]["date"]).astype("datetime64[D]")
        if np.isnat(date).any() or (np.diff(date).astype(int) <= 0).any():
            raise ValueError("strict observed-date order")
        prepared[name] = (date, *us_rolling(store[name]["values"]))
    query_dates = np.asarray(record["origin"]).astype("datetime64[D]")
    peer_ids = np.array([[j for j in range(40) if j != i] for i in range(40)])
    for date in np.unique(query_dates):
        loc = np.flatnonzero(query_dates == date)
        peer = np.zeros((40, 8))
        ok = np.zeros(40, dtype=bool)
        for j, name in enumerate(names):
            dates, r, good = prepared[name]
            ix = np.searchsorted(dates, date, side="left") - 1
            if ix >= 21 and good[ix] and int((date - dates[ix]).astype(int)) <= 7:
                peer[j] = r[ix]
                ok[j] = True
        for pos in loc:
            name = str(record["asset"][pos])
            ai = names.index(name)
            ix = int(record["row_index"][pos])
            dates, own, good = prepared[name]
            if ix < 95 or ix >= len(dates) or dates[ix] != date:
                raise ValueError("original input96 query identity")
            others = peer_ids[ai]
            if not good[ix] or not ok[others].all():
                continue
            q[pos] = True
            peers = peer[others]
            u = own[ix, :3]
            v = peers[:, :3].mean(axis=0)
            packs["COMPOSITION"]["u"][pos] = u
            packs["COMPOSITION"]["v"][pos] = v
            packs["SIGN_BLIND"]["u"][pos] = own[ix, [0, 1, 3]]
            packs["SIGN_BLIND"]["v"][pos] = peers[:, [0, 1, 3]].mean(axis=0)
            levels = np.quantile(peers[:, 4], [0.25, 0.5, 0.75], method="linear")
            packs["PEER_RV"]["u"][pos] = u
            packs["PEER_RV"]["v"][pos] = [levels[1], levels[2] - levels[0], peers[:, 5].mean()]
    return dict(q=q, **packs)


def us_phi(pack, state):
    values = []
    for key in ("u", "v"):
        x = np.asarray(pack[key], dtype=np.float64)
        mean, std = np.asarray(state[key + "_mean"]), np.asarray(state[key + "_std"])
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or mean.shape != (3,)
            or std.shape != (3,)
            or not np.isfinite(x).all()
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("finite frozen TRAIN moments")
        values.append(np.tanh((x - mean) / std))
    u, v = values
    return np.column_stack((u, v, (u[:, :, None] * v[:, None, :]).reshape(len(u), 9)))


def us_fit_moments(pack, q, assets, *, role):
    if role != "TRAIN":
        raise PermissionError("preprocessing fits on TRAIN only")
    w = clock_asset_weights(assets) * np.asarray(q, dtype=bool)
    if w.sum() <= 0:
        raise ValueError("no eligible input; keep M2 without a successful fit")
    w /= w.sum()
    state = dict(fit_role="TRAIN", full_support_rows=len(w), eligible_rows=int(np.sum(q)))
    for key in ("u", "v"):
        x = np.asarray(pack[key])
        mean = w @ x
        std = np.sqrt(w @ ((x - mean) ** 2))
        state[key + "_mean"] = mean.tolist()
        state[key + "_std"] = np.where(std < 1e-12, 1.0, std).tolist()
    state["phi_mean"] = (w @ us_phi(pack, state)).tolist()
    return state


def us_design(raw, arm, state=None):
    q = np.asarray(raw["q"], dtype=bool)
    if arm == "LEVEL":
        return q.astype(np.float64)[:, None]
    if arm not in US_RISK_ARMS or state is None or state.get("fit_role") != "TRAIN":
        raise ValueError("fixed arm and TRAIN state required")
    f = (us_phi(raw[arm], state) - np.asarray(state["phi_mean"])) / 2
    f[~q] = 0.0
    if not np.isfinite(f).all() or np.max(abs(f)) > 1 + 2e-15:
        raise ValueError("bounded finite design")
    return f


def us_check_domain(anchor, target=None):
    m = np.asarray(anchor, dtype=np.float64)
    if (
        not np.isfinite(m).all()
        or m.min() - US_RISK_RADIUS < np.log(1e-12)
        or m.max() + US_RISK_RADIUS > 50
    ):
        raise ValueError("entire feasible prediction domain must avoid clipping")
    if target is not None:
        y = np.asarray(target)
        if not np.isfinite(y).all() or y.min() < np.log(1e-12) or y.max() > 50:
            raise ValueError("official true-log domain")


def us_predict(anchor, features, theta):
    m, f, b = (np.asarray(x, dtype=np.float64) for x in (anchor, features, theta))
    us_check_domain(m)
    if (
        f.ndim != 2
        or f.shape != (len(m), len(b))
        or not np.isfinite(f).all()
        or abs(f).max() > 1 + 2e-15
        or not np.isfinite(b).all()
        or math.fsum(abs(float(x)) for x in b) > US_RISK_RADIUS
    ):
        raise ValueError("feasible bounded prediction state")
    return m + f @ b


def us_problem(features, anchor, target, assets, arm, *, scope, event=None):
    us_check_domain(anchor, target)
    # Existing Readout uses .01*penalty: .1 gives the specified .001 ridge.
    return ClockReadout(
        features,
        anchor,
        target,
        clock_asset_weights(assets),
        np.zeros(1) if arm == "LEVEL" else np.full(15, 0.1),
        scope=scope,
        event=event,
    )


def us_fit(p, *, financial_approved=False):
    """Standard auxiliary-variable L1 SLSQP; reuse existing gap algebra."""
    if p.scope == "FINANCIAL" and not financial_approved:
        raise PermissionError("explicit full financial budget approval required")
    if p.event:
        p.event("readout_solves", 1)
    k = len(p.penalty)
    eye = np.eye(k)
    if k == 1:
        # LEVEL is a scalar convex problem; directly solve its monotone derivative.
        def derivative(x):
            return float(p.evaluate(np.array([x]))[1][0])

        low, high = derivative(-US_RISK_RADIUS), derivative(US_RISK_RADIUS)
        if low >= 0:
            b = np.array([-US_RISK_RADIUS])
            iterations = 0
        elif high <= 0:
            b = np.array([US_RISK_RADIUS])
            iterations = 0
        else:
            root, info = brentq(
                derivative,
                -US_RISK_RADIUS,
                US_RISK_RADIUS,
                xtol=1e-14,
                rtol=1e-14,
                maxiter=500,
                full_output=True,
            )
            if not info.converged:
                raise ArithmeticError("LEVEL scalar solver did not converge")
            b = np.array([root])
            iterations = int(info.iterations)
        if p.event:
            p.event("iterations", iterations)
        cert = p.gap(b, "l1")
        initial = p.evaluate(np.zeros(1))[0]
        if cert["gap_upper_estimate"] > 1e-7 or cert["objective"] > initial + 1e-10:
            raise ArithmeticError("scalar LEVEL numerical qualification: " + str(cert))
        return b, dict(
            iterations=iterations,
            calls=p.calls,
            certificate=cert,
            feasible_roundoff_repair=False,
            scope=p.scope,
            scipy_success=True,
            solver="brentq monotone derivative, endpoints checked",
        )
    matrix = np.vstack((np.c_[eye, -eye], np.c_[-eye, -eye], np.r_[np.zeros(k), np.ones(k)]))
    constraints = LinearConstraint(matrix, -np.inf, np.r_[np.zeros(2 * k), US_RISK_RADIUS])

    def joint(x):
        f, g, _ = p.evaluate(x[:k])
        return f, np.r_[g, np.zeros(k)]

    def iteration(_):
        if p.event:
            p.event("iterations", 1)

    result = minimize(
        joint,
        np.zeros(2 * k),
        jac=True,
        method="SLSQP",
        bounds=Bounds(
            np.r_[np.full(k, -US_RISK_RADIUS), np.zeros(k)], np.full(2 * k, US_RISK_RADIUS)
        ),
        constraints=constraints,
        callback=iteration,
        options=dict(maxiter=500, ftol=1e-14),
    )
    b = result.x[:k].copy()
    size = math.fsum(abs(float(x)) for x in b)
    if not result.success or size > US_RISK_RADIUS + 1e-9:
        raise ArithmeticError(
            str(dict(message=str(result.message), theta=b.tolist(), calls=p.calls))
        )
    repaired = size > np.nextafter(US_RISK_RADIUS, 0.0)
    if repaired:
        b *= np.nextafter(np.nextafter(US_RISK_RADIUS, 0.0) / size, 0.0)
    cert = p.gap(b, "l1")
    initial = p.evaluate(np.zeros(k))[0]
    if cert["gap_upper_estimate"] > 1e-7 or cert["objective"] > initial + 1e-10:
        raise ArithmeticError("standard readout numerical qualification: " + str(cert))
    return b, dict(
        iterations=int(result.nit),
        calls=p.calls,
        certificate=cert,
        feasible_roundoff_repair=bool(repaired),
        scope=p.scope,
        scipy_success=bool(result.success),
    )


def us_adjustment(store, names, ix, dates, horizon, state):
    """Compute US risk and relative log-RV adjustments on the complete US40 panel."""
    if len(names) != 40 or min(ix) < 95:
        raise ValueError("US40 and 96 observed dates required")
    current, lagged, log_rv = [], [], []
    for a in names:
        series = store[a]
        ds = series["date"].astype("datetime64[D]")
        age = (ds[ix] - ds[ix - 1]).astype(int)
        if not np.array_equal(ds[ix], dates) or min(age) < 1 or max(age) > 7:
            raise ValueError("US panel calendar differs from the registered input")
        values = series["values"][: max(ix) + 1]
        raw, ok = us_rolling(values)
        if not (ok[ix] & ok[ix - 1]).all():
            raise ValueError("Incomplete US risk panel")
        current.append(raw[ix, :3])
        lagged.append(raw[ix - 1, :3])
        log_rv.append(values[:, -1])
    lag = np.stack(lagged, axis=1)
    peers = np.stack([np.delete(lag, j, axis=1).mean(axis=1) for j in range(40)], axis=1)
    own = np.stack(current, axis=1) if horizon == "H22_POINT" else lag
    pack = dict(u=own.reshape(-1, 3), v=peers.reshape(-1, 3))
    features = us_design(
        dict(COMPOSITION=pack, q=np.ones(len(ix) * 40, bool)), "COMPOSITION", state["moments"]
    ).reshape(len(ix), 40, 15)
    if horizon != "H22_POINT":
        features -= features.mean(axis=1, keepdims=True)

    x = np.column_stack(log_rv)
    # Exclude the origin from both terms. The reference mean covers t-95,...,t-2.
    gap = x[ix - 1] - x[ix[:, None] + np.arange(-95, -1)].mean(axis=1)
    gap -= gap.mean(axis=1, keepdims=True)
    risk_term = features.reshape(-1, 15) @ np.asarray(state["beta"])
    return risk_term.reshape(len(ix), 40).T.ravel(), state["reversion"] * gap.T.ravel()


# Chinese index readout and the CLOCK7 coordinates
# ------------------------------------------------
# Center or scale the observed intraday allocation features on their eligible panel.


CLOCK_RADIUS = qualified.RADIUS
CLOCK_ARMS = ("LEVEL", "ASSET_LEVEL20", "DAILY7", "TOD7", "PERM7", "CLOCK7")
CLOCK_SLSQP_FTOL = 1e-14
CLOCK_FIT_ATTEMPTS = []
CLOCK_OBJECTIVE_CALLS = {"ARTIFICIAL": 0, "FINANCIAL": 0}


class ClockReadout(qualified.ArtificialReadout):
    """Reuse qualified gap/error algebra, not its artificial execution identity."""

    def __init__(self, design, anchor, target, weights, penalty, *, scope, event=None):
        if scope not in ("ARTIFICIAL", "FINANCIAL"):
            raise ValueError("explicit problem scope")
        self.scope = scope
        self.event = event
        self.calls = 0
        self.d, self.m, self.y, self.w, self.penalty = [
            np.asarray(v, dtype=np.float64) for v in (design, anchor, target, weights, penalty)
        ]
        n, k = self.d.shape
        if (
            self.m.shape != (n,)
            or self.y.shape != (n,)
            or self.w.shape != (n,)
            or self.penalty.shape != (k,)
        ):
            raise ValueError("readout shapes")
        if not all(np.isfinite(v).all() for v in (self.d, self.m, self.y, self.w, self.penalty)):
            raise ValueError("finite readout arrays")
        if (self.w <= 0).any() or abs(self.w.sum() - 1) > 1e-12 or (self.penalty < 0).any():
            raise ValueError("weights/penalty")
        e = self.y - self.m
        self.sM = float(np.sum(self.w * e * e))
        self.sQ = float(np.sum(self.w * (np.expm1(e) - e)))
        if min(self.sM, self.sQ) <= 0 or not np.isfinite([self.sM, self.sQ]).all():
            raise ValueError("positive TRAIN scales")

    def evaluate(self, beta):
        if self.calls >= 6002:
            raise RuntimeError("per-readout objective cap")
        if self.event:
            self.event("objective_calls", 1)
        CLOCK_OBJECTIVE_CALLS[self.scope] += 1
        if self.scope == "ARTIFICIAL" and CLOCK_OBJECTIVE_CALLS[self.scope] > 100000:
            raise RuntimeError("artificial objective budget")
        self.calls += 1
        b = np.asarray(beta, dtype=np.float64)
        z = self.m + self.d @ b
        e = z - self.y
        v = np.exp(-e)
        f = (
            0.5 * np.sum(self.w * e * e) / self.sM
            + 0.5 * np.sum(self.w * (np.expm1(-e) + e)) / self.sQ
            + 0.01 * np.sum(self.penalty * b * b)
        )
        h = e / self.sM + 0.5 * (1 - v) / self.sQ
        g = self.d.T @ (self.w * h) + 0.02 * self.penalty * b
        H = self.d.T @ ((self.w * (1 / self.sM + 0.5 * v / self.sQ))[:, None] * self.d) + np.diag(
            0.02 * self.penalty
        )
        if not np.isfinite(f) or not np.isfinite(g).all() or not np.isfinite(H).all():
            raise ArithmeticError("nonfinite readout objective")
        return float(f), g, H


def clock_fit(problem, geometry="l1", *, financial_approved=False):
    if problem.scope == "FINANCIAL" and not financial_approved:
        raise PermissionError("full-run approval required before financial fitting")
    if problem.event:
        problem.event("readout_solves", 1)
    k = len(problem.penalty)
    constraints = ()
    attempt = dict(scope=problem.scope, geometry=geometry, dimension=k, status="STARTED")
    CLOCK_FIT_ATTEMPTS.append(attempt)
    if geometry == "l1":
        if k > 7:
            raise ValueError("L1 dimension")
        constraints = (
            LinearConstraint(
                np.asarray(list(itertools.product((-1.0, 1.0), repeat=k))), -np.inf, CLOCK_RADIUS
            ),
        )
    elif geometry != "box":
        raise ValueError("readout geometry")

    def fg(b):
        f, g, _ = problem.evaluate(b)
        return f, g

    def iteration(_):
        if problem.event:
            problem.event("iterations", 1)

    initial = np.zeros(k)
    result = minimize(
        fg,
        initial,
        jac=True,
        method="SLSQP",
        bounds=Bounds(-CLOCK_RADIUS, CLOCK_RADIUS),
        constraints=constraints,
        options=dict(maxiter=500, ftol=CLOCK_SLSQP_FTOL),
        callback=iteration,
    )
    b = np.asarray(result.x, dtype=np.float64)
    attempt.update(
        scipy_success=bool(result.success),
        message=str(result.message),
        beta=b.tolist(),
        calls=problem.calls,
    )
    violation = (
        math.fsum(abs(float(v)) for v in b) - CLOCK_RADIUS
        if geometry == "l1"
        else float(np.max(abs(b))) - CLOCK_RADIUS
    )
    if not result.success or violation > 1e-9:
        raise ArithmeticError(f"readout solve stopped: {result.message}; violation={violation}")
    safe = np.nextafter(CLOCK_RADIUS, 0.0)
    repair = False
    if geometry == "l1" and math.fsum(abs(float(v)) for v in b) > safe:
        b *= np.nextafter(safe / math.fsum(abs(float(v)) for v in b), 0.0)
        repair = True
    elif geometry == "box" and (abs(b) > safe).any():
        b = np.clip(b, -safe, safe)
        repair = True
    certificate = problem.gap(b, geometry)
    f0 = problem.evaluate(initial)[0]
    attempt.update(certificate=certificate, calls=problem.calls)
    if certificate["gap_upper_estimate"] > 1e-7 or certificate["objective"] > f0 + 1e-10:
        raise ArithmeticError("readout certificate failed: " + str(certificate))
    attempt["status"] = "PASS"
    return b, dict(
        scope=problem.scope,
        geometry=geometry,
        iterations=int(result.nit),
        calls=problem.calls,
        feasible_repair=repair,
        certificate=certificate,
        scipy_success=bool(result.success),
    )


def clock_asset_weights(assets):
    a = np.asarray(assets)
    names = sorted(set(a))
    counts = {v: int(np.sum(a == v)) for v in names}
    return np.asarray([1 / (len(names) * counts[v]) for v in a])


def clock_design(pack, arm, names):
    q = np.asarray(pack["q"], dtype=float)
    if arm == "LEVEL":
        return q[:, None], np.zeros(1), "l1"
    if arm == "ASSET_LEVEL20":
        ids = np.asarray([names.index(str(a)) for a in pack["record"]["asset"]])
        return q[:, None] * np.eye(len(names))[ids], np.zeros(len(names)), "box"
    if arm not in CLOCK_ARMS:
        raise ValueError("unknown arm")
    x = np.asarray(pack[arm], dtype=float)
    if x.shape != (len(q), 6) or not np.isfinite(x).all() or np.max(abs(x)) > 1 + 2e-15:
        raise ValueError("bounded six-feature design")
    return q[:, None] * np.column_stack((np.ones(len(q)), x)), np.r_[0.0, np.ones(6)], "l1"


def clock_predict(pack, anchor, arm, beta, names):
    d, _, geometry = clock_design(pack, arm, names)
    b = np.asarray(beta, dtype=float)
    m = np.asarray(anchor, dtype=float)
    if (
        b.shape != (d.shape[1],)
        or m.shape != (len(d),)
        or not np.isfinite(m).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("prediction shape/finite")
    if (geometry == "l1" and math.fsum(abs(float(v)) for v in b) > CLOCK_RADIUS) or (
        geometry == "box" and (abs(b) > CLOCK_RADIUS).any()
    ):
        raise ValueError("infeasible prediction state")
    return m + d @ b


def centered_clock(values, eligible):
    """Return the six centered coordinates for each eligible index and date."""
    mask = eligible[:, :, None]
    mean = (values * mask).sum(axis=0) / np.maximum(1, mask.sum(axis=0))
    centered = (values - mean) * mask
    scale = np.maximum(1.0, np.abs(centered).max(axis=(0, 2), keepdims=True))
    return centered / scale


# Chinese index readout and the US level features
# -----------------------------------------------
# Restore the level readouts and apply their selected coefficients to eligible features.


CHINA_LEVEL_ARMS = ("LEVEL_INNOVATION", "LOCAL_LEVEL_CONTROL", "US_LEVEL_ONLY")
CHINA_LEVEL_DIMENSIONS = dict(LEVEL_INNOVATION=4, LOCAL_LEVEL_CONTROL=4, US_LEVEL_ONLY=1)
CHINA_LEVEL_SCHEMA = "msde_china_us_level_v1"
CHINA_H5_ARMS = ("STATIC1", "LEVEL_ONLY1", "MAIN4")
CHINA_H5_SCHEMA = "msde_china_h5_us_level_v1"
CHINA_H5_HORIZON = "H5_POINT"


def make_china_us_features(keys, china, us):
    from internal.scripts.msde_china_us_level import LevelBatch, pool_level

    features = china_harx.make_features(keys, china, us)
    cache = {}
    rows = []
    for k in keys:
        if k["origin"] not in cache:
            cache[k["origin"]] = pool_level(us, k["origin"])
        rows.append(cache[k["origin"]])
    level = np.array([r[0] for r in rows], np.float64)
    mask = np.array([r[1] for r in rows], bool)
    if not np.array_equal(mask, features.masks["us"]):
        raise ValueError("new level must use exactly old US eligibility")
    return LevelBatch(
        features,
        level,
        mask,
        np.array([r[2] for r in rows], np.int64),
        np.array([r[3] for r in rows]),
    )


class LevelReadout:
    def __init__(self, arm, coordinates):
        if arm not in CHINA_LEVEL_ARMS:
            raise ValueError("fixed three arms only")
        self.arm, self.coordinates = arm, coordinates
        self.theta = self.info = None
        self._fit_started = False

    def fit(
        self,
        batch,
        target,
        base,
        scales,
        fast_theta,
        *,
        event=lambda *a: None,
        trace=lambda item: None,
        max_newton=china_harx.MAX_NEWTON,
        max_evaluations=china_harx.MAX_EVALUATIONS,
    ):
        if self._fit_started:
            raise RuntimeError("no refit or automatic retry")
        self._fit_started = True
        event("joint_fits", 1)
        d = self.coordinates.matrix(batch, self.arm)
        y, z0 = china_harx._finite(target), china_harx._finite(base)
        w = china_harx.asset_weights(batch.features.asset, self.coordinates.old.names)
        fast = china_harx._finite(fast_theta)
        if fast.shape != (3,) or y.shape != w.shape or z0.shape != w.shape:
            raise ValueError("TRAIN target/base/initial shape")
        if np.any((y < china_harx.LOG_EPS) | (y > 50.0)) or np.any(
            (z0 < china_harx.LOG_EPS) | (z0 > 50.0)
        ):
            raise ValueError("natural log domain")
        if len(scales) != 2 or not np.isfinite(scales).all() or min(scales) <= 1e-8:
            raise ValueError("fixed old TRAIN scales")
        theta = np.zeros(1) if self.arm == "US_LEVEL_ONLY" else np.r_[fast, 0.0]
        initial = theta.copy()
        evaluations = updates = rejects = 0
        history = []

        def evaluate(value):
            nonlocal evaluations
            if evaluations >= max_evaluations:
                raise RuntimeError("joint evaluation cap")
            event("joint_evaluations", 1)
            evaluations += 1
            try:
                return china_us_offset.offset_objective(value, d, y, z0, w, scales)
            except FloatingPointError:
                return None

        current = evaluate(theta)
        if current is None:
            raise FloatingPointError("nonfinite initial objective")
        initial_objective = current[0]
        while True:
            f, g, h = current
            gap = float(g @ g / (2 * china_harx.RIDGE))
            item = dict(
                iteration=updates,
                objective=f,
                gradient_norm=float(np.linalg.norm(g)),
                gap_bound=gap,
                evaluations=evaluations,
                rejected_trials=rejects,
            )
            history.append(item)
            trace(item)
            if gap <= china_harx.GAP_TOL:
                current = evaluate(theta)
                if (
                    current is None
                    or current[1] @ current[1] / (2 * china_harx.RIDGE) > china_harx.GAP_TOL
                ):
                    raise RuntimeError("final certificate failed")
                break
            if updates >= max_newton:
                raise RuntimeError("Newton update cap")
            step = cho_solve(
                cho_factor(h, lower=True, check_finite=False), -g, check_finite=False
            )
            slope = float(g @ step)
            if not np.isfinite(slope) or slope >= 0:
                raise RuntimeError("invalid Newton descent")
            rate = 1.0
            for _ in range(40):
                trial_theta = theta + rate * step
                trial = evaluate(trial_theta)
                if trial is not None and trial[0] <= f + 1e-4 * rate * slope:
                    event("Newton_iterations", 1)
                    updates += 1
                    theta, current = trial_theta, trial
                    break
                rejects += 1
                rate *= 0.5
            else:
                raise RuntimeError("Armijo line search failed")
        prediction = z0 + d @ theta
        if np.any((prediction < china_harx.LOG_EPS) | (prediction > 50.0)):
            raise RuntimeError("NUMERICAL_DOMAIN_FAILURE")
        f, g, _ = current
        self.theta = theta
        self.info = dict(
            objective=f,
            initial_objective=initial_objective,
            initial_theta=initial.tolist(),
            gradient=g.tolist(),
            gap_bound=float(g @ g / (2 * china_harx.RIDGE)),
            numeric_lower_bound=float(f - g @ g / (2 * china_harx.RIDGE)),
            scales=list(scales),
            TRAIN_prediction_min=float(prediction.min()),
            TRAIN_prediction_max=float(prediction.max()),
            joint_evaluations=evaluations,
            Newton_iterations=updates,
            rejected_trials=rejects,
            history=history,
            parameter_count=len(theta),
            fixed_base_coefficient=1.0,
            original_parameters_updated=False,
        )
        return self

    def predict(self, batch, base):
        if self.theta is None:
            raise RuntimeError("unfitted readout")
        z = china_harx._finite(base)
        if z.shape != batch.features.asset.shape:
            raise ValueError("base prediction shape")
        return china_harx._finite(z + self.coordinates.matrix(batch, self.arm) @ self.theta)

    def state(self):
        return dict(
            schema=CHINA_LEVEL_SCHEMA,
            arm=self.arm,
            coordinates=self.coordinates.record(),
            theta=china_harx._finite(self.theta).tolist(),
            diagnostics=dict(self.info, schema=CHINA_LEVEL_SCHEMA, arm=self.arm),
        )

    @classmethod
    def restore(cls, state):
        if state["schema"] != CHINA_LEVEL_SCHEMA:
            raise ValueError("state schema")
        from internal.scripts.msde_china_us_level import Coordinates

        obj = cls(state["arm"], Coordinates.restore(state["coordinates"]))
        obj.theta, obj.info = china_harx._finite(state["theta"]), state["diagnostics"]
        if obj.theta.shape != (CHINA_LEVEL_DIMENSIONS[obj.arm],):
            raise ValueError("state coefficient shape")
        obj._fit_started = True
        return obj


class H5Readout:
    def __init__(self, arm, coordinates, seed):
        if arm not in CHINA_H5_ARMS or isinstance(seed, bool) or seed not in (2026, 2027, 2028):
            raise ValueError("H5 registered arm/seed")
        self.arm, self.coordinates, self.seed, self.model = arm, coordinates, seed, None

    def fit(self, batch, target, base, scales, *, event=lambda *a: None, trace=lambda x: None):
        if self.model is not None:
            raise RuntimeError("no refit or automatic retry")
        if self.arm == "STATIC1":
            self.model = china_us_offset.AnchoredUS("LEVEL", self.coordinates.old)
            self.model.fit(batch.features, target, base, scales, event=event, trace=trace)
        else:
            self.model = LevelReadout(
                "LEVEL_INNOVATION" if self.arm == "MAIN4" else "US_LEVEL_ONLY", self.coordinates
            )
            self.model.fit(batch, target, base, scales, np.zeros(3), event=event, trace=trace)
        return self

    def predict(self, batch, base):
        if self.model is None:
            raise RuntimeError("unfitted H5 head")
        z = self.model.predict(batch.features if self.arm == "STATIC1" else batch, base)
        if np.any((z < china_harx.LOG_EPS) | (z > 50.0)):
            raise ValueError("unclipped natural-log prediction domain")
        return z

    def state(self):
        return dict(
            schema=CHINA_H5_SCHEMA,
            horizon=CHINA_H5_HORIZON,
            seed=self.seed,
            arm=self.arm,
            fit_role="TRAIN",
            level_coordinates=self.coordinates.record(),
            readout=self.model.state(),
        )

    @classmethod
    def restore(cls, state):
        if (
            state["schema"] != CHINA_H5_SCHEMA
            or state["horizon"] != CHINA_H5_HORIZON
            or state["fit_role"] != "TRAIN"
        ):
            raise ValueError("H5 state identity")
        arm = state["arm"]
        inner = state["readout"]
        if arm not in CHINA_H5_ARMS:
            raise ValueError("H5 fixed arms")
        if arm == "STATIC1":
            if inner["arm"] != "LEVEL":
                raise ValueError("static inner identity")
            model = china_us_offset.AnchoredUS.restore(inner)
            # The full level coordinates are recorded separately for runtime features.
            from internal.scripts.msde_china_us_level import Coordinates

            coord = Coordinates.restore(state["level_coordinates"])
        else:
            expected = "LEVEL_INNOVATION" if arm == "MAIN4" else "US_LEVEL_ONLY"
            if inner["arm"] != expected:
                raise ValueError("inner arm identity")
            model = LevelReadout.restore(inner)
            coord = model.coordinates
        obj = cls(arm, coord, state["seed"])
        obj.model = model
        return obj


# Equity expert fusion and market-specific adjustments
# ----------------------------------------------------
# Construct the HC--BO base forecast before applying the corresponding market readout.


US = "us_equity_volare"
CN = "china_index"


def blend_clock_readout(baseline, endpoint, alpha):
    """Inference has no labels or future-derived inputs."""
    m, p = np.asarray(baseline, dtype=float), np.asarray(endpoint, dtype=float)
    if m.ndim != 1 or p.shape != m.shape or not np.isfinite([alpha]).all() or not 0 <= alpha <= 1:
        raise ValueError("finite aligned endpoints and alpha in[0,1] required")
    if not np.isfinite(m).all() or not np.isfinite(p).all():
        raise ValueError("nonfinite endpoint")
    return m + float(alpha) * (p - m)


class EquityReadout:
    """Load fixed experts lazily and expand partial queries to their same-date panels."""

    def _china_pack(self, rec):
        from internal.scripts.msde_vol_entry import FrozenMarkets

        return FrozenMarkets._china_pack(self, rec)

    def _us_store(self):
        from internal.scripts.msde_vol_entry import FrozenMarkets

        return FrozenMarkets._us_store(self)

    def __init__(self, model, market, binding):
        from internal.scripts.fixed65_models import DeepAdapter
        from internal.scripts.formal65_repaired_runtime_compat import (
            require_effective_normalization,
        )

        self.root, self.plan, self.config = model.root, model.plan, model.index
        self.horizon, self.seed, self.market = model.horizon, model.seed, market
        self.names = sorted(a for a, m in self.config["asset_markets"].items() if m == market)
        self.bundle = LazyBundle(self.plan, self.horizon, binding["cohort"], self.names)
        self.weights = binding["weights"]
        self.state = binding["readout"]
        self.feature_packs = {}
        self.us_observations = None
        self.ne = DeepAdapter(self.bundle, "c0", self.seed, "cpu")
        self.dle = DeepAdapter(self.bundle, "dle", self.seed, "cpu")
        for k, expert in [("NE", self.ne), ("DLE", self.dle)]:
            expert.restore_state(checked(binding[k], self.root).read_bytes())
        require_effective_normalization(self.ne.stats, self.dle.stats)
        attach_dle(self.dle, model.experts.decomposition)
        self.cal = read(checked(binding["HC_calibration_and_SHIFT"], self.root))
        self.bo = read(checked(binding["BO"], self.root))
        if self.cal["seed"] != self.seed or self.horizon + "/" + market not in self.cal["shifts"]:
            raise ValueError("Unmatched HC calibration")

    def base(self, q, ix):
        ne_parts = []

        def hc(rows):
            scale = [self.ne.stats[r["asset"]]["target_std"] for r in rows]
            ne_parts.append(np.asarray(self.ne.predict(rows)))
            return hc_prediction(
                self.cal,
                self.horizon,
                [self.market] * len(rows),
                ne_parts[-1],
                self.dle.predict(rows),
                scale,
            )

        # Preserve the batch ordering used to produce the frozen US H5 forecasts.
        step = 128 if (self.market, self.horizon) == (US, "H5_POINT") else len(q)
        hc_values = np.concatenate([hc(q[i : i + step]) for i in range(0, len(q), step)])
        histories = {a: self.bundle.batch(a, ix)[:, :, 14].astype(np.float64) for a in self.names}
        if self.horizon == "H22_POINT":
            features = bo_h22_features(self.bo, histories, expected_epoch=19)
            gamma = np.asarray(self.bo["gamma"][self.bo["market_names"].index(self.market)])
            coef = dict(zip(self.bo["assets"], self.bo["coefficients"]))
            values = {a: x[:, :4] @ coef[a] + x[:, 4:] @ gamma for a, x in features.items()}
        else:
            values = bo_predict(self.bo, histories)
        bo = np.concatenate([values[a] for a in self.names])
        wb, wh = self.weights
        if self.horizon == "H22_POINT":
            anchor = bo + wh * (hc_values - bo)
        else:
            anchor = wb * bo + wh * hc_values
        return anchor, np.concatenate(ne_parts), hc_values, bo

    def china(self, rec, anchor):
        state = self.state
        pack = self._china_pack(rec)
        if self.horizon == "H1":
            coords = centered_clock(pack["CLOCK7"].reshape(20, -1, 6), pack["q"].reshape(20, -1))
            return anchor + (coords.reshape(-1, 6) @ state["beta"]) * state["alpha"]
        endpoint = clock_predict(pack, anchor, "CLOCK7", state["beta"], state["names"])
        pred = blend_clock_readout(anchor, endpoint, state["alpha"])
        from internal.scripts.msde_china_us_harx_run import observations

        cn, us = observations(self.plan["horizons"][self.horizon], str(max(rec["origin"])))
        keys = [
            dict(asset=str(a), origin=str(t), row_index=int(i))
            for a, t, i in zip(rec["asset"], rec["origin"], rec["row_index"])
        ]
        aligned = make_china_us_features(keys, cn, us)
        cls = H5Readout if self.horizon == "H5_POINT" else LevelReadout
        return cls.restore(state["observed_readout"]).predict(aligned, pred)

    def predict(self, queries, *, return_experts=False):
        ix = np.asarray(sorted({q["row_index"] for q in queries}), dtype=int)
        full = [dict(asset=a, row_index=int(i)) for a in self.names for i in ix]
        keys = [self.bundle.assets[q["asset"]].keys[q["row_index"]] for q in full]
        rec = {
            k: np.array([getattr(r, k) for r in keys])
            for k in ("asset", "origin", "target_date", "row_index")
        }
        origins = rec["origin"].reshape(len(self.names), -1)
        if not (origins == origins[:1]).all():
            raise ValueError("Unaligned panel dates")
        anchor, ne, hc, bo = self.base(full, ix)
        if self.market == US:
            composition, reversion = us_adjustment(
                self._us_store(),
                self.names,
                ix,
                origins[0].astype("datetime64[D]"),
                self.horizon,
                self.state,
            )
            pred = anchor + composition - reversion
        else:
            pred = self.china(rec, anchor)
        if not np.isfinite(pred).all() or pred.shape != (len(full),):
            raise ValueError("Invalid market output")
        if return_experts:
            if full != queries:
                raise ValueError("Expert diagnostics require a full sorted market panel")
            return pred, ne, hc, bo, anchor
        lookup = {(q["asset"], q["row_index"]): v for q, v in zip(full, pred)}
        return [lookup[q["asset"], q["row_index"]] for q in queries]


# Cryptocurrency experts and contextual forecast
# ----------------------------------------------
# Extract aligned expert predictions and retain the base forecast for the final readout.


def read_crypto_state(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked_crypto_state(root, entry):
    p = (root / entry["path"]).resolve()
    if (
        not p.is_relative_to(root)
        or hashlib.sha256(p.read_bytes()).hexdigest() != entry["sha256"]
    ):
        raise ValueError("frozen source identity changed: " + entry["path"])
    return p


class FrozenCryptoExperts:
    def __init__(
        self, root, spec, plan, qualification, *, event=None, allowed_roles=("TRAIN", "VAL")
    ):
        import torch
        from internal.scripts.fixed65_models import DeepAdapter
        from internal.scripts.formal65_repaired_runtime_compat import (
            require_effective_normalization,
        )
        from internal.scripts.msde_crypto_signed_joint_runtime import restore

        self.root = Path(root).resolve()
        self.spec, self.h, self.seed = spec, spec["horizon"], spec["seed"]
        self.allowed_roles = tuple(allowed_roles)
        if self.h not in HS or isinstance(self.seed, bool) or self.seed not in SEEDS:
            raise ValueError("explicit H/seed source binding")
        if not self.allowed_roles or not set(self.allowed_roles).issubset({"TRAIN", "VAL"}):
            raise PermissionError(
                "engineering adapter permits only TRAIN/VAL; formal TEST needs a separate sealed runner"
            )
        co = next(
            c
            for c in plan["horizons"][self.h]["cohorts"]
            if c["cohort_id"] == spec["crypto_owner"]
        )
        if set(co["evaluation_assets"]) != set(ASSETS):
            raise ValueError("canonical Crypto5 owner required")
        self.event = event or (lambda *_: None)
        self.bundle = LazyBundle(plan, self.h, spec["crypto_owner"], ASSETS)
        self.decomposition = SharedTemporalDecomposition()
        paths = {name: checked_crypto_state(self.root, e) for name, e in spec["cores"].items()}
        pair = spec["cores"]["c0"]["sha256"] + "/" + spec["cores"]["dle"]["sha256"]
        if pair not in qualification:
            raise ValueError("C0/DLE pair lacks original normalization qualification")
        with torch.random.fork_rng(devices=[]):
            self.c0 = DeepAdapter(self.bundle, "c0", self.seed, "cpu")
            self.dle = DeepAdapter(self.bundle, "dle", self.seed, "cpu")
            self.c0.restore_state(paths["c0"].read_bytes())
            self.dle.restore_state(paths["dle"].read_bytes())
            self.private, record = restore(
                checked_crypto_state(self.root, spec["private"]).read_bytes(), "cpu"
            )
        require_effective_normalization(self.c0.stats, self.dle.stats)
        attach_dle(self.dle, self.decomposition)
        attach_crypto(self.private, self.decomposition)
        self.private.eval()
        if (record["seed"], record["arm"], tuple(record["assets"])) != (
            self.seed,
            "POS_NEG",
            ASSETS,
        ):
            raise ValueError("matched private state identity")
        self.train_scales = finite(record["train_scales"])
        if self.train_scales.shape != (2,) or min(self.train_scales) <= 0:
            raise ValueError("original persistence TRAIN scales")
        self.cal = read_crypto_state(checked_crypto_state(self.root, spec["calibration"]))
        self.bounded = read_crypto_state(checked_crypto_state(self.root, spec["bounded"]))
        self.mix = read_crypto_state(checked_crypto_state(self.root, spec["M2"]))
        self.head = read_crypto_state(checked_crypto_state(self.root, spec["context_head"]))
        if self.cal["seed"] != self.seed or self.h + "/binance_spot" not in self.cal["shifts"]:
            raise ValueError("original Crypto HC calibration")
        if (self.head["horizon"], self.head["seed"], self.head["fit_role"]) != (
            self.h,
            self.seed,
            "TRAIN",
        ):
            raise ValueError("context H/seed/TRAIN identity")
        if (
            self.head["source_c0_sha256"] != spec["cores"]["c0"]["sha256"]
            or self.head["source_private_sha256"] != spec["private"]["sha256"]
        ):
            raise ValueError("point/context consumers must use the same matched C0")
        if not set(ASSETS).issubset(self.bounded["assets"]) or self.mix["expert_names"] != [
            "BOUNDED",
            "HC",
        ]:
            raise ValueError("original public expert identities")
        if self.h == "H22_POINT":
            from internal.scripts.h22_joint_asset_error_adapter import check_frozen

            check_frozen(self.bounded)  # Preserve original epoch20 guard.
        self.weights = finite(self.mix["weights"]["binance_spot"])
        if (
            self.weights.shape != (2,)
            or min(self.weights) < 0
            or abs(self.weights.sum() - 1) > 1e-12
        ):
            raise ValueError("original M2 simplex")

    def enable_approved_test(self, output):
        from internal.scripts.msde_crypto_full_expert_run import (
            require_approval,
            verify_state_seal,
        )

        p = require_approval(Path(output), root=self.root)
        verify_state_seal(Path(output), p)
        key = self.h + "/seed" + str(self.seed)
        if p["tasks"].get(key) != self.spec:
            raise PermissionError("TEST authority belongs to a different source task")
        self.allowed_roles = ("TRAIN", "VAL", "TEST")

    def extract(self, queries, *, role):
        import torch
        from internal.scripts import h22_joint_asset_error_adapter as basis
        from internal.scripts import h22_m2_market_average_guard as mix
        from internal.scripts import msde_crypto_context_interaction as context

        if role not in self.allowed_roles:
            raise PermissionError("unapproved role; no final TEST in engineering")
        keys = [(q["asset"], int(q["row_index"])) for q in queries]
        if not keys or keys != sorted(set(keys)) or any(a not in ASSETS for a, _ in keys):
            raise ValueError("canonical unique Crypto queries required")
        for a, ix in keys:
            if ix not in self.bundle.assets[a].indices[role]:
                raise PermissionError("query is outside original " + role)
        raw = np.concatenate(
            [
                self.bundle.batch(a, [ix for name, ix in keys if name == a])
                for a in ASSETS
                if any(name == a for name, _ in keys)
            ]
        ).astype(np.float32)
        if not np.isfinite(raw).all():
            raise ValueError("complete expert inputs must be finite")
        ids = np.array([ASSETS.index(a) for a, _ in keys], np.int64)
        hq = []

        def capture(module, args):
            hq.append(args[0].detach().cpu().numpy().copy())
            self.event("c0_rows", len(args[0]))

        hook = self.c0.net.head.register_forward_pre_hook(capture)
        try:
            with torch.inference_mode():
                cp = finite(self.c0.predict(queries))
        finally:
            hook.remove()
        hq = np.concatenate(hq)
        if hq.shape != (len(keys), 33):
            raise ValueError("one matched C0 hidden/q0 record per query")
        with torch.inference_mode():
            dp = finite(self.dle.predict(queries))
        self.event("dle_rows", len(keys))
        hc = finite(
            hc_prediction(
                self.cal,
                self.h,
                ["binance_spot"] * len(keys),
                cp,
                dp,
                [self.c0.stats[a]["target_std"] for a, _ in keys],
            )
        )
        histories = {
            a: raw[ids == ai, :, 14].astype(np.float64)
            for ai, a in enumerate(ASSETS)
            if np.any(ids == ai)
        }
        if self.h == "H22_POINT":
            features = basis.frozen_features(self.bounded, histories)
            values = {
                a: x[:, :4]
                @ np.asarray(self.bounded["coefficients"][self.bounded["assets"].index(a)])
                + x[:, 4:]
                @ np.asarray(
                    self.bounded["gamma"][self.bounded["market_names"].index("binance_spot")]
                )
                for a, x in features.items()
            }
        else:
            values = bo_predict(self.bounded, histories)
        bp = finite(np.concatenate([values[a] for a in ASSETS if a in values]))
        public = (
            bp + self.weights[1] * (hc - bp)
            if self.h == "H22_POINT"
            else mix.predict(
                self.mix, dict(market=np.repeat("binance_spot", len(keys)), bounded=bp, hc=hc)
            )
        )
        seasonal, trend, base = [], [], []
        hooks = [
            self.private.net.seasonal.register_forward_hook(
                lambda m, a, v: seasonal.append(v.detach().cpu())
            ),
            self.private.net.trend.register_forward_hook(
                lambda m, a, v: trend.append(v.detach().cpu())
            ),
        ]
        try:
            with torch.inference_mode():
                for start in range(0, len(raw), 128):
                    x = torch.from_numpy(raw[start : start + 128])
                    aid = torch.from_numpy(ids[start : start + 128])
                    value, _ = self.private(x, aid)
                    base.append(value.detach().cpu())
                    self.event("private_rows", len(x))
        finally:
            for hook in hooks:
                hook.remove()
        scale = self.private.feature_std[torch.from_numpy(ids), 14].detach().cpu()
        components = np.column_stack(
            (
                (scale * torch.cat(seasonal)[:, 0, 0]).numpy().astype(np.float64),
                (scale * torch.cat(trend)[:, 0, 0]).numpy().astype(np.float64),
            )
        )
        packet = dict(
            asset_ids=ids,
            base=torch.cat(base).numpy().astype(np.float64),
            components=components,
            valid=np.ones(len(keys), bool),
            contexts={context.ARMS[0]: hq[:, :32].astype(np.float64)},
        )
        return dict(
            keys=keys,
            K=context.predict_head(self.head, packet),
            U=finite(public),
            c0=cp,
            dle=dp,
            hc=hc,
            bounded=bp,
            hq=hq,
            context_packet=packet,
        )

    def coupled_context_diagnostic(self, packet, weight, *, row=0):
        """One common h perturbed for both consumers; never fit to labels."""
        import copy
        import torch
        from internal.scripts import msde_crypto_context_interaction as context

        ai = int(packet["context_packet"]["asset_ids"][row])
        asset = ASSETS[ai]
        fs = self.head["features"]["statistics"][str(ai)]
        mean, sd = finite(fs["c_mean"]), finite(fs["c_std"])
        h = packet["hq"][row, :32].astype(np.float64)
        s = packet["context_packet"]["components"][row]
        u = np.tanh((s - finite(fs["component_mean"])) / finite(fs["component_std"]))
        theta = finite(self.head["theta"])
        gk = (
            (u[0] * theta[:32] + u[1] * theta[32:])
            * (1 - np.tanh((h - mean) / sd) ** 2)
            / (4 * sd)
        )
        with torch.enable_grad():
            inp = torch.tensor(packet["hq"][row : row + 1].copy(), requires_grad=True)
            value = self.c0.net.head(inp)
            gh = (
                torch.autograd.grad(value.sum(), inp)[0][0, :32]
                .detach()
                .numpy()
                .astype(np.float64)
            )
        self.event("point_head_rows", 1)
        gate = float(self.cal["gates"][self.h])
        public_factor = float(self.weights[1]) * (1 - gate) * self.c0.stats[asset]["target_std"]
        gu = public_factor * gh
        total = (1 - weight) * gk + weight * gu
        col = int(np.argmax(abs(total * sd)))
        probes = np.repeat(packet["hq"][row : row + 1], 3, axis=0)
        probes[1, col] += 0.125 * sd[col]
        probes[2, col] -= 0.125 * sd[col]
        with torch.inference_mode():
            norm = (
                self.c0.net.head(torch.from_numpy(probes)).numpy().reshape(-1).astype(np.float64)
            )
        self.event("point_head_rows", 3)
        private_values = []
        for q in probes:
            p = copy.deepcopy(packet["context_packet"])
            p = {
                k: (
                    {arm: v[row : row + 1].copy() for arm, v in x.items()}
                    if k == "contexts"
                    else x[row : row + 1].copy()
                )
                for k, x in p.items()
            }
            p["contexts"][context.ARMS[0]][0] = q[:32].astype(np.float64)
            private_values.append(float(context.predict_head(self.head, p)[0]))
        dk = np.asarray(private_values) - private_values[0]
        du = public_factor * (norm - norm[0])
        change = (1 - weight) * dk + weight * du
        bound = (
            128
            * np.finfo(np.float32).eps
            * abs(weight * public_factor)
            * max(1.0, float(abs(norm).max()))
        )
        bound += 128 * np.finfo(float).eps * max(1.0, float(abs(packet["K"][row])))
        return dict(
            coordinate=col,
            private_jacobian=gk.tolist(),
            public_jacobian=gu.tolist(),
            total_jacobian=total.tolist(),
            weighted_private_change=((1 - weight) * dk).tolist(),
            weighted_public_change=(weight * du).tolist(),
            total_change=change.tolist(),
            arithmetic_bound=bound,
            effective=bool(max(abs(change)) > bound),
            shared_input="same quantized hidden probes supplied to point head and context",
            lambda_value=float(weight),
            labels_used=False,
        )


# Cryptocurrency readout and bounded state correction
# ---------------------------------------------------
# Apply the frozen direction and amplitude to the base forecast using the BO states.


def crypto_bounded_basis(state, histories):
    from internal.scripts.msde_crypto_h1_joint_path import finite as basis_finite

    if state["arm"] != "BOUNDED_SCORE" or state["epoch"] <= 0:
        raise ValueError("trained BOUNDED_SCORE state required")
    raw = bo_features(histories)
    x = har_core.design(raw, state["reference"]["preprocessing"], False)
    result = {}
    for a, value in histories.items():
        stat = state["reference"]["preprocessing"]["statistics"][a]
        center, scale = float(stat["mean"][0]), float(stat["std"][0])
        if scale <= 0:
            raise ValueError("positive inherited asset scale")
        h = bo_encode((basis_finite(value) - center) / scale, state["parameters"], state["arm"])
        result[a] = np.column_stack((x[a], scale * h))
    return result


def crypto_reference_columns(packet, basis):
    """Same old45 for any subset; no target or preprocessing estimation."""
    from internal.scripts.msde_crypto_hc_state_finite import ASSETS, finite

    asset = np.asarray(packet["asset"])
    b = finite(basis)
    scale = finite(packet["asset_scale"])
    if b.shape != (len(asset), 6) or scale.shape != (len(asset),) or min(scale) <= 0:
        raise ValueError("original aligned basis6 and asset scales")
    if not set(asset).issubset(ASSETS):
        raise ValueError("original asset subset")
    per_har = np.column_stack([b[:, j] * (asset == a) for a in ASSETS for j in range(4)])
    delta = finite(packet["hc"]) - finite(packet["K"])
    per_state = np.column_stack([b[:, j] * (asset == a) for a in ASSETS for j in (4, 5)])
    interaction = np.column_stack([b[:, j] * b[:, t] for j in (1, 2, 3) for t in (4, 5)])
    quad = scale[:, None] * np.column_stack(
        [b[:, j] * b[:, t] for j in (1, 2, 3) for t in range(j, 4)]
    )
    return finite(np.column_stack((per_har, b[:, 4:6], delta, per_state, interaction, quad)))


def crypto_direction_values(packet, basis, preprocessor, direction):
    from internal.scripts.msde_crypto_hc_state_finite import ARMS, finite, screen

    if preprocessor["schema"] != screen.SCHEMA or direction["fit_role"] != "TRAIN_DIRECTION_ONLY":
        raise ValueError("frozen stage1 TRAIN states required")
    arm = direction["arm"]
    i = ARMS.index(arm)
    f = screen.raw_features(packet, basis, preprocessor["means"], preprocessor["stds"])[
        :, 2 * i : 2 * i + 2
    ]
    z = crypto_reference_columns(packet, basis) / finite(preprocessor["z_scale"])
    r = f - z @ finite(preprocessor["projection"])[:, 2 * i : 2 * i + 2]
    return finite(r @ finite(direction["unit_coefficients"]))


def crypto_state_predict(packet, basis, preprocessor, direction, state, *, event=None):
    from internal.scripts.msde_crypto_hc_state_finite import SCHEMA, finite, screen

    if (
        state["schema"] != SCHEMA
        or state["arm"] != direction["arm"]
        or state["fit_role"] != "TRAIN"
    ):
        raise ValueError("fixed amplitude identity")
    t = float(state["amplitude"])
    if not np.isfinite(t) or t < 0:
        raise ValueError("finite nonnegative TRAIN amplitude")
    k = finite(packet["K"])
    if t == 0:
        return k.copy()
    if event:
        event("direction_rows", len(k))
    p = finite(k + t * crypto_direction_values(packet, basis, preprocessor, direction))
    screen.old.domain(p)
    return p


class FrozenHCStateBranch:
    """Preserve original request order; compute unique canonical queries once."""

    def __init__(self, experts, pre, direction, amplitude, asset_scales, *, event=None):
        self.experts = experts
        self.pre, self.direction, self.amplitude = pre, direction, amplitude
        from internal.scripts.msde_crypto_hc_state_finite import ASSETS as crypto_assets

        self.asset_scales = dict(zip(crypto_assets, asset_scales))
        self.event = event or (lambda *_: None)

    def predict(self, inputs, *, role, return_experts=False):
        if not inputs:
            return []
        keys = [(q["asset"], q["row_index"]) for q in inputs]
        unique = sorted(set(keys))
        queries = [dict(asset=a, row_index=i) for a, i in unique]
        part = self.experts.extract(queries, role=role)
        if part["keys"] != unique:
            raise ValueError("source extraction order differs")
        asset = np.asarray([a for a, _ in unique])
        packet = dict(
            asset=asset,
            K=part["K"],
            hc=part["hc"],
            asset_scale=np.asarray([self.asset_scales[a] for a in asset]),
        )
        histories = {}
        from internal.scripts.msde_crypto_hc_state_finite import ASSETS as crypto_assets

        for a in crypto_assets:
            rows = [i for name, i in unique if name == a]
            if rows:
                raw = self.experts.bundle.batch(a, rows).astype(np.float32)
                if raw.shape != (len(rows), 96, 15) or not np.isfinite(raw).all():
                    raise ValueError("original finite input96/15 window required")
                histories[a] = raw[:, :, 14].astype(np.float64)
        # Identical arithmetic to the original load_features, including H22 epoch20 guard.

        features = crypto_bounded_basis(self.experts.bounded, histories)
        values = np.concatenate([features[a] for a in crypto_assets if a in features])
        # One BO evaluation in the inherited source extractor and this basis replay.
        self.event("statistical_rows", 2 * len(unique))
        pred = crypto_state_predict(
            packet, values, self.pre, self.direction, self.amplitude, event=self.event
        )
        if return_experts:
            if unique != keys:
                raise ValueError("Expert diagnostics require unique sorted keys")
            return pred, part
        by_key = dict(zip(unique, pred.tolist()))
        return [by_key[k] for k in keys]


# Query validation and market dispatch
# ------------------------------------
# Expand market queries as required and return forecasts in the input order.


MARKETS = (US, CN, "binance_spot")


def query_contract(inputs):
    clean = []
    for q in inputs:
        if not isinstance(q, dict) or set(q) - {"asset", "row_index", "market"}:
            raise ValueError(
                "only observed asset/row_index/optional market identifiers are accepted"
            )
        if not {"asset", "row_index"}.issubset(q):
            raise ValueError("asset and observed row_index are required")
        clean.append(dict(q))
    return clean


class MarketBranchGraph:
    """Dispatch complete market branches; no output replacement or averaging."""

    def __init__(self, asset_markets, branches, *, validate=None):
        if set(branches) != set(MARKETS):
            raise ValueError("three complete market branches required")
        self.asset_markets, self.branches = dict(asset_markets), dict(branches)
        self.validate = validate or (lambda q: q)

    def predict(self, inputs):
        clean = []
        for q in inputs:
            asset, index = q["asset"], q["row_index"]
            if asset not in self.asset_markets:
                raise ValueError("asset outside frozen universe")
            if isinstance(index, bool) or not isinstance(index, Integral) or index < 95:
                raise ValueError("original integer observation identity required")
            if q.get("market", self.asset_markets[asset]) != self.asset_markets[asset]:
                raise ValueError("asset/market mismatch")
            clean.append(dict(asset=asset, row_index=int(index)))
        clean = self.validate(clean)
        result = np.empty(len(clean), np.float64)
        for market in MARKETS:
            pos = [i for i, q in enumerate(clean) if self.asset_markets[q["asset"]] == market]
            if not pos:
                continue
            values = np.asarray(self.branches[market]([clean[i] for i in pos]), np.float64)
            if values.shape != (len(pos),) or not np.isfinite(values).all():
                raise ValueError("complete market output shape or finite values")
            result[pos] = values
        return result.tolist()


# Public entry point and prediction
# ---------------------------------
# Restore one model for a horizon and seed, then call its prediction method.


class PaperMSDEVol:
    """Load one horizon and seed, then route each query to its market readout."""

    def __init__(self, horizon, seed, *, role="VAL", root=ROOT, allow_test=False):
        from internal.scripts.formal65_repaired_common import queries_role
        from internal.scripts.msde_hc_state_branch_entry import validate_task

        self.root = Path(root).resolve()
        if role == "TEST" and allow_test is not True:
            raise PermissionError(
                "explicit allow_test=True is required for frozen TEST prediction"
            )
        version = read(self.root / "configs/paper_version.json")
        if version["version"] != VERSION:
            raise ValueError("Incorrect manuscript version")
        self.index = read(checked(version["release"], self.root))
        if (
            self.index.get("schema") != "msde_release_v10"
            or self.index.get("scientific_version") != VERSION
        ):
            raise ValueError("Use the matching manuscript release")
        if (
            horizon not in self.index["horizons"]
            or isinstance(seed, bool)
            or seed not in self.index["seeds"]
            or role not in ("TRAIN", "VAL", "TEST")
        ):
            raise ValueError("Registered horizon, seed and role required")
        self.horizon, self.seed, self.role = horizon, seed, role
        self.plan = load_support(self.root)
        self.counts = {}

        def event(name, n):
            self.counts[name] = self.counts.get(name, 0) + int(n)

        key = horizon + "/seed" + str(seed)
        binding = self.index["crypto_all_h"][key]
        qualification = read(checked(self.index["qualified_hc_pairs_B"], self.root))
        pre, direction, amplitude = validate_task(self.root, binding, horizon, seed)
        self.experts = FrozenCryptoExperts(
            self.root, binding["source_task"], self.plan, qualification, event=event
        )
        self.experts.allowed_roles = (role,)
        self.crypto = FrozenHCStateBranch(
            self.experts, pre, direction, amplitude, binding["asset_scales"], event=event
        )
        with torch.random.fork_rng(devices=[]):
            self.equities = {
                m: EquityReadout(self, m, self.index["heads"][key][m]) for m in (US, CN)
            }
        self.graph = MarketBranchGraph(
            self.index["asset_markets"],
            {
                US: self.equities[US].predict,
                CN: self.equities[CN].predict,
                "binance_spot": lambda q: self.crypto.predict(q, role=self.role),
            },
            validate=lambda q: queries_role(self.plan, horizon, q, (role,)),
        )

    def predict(self, queries):
        return self.graph.predict(query_contract(queries))

    def diagnostics(self):
        return dict(
            version=VERSION,
            horizon=self.horizon,
            seed=self.seed,
            role=self.role,
            source_counts=dict(self.counts),
            new_fits=0,
            base_data_bundles_loaded=sum(m.bundle.is_loaded for m in self.equities.values()),
            crypto_bundle_loaded=self.experts.bundle.is_loaded,
        )


def load_model(horizon, seed, *, role="VAL", root=ROOT, allow_test=False):
    return PaperMSDEVol(horizon, seed, role=role, root=root, allow_test=allow_test)

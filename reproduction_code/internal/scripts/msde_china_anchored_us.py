"""Explicit China offset adapter. Original MSDE and HAR-X implementations stay intact."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from internal.scripts import msde_china_us_harx as old

ARMS = ('LEVEL', 'US_ADD', 'US_INTERACT', 'OLD5_US_INTERACT')
DIMENSIONS = dict(LEVEL=1, US_ADD=2, US_INTERACT=3, OLD5_US_INTERACT=3)
SCHEMA = 'msde_china_anchored_us_offset_v1'


def design(batch, coordinates, arm):
    if arm not in ARMS or not set(batch.asset).issubset(coordinates.names):
        raise ValueError('fixed arm and known China assets required')
    if arm == 'LEVEL':
        return batch.masks['us'].astype(np.float64)[:, None]
    original = 'US_OLD5_INTERACT' if arm == 'OLD5_US_INTERACT' else arm
    return coordinates.matrix(batch, original)[:, 4*len(coordinates.names):]


def offset_objective(theta, matrix, target, base, weight, scales):
    # This is algebraically the exact old normalized MSE/QLIKE objective;
    # the full MSDE prediction is a fixed offset, never a learned column.
    return old.objective(theta, matrix, target-base, weight, scales)


class AnchoredUS:
    def __init__(self, arm, coordinates):
        if arm not in ARMS:
            raise ValueError('fixed four arms only')
        self.arm, self.coordinates = arm, coordinates
        self.theta = self.info = None
        self._fit_started = False

    def fit(self, batch, target, base, scales, *, event=lambda *args: None,
            trace=lambda item: None, max_newton=old.MAX_NEWTON,
            max_evaluations=old.MAX_EVALUATIONS):
        if self._fit_started:
            raise RuntimeError('no refit or automatic retry')
        self._fit_started = True
        event('joint_fits', 1)
        matrix = design(batch, self.coordinates, self.arm)
        y, z0 = old._finite(target), old._finite(base)
        weight = old.asset_weights(batch.asset, self.coordinates.names)
        if (y.shape != weight.shape or z0.shape != weight.shape
                or np.any((y < old.LOG_EPS) | (y > 50.))
                or np.any((z0 < old.LOG_EPS) | (z0 > 50.))):
            raise ValueError('TRAIN target/base shape or natural log domain')
        if len(scales) != 2 or not np.isfinite(scales).all() or min(scales) <= 1e-8:
            raise ValueError('old fixed TRAIN scales required')
        theta = np.zeros(DIMENSIONS[self.arm], np.float64)
        evaluations = updates = rejects = 0
        history = []

        def evaluate(value):
            nonlocal evaluations
            if evaluations >= max_evaluations:
                raise RuntimeError('joint evaluation cap')
            event('joint_evaluations', 1)
            evaluations += 1
            try:
                return offset_objective(value, matrix, y, z0, weight, scales)
            except FloatingPointError:
                return None

        current = evaluate(theta)
        if current is None:
            raise FloatingPointError('nonfinite initial objective')
        while True:
            f, g, h = current
            gap = float(g @ g/(2*old.RIDGE))
            item = dict(iteration=updates, objective=f, gradient_norm=float(np.linalg.norm(g)),
                        gap_bound=gap, evaluations=evaluations, rejected_trials=rejects)
            history.append(item)
            trace(item)
            if gap <= old.GAP_TOL:
                current = evaluate(theta)
                if current is None or current[1] @ current[1]/(2*old.RIDGE) > old.GAP_TOL:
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
                trial_theta = theta+rate*step
                trial = evaluate(trial_theta)
                if trial is not None and trial[0] <= f+1e-4*rate*slope:
                    event('Newton_iterations', 1)
                    updates += 1
                    theta, current = trial_theta, trial
                    break
                rejects += 1
                rate *= .5
            else:
                raise RuntimeError('Armijo line search failed')
        prediction = z0+matrix @ theta
        if np.any((prediction < old.LOG_EPS) | (prediction > 50.)):
            raise RuntimeError('NUMERICAL_DOMAIN_FAILURE')
        f, g, _ = current
        self.theta = theta
        self.info = dict(objective=f, gradient=g.tolist(), gap_bound=float(g @ g/(2*old.RIDGE)),
                         numeric_lower_bound=float(f-g @ g/(2*old.RIDGE)), scales=list(scales),
                         TRAIN_prediction_min=float(prediction.min()), TRAIN_prediction_max=float(prediction.max()),
                         joint_evaluations=evaluations, Newton_iterations=updates, rejected_trials=rejects,
                         history=history, parameter_count=len(theta), fixed_base_coefficient=1.,
                         old_local_coefficients_updated=False)
        return self

    def predict(self, batch, base):
        if self.theta is None:
            raise RuntimeError('unfitted offset readout')
        base = old._finite(base)
        if base.shape != batch.asset.shape:
            raise ValueError('base prediction shape')
        return old._finite(base+design(batch, self.coordinates, self.arm) @ self.theta)

    def diagnostics(self):
        if self.info is None:
            raise RuntimeError('unfitted offset readout')
        return dict(self.info, arm=self.arm, schema=SCHEMA)

    def state(self):
        return dict(schema=SCHEMA, arm=self.arm, coordinates=self.coordinates.record(),
                    theta=old._finite(self.theta).tolist(), diagnostics=self.diagnostics())

    @classmethod
    def restore(cls, state):
        if state['schema'] != SCHEMA:
            raise ValueError('state schema')
        obj = cls(state['arm'], old.Coordinates.restore(state['coordinates']))
        obj.theta, obj.info = old._finite(state['theta']), state['diagnostics']
        obj._fit_started = True
        if obj.theta.shape != (DIMENSIONS[obj.arm],):
            raise ValueError('state coefficient shape')
        return obj


class IntegratedPredictor:
    """One live callable: complete original MSDE then China-only observed US offset."""
    def __init__(self, backbone, readout, china_sources, us_sources):
        self.backbone, self.readout = backbone, readout
        self.china_sources, self.us_sources = china_sources, us_sources
        if set(china_sources) != set(readout.coordinates.names):
            raise ValueError('complete China source universe required')

    def predict(self, queries):
        if not queries:
            return []
        clean = [dict(asset=q['asset'], row_index=q['row_index']) for q in queries]
        base = old._finite(self.backbone.predict(clean))
        if base.shape != (len(clean),):
            raise ValueError('complete original forecast required')
        positions = [i for i, q in enumerate(clean) if q['asset'] in self.china_sources]
        if not positions:
            return base.tolist()
        keys = [dict(clean[i], origin=str(self.china_sources[clean[i]['asset']].dates[clean[i]['row_index']]))
                for i in positions]
        batch = old.make_features(keys, self.china_sources, self.us_sources)
        base[positions] = self.readout.predict(batch, base[positions])
        return base.tolist()

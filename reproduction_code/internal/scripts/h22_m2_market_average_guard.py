"""Fixed-expert, per-market mean protection. No IO or fitting on import."""
from __future__ import annotations
import copy
import numpy as np
from internal.scripts import h22_frozen_pool_numerical_repair as repair
from internal.scripts import h22_frozen_market_robust_fusion as original

SCHEMA = 'h22_m2_market_average_guard_v1'
RULES = ('B', 'C')


class Problem(repair.Problem):
    def __init__(self, record, rule):
        if rule not in RULES:
            raise ValueError('Unknown rule')
        super().__init__(record, 'M2')
        self.arm = rule
        blocks = [set(c['node'] for c in self.cells if c['market'] == m)
                  for m in self.market_names]
        if any(b != blocks[0] for b in blocks):
            raise ValueError('Market block coverage differs')

    def components(self, x):
        x = np.asarray(x, float)
        if x.shape != (self.size,) or not np.isfinite(x).all():
            raise ValueError('Coordinates')
        z = self.base + self.design @ x
        losses, gradients = [], []
        for c in self.cells:
            ix, w = c['ix'], c['w']
            a = self.design[ix]
            e = z[ix] - self.y[ix]
            ex = np.expm1(-e)
            losses.append([w @ (ex + e), w @ (e * e), w @ abs(e)])
            gradients.append([a.T @ (-w * ex), a.T @ (2 * w * e),
                              a.T @ (w * np.sign(e))])
        return np.asarray(losses), np.asarray(gradients)

    def evaluate(self, x):
        loss, grad = self.components(x)
        refs = np.asarray([c['baseline_losses'] for c in self.cells])
        scales = np.asarray([c['scales'] for c in self.cells])
        mass = np.asarray([c['mass'] for c in self.cells])
        rel = (loss - refs) / scales
        rg = grad / scales[:, :, None]
        f, g = mass @ rel[:, 0], mass @ rg[:, 0]
        if self.arm == 'C':
            pos = np.maximum(rel[:, 1:], 0.)
            f += mass @ (np.sum(pos * pos, axis=1) / 2.)
            g += np.einsum('c,ck,ckj->j', mass, pos, rg[:, 1:])
        con, jac = [], []
        for market in self.market_names:
            use = np.array([c['market'] == market for c in self.cells])
            ref = refs[use, 1:].mean(axis=0)
            scale = np.maximum(ref, 1e-8)
            con.extend((loss[use, 1:].mean(axis=0) - ref) / scale)
            jac.extend(grad[use, 1:].mean(axis=0) / scale[:, None])
        return float(f), g, np.asarray(con), np.asarray(jac), rel[:, 0]

    def details(self, x):
        loss, _ = self.components(x)
        rows = []
        for c, values in zip(self.cells, loss):
            rel = (values - c['baseline_losses']) / c['scales']
            penalty = float(c['mass'] * np.sum(np.maximum(rel[1:], 0.) ** 2) / 2)
            rows.append(dict(market=c['market'], node=c['node'], mass=float(c['mass']),
                             losses=values.tolist(), baseline=c['baseline_losses'].tolist(),
                             relative=rel.tolist(), penalty=penalty))
        constraints=[]
        for market in self.market_names:
            cells=[r for r in rows if r['market']==market]
            ref=np.mean([r['baseline'][1:] for r in cells],axis=0)
            values=np.mean([r['losses'][1:] for r in cells],axis=0)
            constraints.extend((values-ref)/np.maximum(ref,1e-8))
        return dict(cells=rows, penalty=sum(r['penalty'] for r in rows),
                    mean_constraints=list(map(float,constraints)))

    def solve(self, event=None, trace=None):
        state = super().solve(event=event, trace=trace)
        state['schema'] = SCHEMA
        # Diagnostics are evaluation work too, counted separately from solver calls.
        if event:
            event('diagnostic_evaluations', 1)
        state['details'] = self.details(state['coordinates'])
        return state

    def reuse_single_block(self, old, source, event=None):
        if len(set(c['node'] for c in self.cells)) != 1:
            raise ValueError('No multiblock certificate transfer')
        if old['schema'] != original.SCHEMA or old['arm'] != 'M2':
            raise ValueError('Source state')
        if old['market_names'] != self.market_names:
            raise ValueError('Market ordering')
        if old['expert_names'] != ['BOUNDED', 'HC']:
            raise ValueError('Expert identity')
        if event:
            event('qualification_evaluations', 1)
        x = np.asarray(old['coordinates'], float)
        if old['weights'] != self.weights(x):
            raise ValueError('Saved weights differ from coordinates')
        result = self.evaluate(x)
        lower = float(old['diagnostics']['conservative_lower_bound'])
        gap = float(result[0] - lower)
        feas = repair.residual(self, x, result)
        if not (-1e-8 <= gap <= repair.GAP_TOL and feas <= repair.POINT_TOL):
            return None
        state = copy.deepcopy(old)
        state.update(schema=SCHEMA, arm=self.arm)
        state['diagnostics'] = dict(objective=result[0], conservative_lower_bound=lower,
            gap=max(0., gap), feasibility=feas, iterations=0, evaluations=1,
            method='qualified_single_block_reuse', source=source,
            certificate='Inherited original bound on identical single-block feasible domain; nonnegative penalty. Not a fresh LP proof.',
            original_diagnostics=old['diagnostics'], cell_constraints=result[2].tolist())
        if event:
            event('diagnostic_evaluations', 1)
        state['details'] = self.details(x)
        return state


def predict(state, record):
    """Deployment consumes only market and two frozen predictions, never labels."""
    if state['schema'] not in (SCHEMA, original.SCHEMA):
        raise ValueError('Schema')
    markets = np.asarray(record['market'])
    b, h = np.asarray(record['bounded'], float), np.asarray(record['hc'], float)
    if b.shape != markets.shape or h.shape != b.shape or b.ndim != 1:
        raise ValueError('Input shapes')
    for v in (b, h):
        if not np.isfinite(v).all() or np.any((v < np.log(1e-12)) | (v > 50.)):
            raise ValueError('Convex metric domain')
    pred = np.empty_like(b)
    for m in set(markets):
        w = np.asarray(state['weights'][m], float)
        if w.shape != (2,) or not np.isfinite(w).all() or min(w) < 0 or abs(w.sum()-1) > 1e-12:
            raise ValueError('Simplex')
        use = markets == m
        pred[use] = w[0] * b[use] + w[1] * h[use]
    return pred

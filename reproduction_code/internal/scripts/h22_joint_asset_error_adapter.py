"""Frozen BOUNDED/HC interfaces for the isolated joint-error criterion.

No loader, optimizer, scaler fit, file write, registry mutation or import-time
financial access. Training target dates enter the loss grouping, never predict.
"""
from __future__ import annotations

import copy
import numpy as np
from scipy import sparse
from models.MSDE_Vol import BO_GAMMA_RIDGE, BO_SCHEMA, bo_baseline_state
from internal.scripts import h22_hierarchical_multiscale as har
from internal.scripts import h22_joint_asset_error as core


def check_frozen(state, *, expected_epoch=20):
    if (state['schema'] != BO_SCHEMA or state['arm'] != 'BOUNDED_SCORE'
            or state['epoch'] != expected_epoch or state['assets'] != sorted(set(state['assets']))
            or state['market_names'] != sorted(set(state['market_by_asset'].values()))):
        raise ValueError('frozen selected BOUNDED identity')
    bo_baseline_state(state['reference'], state['market_by_asset'], 'BOUNDED_SCORE')
    if set(state['market_by_asset']) != set(state['assets']):
        raise ValueError('frozen asset identity')


from models.MSDE_Vol import (
    bo_h22_features as frozen_features,
)


def original_readout(state):
    check_frozen(state)
    return core.finite(np.r_[np.asarray(state['coefficients']).reshape(-1),
                             np.asarray(state['gamma']).reshape(-1)])


def original_penalty(state):
    check_frozen(state)
    n, m = len(state['assets']), len(state['market_names'])
    slope = np.diag([0.,1.,1.,1.])
    labels = [state['market_by_asset'][a] for a in state['assets']]
    penalty = np.zeros((4*n+2*m,4*n+2*m))
    penalty[:4*n,:4*n] = (np.kron(np.eye(n),har.RIDGE*slope)
        +state['reference']['sharing_lambda']*np.kron(har.sharing_operator(labels),slope))/n
    penalty[4*n:,4*n:] = np.eye(2*m)*BO_GAMMA_RIDGE/m
    return penalty


def final_design(state, features, row_assets, hc, bounded_weights):
    """Build sparse final J and fixed HC offset, with original coefficient order."""
    check_frozen(state)
    names, market_names = state['assets'], state['market_names']
    if set(bounded_weights) != set(market_names):
        raise ValueError('fixed original market weight support')
    if any(not np.isfinite(v) or not 0 < v <= 1 for v in bounded_weights.values()):
        raise ValueError('c must match positive original fixed weights')
    a = np.asarray(row_assets).astype(str)
    hcp = core.finite(hc).reshape(-1)
    if a.ndim != 1 or len(a) != len(hcp) or set(a) != set(features):
        raise ValueError('row-feature-HC support')
    values = np.empty((len(a),6))
    columns = np.empty((len(a),6),dtype=np.int64)
    offset = np.empty(len(a))
    for name, f in features.items():
        if name not in names:
            raise ValueError('feature asset not frozen')
        loc = np.flatnonzero(a == name)
        x = core.finite(f)
        if x.shape != (len(loc),6):
            raise ValueError('per-asset feature row/order identity')
        market = state['market_by_asset'][name]
        c = float(bounded_weights[market])
        ai, mi = names.index(name), market_names.index(market)
        values[loc] = c*x
        columns[loc] = np.r_[4*ai+np.arange(4),4*len(names)+2*mi+np.arange(2)]
        offset[loc] = (1-c)*hcp[loc]
    rows = np.repeat(np.arange(len(a)),6)
    J = sparse.csr_matrix((values.reshape(-1),(rows,columns.reshape(-1))),
                          shape=(len(a),4*len(names)+2*len(market_names)))
    return J,offset


def training_problem(state, histories, record, hc, bounded_weights, metrics):
    """Only qualified TRAIN supervision may be passed here by a future runner."""
    if record.get('role') != 'TRAIN' or set(record['asset']) != set(state['assets']):
        raise ValueError('complete frozen TRAIN support required')
    if list(record['market']) != [state['market_by_asset'][a] for a in record['asset']]:
        raise ValueError('TRAIN market identity')
    f = frozen_features(state,histories)
    J,offset = final_design(state,f,record['asset'],hc,bounded_weights)
    diag = state['reference']['diagnostics']
    return core.CoupledProblem(J,offset,record['target'],record['asset'],record['market'],
        record['target_date'],metrics,original_penalty(state),diag['sM'],diag['sQ'])


def make_state(frozen, coefficients, bounded_weights, rule, provenance):
    check_frozen(frozen)
    coeff = core.finite(coefficients).reshape(-1)
    if len(coeff) != 4*len(frozen['assets'])+2*len(frozen['market_names']):
        raise ValueError('candidate readout dimension')
    if rule not in ('IDENTITY_REFIT','TRUE_METRIC_REFIT','PERMUTED_METRIC_REFIT'):
        raise ValueError('candidate rule')
    return dict(schema=core.SCHEMA, frozen_bounded=copy.deepcopy(frozen),
        coefficients=coeff.tolist(),bounded_weights=copy.deepcopy(bounded_weights),
        rule=rule,provenance=copy.deepcopy(provenance))


def predict(state, histories, hc_by_asset):
    """Single-output prediction. No target, date grouping or P update input."""
    if state['schema'] != core.SCHEMA or set(histories) != set(hc_by_asset):
        raise ValueError('candidate prediction identity')
    frozen = state['frozen_bounded']
    f = frozen_features(frozen,histories)
    names = sorted(histories)
    a = np.concatenate([np.repeat(name,len(f[name])) for name in names])
    hp = np.concatenate([core.finite(hc_by_asset[name]).reshape(-1) for name in names])
    J,offset = final_design(frozen,f,a,hp,state['bounded_weights'])
    z = core.finite(offset+J@core.finite(state['coefficients']))
    if np.any((z < core.LOWER) | (z > core.UPPER)):
        raise ValueError('final prediction outside official domain')
    result, start = {},0
    for name in names:
        result[name] = z[start:start+len(f[name])].copy()
        start += len(f[name])
    return result


def rebuild_hc(calibration, c0, dle):
    """Reassemble archived predictions; no neural forward or calibration fit.

    Mirrors native_coordinates.with_nonowner_zero for missing H22 TRAIN-market
    shifts. Owner calibration and every archived component prediction stay fixed.
    Caller validates file seals/checkpoint bytes BEFORE loading these records.
    """
    from internal.scripts.fixed65_models import hc_prediction
    keys = ('asset','market','origin','target_date','row_index','target','target_std')
    for key in keys:
        if not np.array_equal(c0[key],dle[key]):
            raise ValueError('component cache alignment: '+key)
    if len(set(zip(c0['asset'],c0['row_index']))) != len(c0['asset']):
        raise ValueError('duplicate cache row')
    value = copy.deepcopy(calibration)
    extended = []
    for market in sorted(set(map(str,c0['market']))):
        key = 'H22_POINT/'+market
        if key not in value['shifts']:
            value['shifts'][key] = dict(selected=dict(standardized_shift=0.))
            extended.append(market)
    z = hc_prediction(value,'H22_POINT',c0['market'],core.finite(c0['prediction']),
        core.finite(dle['prediction']),core.finite(c0['target_std']))
    return core.finite(z),dict(rows=len(z),nonowner_zero_extended_markets=extended,
        policy='existing native_coordinates.with_nonowner_zero; no new SHIFT fit')

"""Verify fitted crypto readout states against their registered input bindings."""

import hashlib
import json
from pathlib import Path

import numpy as np

from internal.scripts import msde_crypto_hc_state_finite as finite


ARM = 'HC_BO_STATE'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(root, spec):
    p = (root / spec['path']).resolve()
    if not p.is_relative_to(root) or sha(p) != spec['sha256']:
        raise ValueError('saved integration source changed: ' + spec['path'])
    return p


def validate_task(root, entry, horizon, seed):
    spec = entry['source_task']
    if (spec['horizon'], spec['seed']) != (horizon, seed):
        raise ValueError('source horizon/seed identity differs')
    for key in ('core_job', 'calibration', 'bounded', 'M2', 'private', 'context_head'):
        checked(root, spec[key])
    for item in spec['cores'].values():
        checked(root, item)
    pre = read(checked(root, entry['preprocessor']))
    direction = read(checked(root, entry['direction']))
    amplitude = read(checked(root, entry['amplitude']))
    if (pre['schema'] != finite.screen.SCHEMA or pre['fit_role'] != 'TRAIN_INPUT_ONLY'
            or direction['fit_role'] != 'TRAIN_DIRECTION_ONLY' or direction['arm'] != ARM
            or amplitude['schema'] != finite.SCHEMA or amplitude['fit_role'] != 'TRAIN'
            or amplitude['arm'] != ARM):
        raise ValueError('original main TRAIN state identity required')
    scales = np.asarray(entry['asset_scales'], dtype=float)
    if scales.shape != (len(finite.ASSETS),) or not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError('positive original per-asset BO scales required')
    if np.asarray(pre['projection']).shape != (45, 6):
        raise ValueError('original old45-to-six residual projection required')
    bounded = read(root / spec['bounded']['path'])
    if horizon == 'H22_POINT':
        from internal.scripts.h22_joint_asset_error_adapter import check_frozen
        check_frozen(bounded)
    expected = [bounded['reference']['preprocessing']['statistics'][a]['std'][0]
                for a in finite.ASSETS]
    if not np.array_equal(scales, expected):
        raise ValueError('amplitude input scale must use the frozen BO coordinate')
    # H5 amplitudes carry explicit source identities; H22 provenance is in its TRAIN seal.
    for name in ('preprocessor', 'direction'):
        binding = amplitude.get('source_' + name)
        if binding and (binding['sha256'] != entry[name]['sha256']):
            raise ValueError('saved amplitude belongs to a different ' + name)
    head = read(root / spec['context_head']['path'])
    if (head['horizon'], head['seed'], head['fit_role']) != (horizon, seed, 'TRAIN'):
        raise ValueError('context horizon/seed/TRAIN identity')
    if (head['source_c0_sha256'] != spec['cores']['c0']['sha256']
            or head['source_private_sha256'] != spec['private']['sha256']):
        raise ValueError('C0 point/context and private sources must match')
    return pre, direction, amplitude

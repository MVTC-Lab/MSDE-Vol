"""Opt-in HC compatibility for exact qualified repaired C0 / invariant DLE pairs."""
import hashlib
import numpy as np


def pair_key(c0_state, dle_state):
    return hashlib.sha256(c0_state).hexdigest() + '/' + hashlib.sha256(dle_state).hexdigest()


def require_effective_normalization(c0, dle):
    """Only channel0 statistics may differ; DLE consumes output channel14 only."""
    if not c0 or set(c0) != set(dle):
        raise ValueError('HC normalization asset support')
    for name, left in c0.items():
        right = dle[name]
        if set(left) != set(right):
            raise ValueError('HC normalization fields')
        for key, value in left.items():
            if key in ('feature_mean', 'feature_std'):
                x, y = np.asarray(value), np.asarray(right[key])
                if x.shape != (15,) or y.shape != (15,) or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError('HC normalization finite15 contract')
                if not np.array_equal(x[1:], y[1:]):
                    raise ValueError('HC required input normalization mismatch')
                if key == 'feature_std' and (np.any(x <= 0) or np.any(y <= 0)):
                    raise ValueError('HC positive normalization scale')
            elif value != right[key]:
                raise ValueError('HC target/reliability normalization mismatch')


def install(allowed_pairs):
    """Replace only this process's shared runtime factory; keep original guards."""
    from internal.scripts import msde_shared_decomposition_runtime as runtime
    from internal.scripts.fixed65_models import DeepAdapter
    from models.MSDE_Vol import attach_dle
    from internal.scripts.h22_window_control import WindowDLE
    original = runtime.SharedHCAdapter

    class QualifiedSharedHC(original):
        def __init__(self, bundle, calibration, c0_state, dle_state, device='cpu', *, decomposition):
            if pair_key(c0_state, dle_state) not in allowed_pairs:
                raise ValueError('HC checkpoint pair not source-qualified')
            self.bundle, self.calibration = bundle, calibration
            self.c0_state, self.dle_state = c0_state, dle_state
            seed = calibration['seed']
            self.c0 = DeepAdapter(bundle, 'c0', seed, device)
            self.dle = DeepAdapter(bundle, 'dle', seed, device)
            self.c0.restore_state(c0_state)
            self.dle.restore_state(dle_state)
            if not isinstance(self.dle.net, WindowDLE) or self.dle.net.window != 96:
                raise ValueError('qualified independent-channel DLE96 required')
            require_effective_normalization(self.c0.stats, self.dle.stats)
            self.decomposition = decomposition
            attach_dle(self.dle, decomposition)

    runtime.SharedHCAdapter = QualifiedSharedHC
    return original

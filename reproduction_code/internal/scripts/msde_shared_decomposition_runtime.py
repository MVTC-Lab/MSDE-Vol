"""Explicit opt-in runtime for fixed decomposition integration, never fitting."""
from __future__ import annotations

import io
import json

import torch

from models.MSDE_Vol import SharedTemporalDecomposition, attach_crypto, attach_dle
from internal.scripts.msde_vol import MSDEVol
from internal.scripts.fixed65_models import HCAdapter


class SharedHCAdapter(HCAdapter):
    def __init__(self, bundle, calibration, c0_state, dle_state, device='cpu', *, decomposition):
        super().__init__(bundle, calibration, c0_state, dle_state, device)
        self.decomposition = decomposition
        attach_dle(self.dle, decomposition)

    @classmethod
    def from_state(cls, bundle, state, device='cpu', *, decomposition):
        obj = torch.load(io.BytesIO(state), map_location='cpu', weights_only=False)
        if obj['schema'] != 'fixed65_whole_HC_1':
            raise ValueError('HC checkpoint schema')
        return cls(bundle, json.loads(obj['calibration_json']), obj['c0_checkpoint'],
                   obj['dle_checkpoint'], device, decomposition=decomposition)


class SharedMSDEVol(MSDEVol):
    """Same adopted state manifest; explicit legacy factory installs shared HC.

    legacy_factory receives hc_factory(bundle, calibration, c0_state, dle_state).
    It must return a complete original US/China predictor using those HC
    adapters; a saved-prediction callback cannot certify this integration.
    """
    def __init__(self, manifest, horizon, seed, *, legacy_factory=None, windows=None,
                 decomposition=None, repository_root=None, device='cpu', version=None):
        self.shared_decomposition = decomposition or SharedTemporalDecomposition()
        def hc_factory(bundle, calibration, c0_state, dle_state):
            return SharedHCAdapter(bundle, calibration, c0_state, dle_state, device,
                                   decomposition=self.shared_decomposition)
        callback = legacy_factory(hc_factory) if legacy_factory is not None else None
        if callback is not None and not callable(callback):
            raise TypeError('legacy factory must return a complete predictor')
        self._legacy_callback = callback
        def checked_legacy(inputs):
            if self._legacy_callback is None:
                raise ValueError('native shared-HC legacy factory required')
            before = self.shared_decomposition.calls['hc_dle']
            values = self._legacy_callback(inputs)
            if self.shared_decomposition.calls['hc_dle'] <= before:
                raise RuntimeError('legacy path bypassed the common DLE component')
            return values
        super().__init__(manifest, horizon, seed, checked_legacy, windows, repository_root=repository_root,
                         version=version, device=device)

    def _load_crypto(self):
        return attach_crypto(super()._load_crypto(), self.shared_decomposition)

    def diagnostics(self):
        return {**super().diagnostics(), 'engineering_variant': 'shared_fixed_decomposition_v1',
                'shared_fixed_component': self.shared_decomposition.diagnostics(),
                'shared_learned_backbone': False, 'new_fits': 0}

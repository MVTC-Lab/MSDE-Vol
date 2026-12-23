"""MSDE-Vol branch router over frozen estimators; never fits at runtime.

The old predictor remains an injected callable. A saved-prediction callable is
valid for historical replay only; live callers supply their original predictor.
Crypto windows are raw Base15 observations, without labels or fitted transforms.
"""
from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np

SCHEMA = 'msde_vol_branch_manifest_v1'
VERSION = 'crypto_signed_v1'
ALL_H_VERSION = 'crypto_signed_all_h_v2'
CRYPTO = ('BNBUSDT', 'BTCUSDT', 'ETCUSDT', 'SOLUSDT', 'XRPUSDT')


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class MSDEVol:
    """Frozen crypto routing: v1 H5/H22, all-H v2 H1/H5/H22.

    legacy_predict: callable(list[{asset,row_index}]) -> predictions.
    windows: callable(asset, row_indices) -> raw float32 [N,96,15].
    Output order and duplicate requests match the caller's input order.
    """

    def __init__(self, manifest, horizon, seed, legacy_predict=None, windows=None,
                 *, repository_root=None, version=None, device='cpu'):
        if isinstance(manifest, (str, Path)):
            manifest = json.loads(Path(manifest).read_text(encoding='utf-8'))
        manifest_version = manifest.get('version')
        if manifest.get('schema') != SCHEMA or manifest_version not in (VERSION, ALL_H_VERSION):
            raise ValueError('MSDE-Vol manifest version')
        version = manifest_version if version is None else version
        if version not in (manifest_version, 'previous'):
            raise ValueError('explicit supported version required')
        if horizon not in manifest['horizons'] or not isinstance(seed, Integral) or seed not in manifest['seeds'] or isinstance(seed, bool):
            raise ValueError('horizon/seed outside frozen version')
        self.manifest, self.horizon, self.seed = manifest, horizon, seed
        self.root = Path(repository_root or Path(__file__).resolve().parents[2])
        self.legacy_predict, self.windows = legacy_predict, windows
        self.version, self.device = version, device
        self.asset_markets = manifest['asset_markets']
        if sorted(a for a, m in self.asset_markets.items() if m == 'binance_spot') != list(CRYPTO):
            raise ValueError('fixed five-crypto market identities')
        crypto_horizons = ('H1', 'H5_POINT', 'H22_POINT') if manifest_version == ALL_H_VERSION else ('H5_POINT', 'H22_POINT')
        self.override = (version == manifest_version and horizon in crypto_horizons)
        self._model = None
        self.counts = dict(legacy_rows=0, crypto_rows=0, unique_crypto_forward_rows=0)

    @classmethod
    def from_current(cls, horizon, seed, *, repository_root=None, **kwargs):
        """Load the published configuration; never choose weights from losses."""
        root = Path(repository_root or Path(__file__).resolve().parents[2])
        pointer = json.loads((root / 'configs/msde_vol/current.json').read_text(encoding='utf-8'))
        path = root / pointer['config']
        if file_sha(path) != pointer['sha256']:
            raise ValueError('current MSDE-Vol configuration SHA differs')
        config = json.loads(path.read_text(encoding='utf-8'))
        if config['version'] != pointer['version']:
            raise ValueError('current MSDE-Vol version differs')
        return cls(config, horizon, seed, repository_root=root, **kwargs)

    def _load_crypto(self):
        if self._model is not None:
            return self._model
        entry = self.manifest['crypto_checkpoints'][f'{self.horizon}/seed{self.seed}']
        path = self.root / entry['path']
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry['sha256']:
            raise ValueError('frozen crypto checkpoint SHA differs')
        from internal.scripts.msde_crypto_signed_joint_runtime import restore
        model, record = restore(payload, self.device)
        if (record['arm'], record['seed']) != ('POS_NEG', self.seed):
            raise ValueError('crypto checkpoint arm/seed differs')
        source_hash = hashlib.sha256(record['source_checkpoint']).hexdigest()
        if source_hash != record['source_sha256'] or source_hash != entry['dlinear_source_sha256']:
            raise ValueError('crypto source coordinate provenance differs')
        self._model = model
        return model

    def predict(self, inputs):
        # Deliberately consume only observation identity; target and metadata
        # carried by an evaluation caller cannot become predictor inputs.
        clean = []
        for row in inputs:
            asset, index = row['asset'], row['row_index']
            if asset not in self.asset_markets:
                raise ValueError('asset outside registered 65-asset universe')
            if not isinstance(index, Integral) or isinstance(index, bool) or index < 95:
                raise ValueError('original integer row index with 96 observations required')
            if row.get('market', self.asset_markets[asset]) != self.asset_markets[asset]:
                raise ValueError('asset/market identity mismatch')
            clean.append(dict(asset=asset, row_index=int(index)))
        if not clean:
            return []
        crypto = [i for i, row in enumerate(clean) if self.override and self.asset_markets[row['asset']] == 'binance_spot']
        crypto_set = set(crypto)
        old = [i for i in range(len(clean)) if i not in crypto_set]
        result = np.empty(len(clean), dtype=np.float64)
        if old:
            if self.legacy_predict is None:
                raise ValueError('original predictor callback required for unchanged branches')
            values = np.asarray(self.legacy_predict([clean[i] for i in old]), dtype=np.float64)
            if values.shape != (len(old),) or not np.isfinite(values).all():
                raise ValueError('original predictor output shape/finite values')
            result[old] = values
            self.counts['legacy_rows'] += len(old)
        if crypto:
            if self.windows is None:
                raise ValueError('raw observed-history window provider required')
            # Canonical order and batch128 reproduce the evaluated branch even
            # when callers interleave markets, permute rows or repeat requests.
            unique = sorted({(clean[i]['asset'], clean[i]['row_index']) for i in crypto})
            x_parts, ids = [], []
            for aid, asset in enumerate(CRYPTO):
                indices = [index for name, index in unique if name == asset]
                if not indices:
                    continue
                raw = np.asarray(self.windows(asset, indices), dtype=np.float32)
                if raw.shape != (len(indices), 96, 15):
                    raise ValueError('raw Base15 window shape')
                x_parts.append(raw)
                ids.extend([aid] * len(indices))
            x, ids = np.concatenate(x_parts), np.asarray(ids, np.int64)
            import torch
            model = self._load_crypto()
            output = []
            with torch.inference_mode():
                for start in range(0, len(x), 128):
                    p, _ = model(torch.as_tensor(x[start:start+128], device=self.device),
                                 torch.as_tensor(ids[start:start+128], device=self.device))
                    output.extend(p.detach().cpu().numpy().astype(np.float64).tolist())
            lookup = dict(zip(unique, output))
            for i in crypto:
                result[i] = lookup[clean[i]['asset'], clean[i]['row_index']]
            self.counts['crypto_rows'] += len(crypto)
            self.counts['unique_crypto_forward_rows'] += len(unique)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite MSDE-Vol prediction')
        return result.tolist()

    def diagnostics(self):
        return dict(model='MSDE-Vol', version=self.version, horizon=self.horizon,
                    seed=self.seed, crypto_override=self.override, fits=0,
                    legacy_provider='caller_supplied', **self.counts)

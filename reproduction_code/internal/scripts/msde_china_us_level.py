"""Isolated external-level supplement; no baseline or current-routing mutation."""
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from internal.scripts import msde_china_us_harx as old
from internal.scripts import msde_china_anchored_us as offset

ARMS = ('LEVEL_INNOVATION', 'LOCAL_LEVEL_CONTROL', 'US_LEVEL_ONLY')
DIMENSIONS = dict(LEVEL_INNOVATION=4, LOCAL_LEVEL_CONTROL=4, US_LEVEL_ONLY=1)
SCHEMA = 'msde_china_us_level_v1'


def pool_level(sources, origin):
    """Exactly the old current-US eligible source set, now retaining its mean22."""
    end = old.datetime.combine(old.date.fromisoformat(origin), old.time(15, 30), old.ZoneInfo('Asia/Shanghai'))
    values, names = [], []
    for name, src in sorted(sources.items()):
        j = int(np.searchsorted(src.dates, origin, side='left'))-1
        if j < 21:
            continue
        day = old.date.fromisoformat(str(src.dates[j]))
        ready = old.datetime.combine(day, old.time(17, 5), old.ZoneInfo('America/New_York'))
        if ((old.date.fromisoformat(origin)-day).days > 7
                or ready.astimezone(old.timezone.utc) >= end.astimezone(old.timezone.utc)):
            continue
        x, ret = src.log_rv[j-21:j+1], src.returns[j]
        if (len(x) != 22 or not np.isfinite(x).all() or not np.isfinite(ret)
                or np.any((x < old.LOG_EPS) | (x > 50.))):
            continue
        names.append(name)
        values.append(float(x.mean()))
    valid = bool(sources) and len(values) >= int(np.ceil(.8*len(sources)))
    composition = hashlib.sha256('\n'.join(names).encode()).hexdigest()
    return float(np.mean(values)) if valid else 0., valid, len(names), composition


@dataclass
class LevelBatch:
    features: old.FeatureBatch
    level: np.ndarray
    mask: np.ndarray
    source_count: np.ndarray
    source_set_sha: np.ndarray

    def __post_init__(self):
        n = len(self.features.asset)
        if any(v.shape != (n,) for v in (self.level, self.mask, self.source_count, self.source_set_sha)):
            raise ValueError('level metadata shapes')
        old._finite(self.level)
        if self.mask.dtype != np.bool_ or not np.array_equal(self.mask, self.features.masks['us']):
            raise ValueError('exact old US mask required')


from models.MSDE_Vol import (
    make_china_us_features as make_features,
    LevelReadout,
)


@dataclass
class Coordinates:
    old: old.Coordinates
    level_mean: float
    level_std: float

    @classmethod
    def fit(cls, batch, previous, *, role):
        if role != 'TRAIN':
            raise PermissionError('new level coordinate is TRAIN only')
        w = old.asset_weights(batch.features.asset, previous.names)
        if not batch.mask.any():
            raise ValueError('no valid TRAIN US source')
        ww = w[batch.mask]/w[batch.mask].sum()
        x = old._finite(batch.level[batch.mask])
        mean = float(ww @ x)
        std = float(np.sqrt(ww @ (x-mean)**2))
        if not np.isfinite(std) or std < 1e-6:
            raise ValueError('US level variance qualification failed')
        return cls(previous, mean, std)

    def matrix(self, batch, arm):
        if arm not in ARMS:
            raise ValueError('fixed three arms only')
        f = batch.features
        if not set(f.asset).issubset(self.old.names):
            raise ValueError('unknown China asset')
        if arm == 'LOCAL_LEVEL_CONTROL':
            last = np.empty(len(f.asset), np.float64)
            for i, name in enumerate(self.old.names):
                use = f.asset == name
                last[use] = (f.local[use, 3]-self.old.local_mean[i, 2])/self.old.local_scale[i, 2]
            last *= batch.mask
        else:
            last = batch.mask*(batch.level-self.level_mean)/self.level_std
        if arm == 'US_LEVEL_ONLY':
            return old._finite(last[:, None])
        first = offset.design(f, self.old, 'US_INTERACT')
        return old._finite(np.column_stack((first, last)))

    def record(self):
        return dict(old_coordinates=self.old.record(), level_mean=self.level_mean, level_std=self.level_std,
                    fitted_role='TRAIN', source_rule='exact old current-US eligible set')

    @classmethod
    def restore(cls, state):
        if (state['fitted_role'] != 'TRAIN' or not np.isfinite([state['level_mean'],state['level_std']]).all()
                or state['level_std'] < 1e-6):
            raise ValueError('invalid TRAIN coordinates')
        return cls(old.Coordinates.restore(state['old_coordinates']),
                   float(state['level_mean']), float(state['level_std']))




class IntegratedPredictor:
    """Explicit candidate entry; complete baseline callable plus China-only supplement."""
    def __init__(self, backbone, readout, china, us):
        if set(china) != set(readout.coordinates.old.names):
            raise ValueError('complete China sources required')
        self.backbone, self.readout, self.china, self.us = backbone, readout, china, us

    def predict(self, queries):
        if not queries:
            return []
        clean = [dict(asset=q['asset'], row_index=q['row_index']) for q in queries]
        base = old._finite(self.backbone.predict(clean))
        if base.shape != (len(clean),):
            raise ValueError('complete original prediction required')
        pos = [i for i,q in enumerate(clean) if q['asset'] in self.china]
        if pos:
            keys = [dict(clean[i], origin=str(self.china[clean[i]['asset']].dates[clean[i]['row_index']])) for i in pos]
            batch = make_features(keys, self.china, self.us)
            base[pos] = self.readout.predict(batch, base[pos])
        return base.tolist()

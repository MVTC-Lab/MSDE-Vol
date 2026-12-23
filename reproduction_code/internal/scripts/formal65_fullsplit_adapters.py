"""Native external-model adapters for the existing original-VAL flow.

No loader, split, metric, result-writer, launch or TEST-selection implementation
is introduced here. Model builders and algorithms come from the old benchmark;
only the adapter interface to fixed65_fullsplit is added.
"""
from __future__ import annotations

import csv
import pickle
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from internal.scripts.fixed65_models import DeepAdapter, HARAdapter, statistics


def native_policy(model):
    if model == 'timebridge':
        return dict(max_epochs=50, patience=10, batch_size=32, sharing='per_asset',
                    objective='normalized_MAE', selection='original_owner_VAL_MSE')
    if model in ('patchtst', 'itransformer'):
        return dict(max_epochs=30, patience=31, batch_size=64, sharing='calendar_cohort',
                    objective='native_MSE', selection='original_owner_VAL_MSE')
    if model in ('c0', 'dle', 'dlinear', 'lstm'):
        return dict(max_epochs=30, patience=6, batch_size=64, sharing='calendar_cohort',
                    objective='native_MSE', selection='original_owner_VAL_MSE')
    raise ValueError('unregistered native neural model')


class NativeDeepAdapter(DeepAdapter):
    """Preserve native losses, optimizers, batches and per-asset TimeBridge."""
    def __init__(self, bundle, model, seed, device='cpu', event=None):
        if model not in ('lstm', 'dlinear', 'patchtst', 'itransformer', 'timebridge'):
            raise ValueError('external neural adapter model')
        if model == 'timebridge' and len(bundle.assets) != 1:
            raise ValueError('native TimeBridge must fit one asset at a time')
        self.bundle, self.model, self.seed = bundle, model, seed
        self.device = torch.device(device)
        self.net, self.optimizer, self.stats, self.epoch = None, None, None, 0
        self.event = event or (lambda *_: None)
        self.generator = torch.Generator().manual_seed(seed)
        self.marks = {}

    def initialize(self, train):
        from internal.scripts.formal65_train import make_net
        self.net, self.config = make_net(self.model, self.seed)
        self.net.to(self.device)
        self.stats = statistics(self.bundle, train)
        self.optimizer = (torch.optim.Adam(self.net.parameters(), lr=.0001) if self.model == 'timebridge'
                          else torch.optim.AdamW(self.net.parameters(), lr=.001, weight_decay=.0001))

    def _forward(self, name, indices):
        if self.model != 'timebridge':
            return super()._forward(name, indices)
        from publication_benchmark.framework import time_marks
        from internal.scripts.formal65_train import raw_forward
        if name not in self.marks:
            asset = self.bundle.assets[name]
            with open(asset.dataset.root_path+'/'+asset.dataset.data_path, encoding='utf-8-sig', newline='') as stream:
                dates = np.array([row['date'] for row in csv.DictReader(stream)])
            self.marks[name] = time_marks(dates)
        st = SimpleNamespace(**{k: np.asarray(v, np.float32) if isinstance(v, list) else v
                                for k, v in self.stats[name].items()})
        raw = self.bundle.batch(name, indices)
        x = torch.from_numpy((raw-st.feature_mean)/st.feature_std).to(self.device)
        marks = torch.from_numpy(np.stack([self.marks[name][i-95:i+1] for i in indices])).to(self.device)
        q = torch.zeros((len(indices), 1), dtype=torch.float32, device=self.device)
        return raw_forward(self.model, self.net, x, q, st, marks)

    def fit_epoch(self, train):
        self.net.train()
        names = sorted({r.key.asset for r in train})
        batch = native_policy(self.model)['batch_size']
        for ordinal, name in enumerate(names):
            rows = [r for r in train if r.key.asset == name]
            order = (torch.randperm(len(rows), generator=self.generator).numpy() if self.model == 'timebridge'
                     else np.random.default_rng(self.seed+1009*self.epoch+ordinal).permutation(len(rows)))
            for begin in range(0, len(rows), batch):
                part = [rows[int(i)] for i in order[begin:begin+batch]]
                prediction = self._forward(name, [r.key.row_index for r in part])
                target = torch.tensor([r.target for r in part], dtype=torch.float32, device=self.device)[:, None]
                if self.model == 'timebridge':
                    loss = (prediction-target).abs().mean()/np.float32(self.stats[name]['feature_std'][14])
                else:
                    loss = F.mse_loss(prediction, target, reduction='sum' if self.model == 'lstm' else 'mean')
                    loss = loss*len(part)/(len(names)*len(rows))
                if not bool(torch.isfinite(loss)):
                    raise ValueError('nonfinite native training loss')
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.model == 'timebridge':
                    if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.net.parameters()):
                        raise ValueError('nonfinite TimeBridge gradient')
                else:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., error_if_nonfinite=True)
                self.event('optimizer_steps', 1)
                self.optimizer.step()
        self.epoch += 1
        if self.model == 'timebridge' and self.epoch >= 3:
            for group in self.optimizer.param_groups:
                group['lr'] = .0001*.9**(self.epoch-3)
        self.event('neural_epochs', 1)


class NativeStatAdapter(HARAdapter):
    """Reuse existing HARQ/GARCH algorithms; Log/QLIKE-HAR stay registered."""
    def __init__(self, bundle, model):
        if model not in ('log_har', 'qlike_har', 'harq', 'garch'):
            raise ValueError('statistical adapter model')
        self.bundle, self.model, self.fitted = bundle, model, {}

    def fit(self, train):
        if self.model in ('log_har', 'qlike_har'):
            return super().fit(train)
        from publication_benchmark.easy_batch import HARQAdapter, HARQTrainingBatch, GARCHAdapter
        for name in sorted({r.key.asset for r in train}):
            ix = np.array([r.key.row_index for r in train if r.key.asset == name], dtype=np.int64)
            ds = self.bundle.assets[name].dataset
            if self.model == 'harq':
                rv = np.exp(np.stack([ds.data_x[i-21:i+1, 14] for i in ix]))
                rq = np.stack([ds.data_x[i-21:i+1, 13] for i in ix])
                self.fitted[name] = HARQAdapter().fit((HARQTrainingBatch(name, rv, rq, np.exp(ds.raw_target_values[ix])),))
            else:
                # Native GARCH uses observed returns through the last TRAIN
                # origin, including its past context, and never a future target.
                self.fitted[name] = GARCHAdapter().fit({name: ds.data_x[:int(ix[-1])+1, 0]})

    def predict(self, inputs):
        if self.model in ('log_har', 'qlike_har'):
            return super().predict(inputs)
        from publication_benchmark.framework import PredictionKey
        from publication_benchmark.easy_batch import HARQForecastRequest, GARCHForecastRequest
        result = np.empty(len(inputs), dtype=np.float64)
        for name in sorted({r['asset'] for r in inputs}):
            locations = [i for i, r in enumerate(inputs) if r['asset'] == name]
            asset = self.bundle.assets[name]
            requests = []
            for loc in locations:
                i = inputs[loc]['row_index']
                key = PredictionKey(name, self.bundle.horizon, asset.keys[i].target_date)
                if self.model == 'harq':
                    request = HARQForecastRequest(key, np.exp(asset.dataset.data_x[i-21:i+1, 14]), asset.dataset.data_x[i-21:i+1, 13])
                else:
                    request = GARCHForecastRequest(key, asset.dataset.data_x[:i+1, 0])
                requests.append(request)
            result[locations] = [r.y_pred_log_rv for r in self.fitted[name].predict(requests)]
        if not np.isfinite(result).all():
            raise ValueError('nonfinite statistical predictions')
        return result.tolist()


from baselines.xgboost import NativeXGBAdapter

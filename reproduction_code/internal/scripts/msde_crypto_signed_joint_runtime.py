"""Training primitives for the isolated crypto direction candidate.

No financial work runs at import. The caller controls the budget, sealed states,
and when TEST is accessed. Uses existing fixed65 data and canonical metrics.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math

import numpy as np
import torch

from publication_benchmark.framework import canonical_metrics
from internal.scripts.msde_crypto_signed_joint import (
    ASSETS, asset_balanced_weights, balanced_loss, from_checkpoint, per_row_losses,
)


def rows_from_bundle(bundle, role):
    """Production Dataset_FinanceHorizon windows and fixed original keys."""
    if role not in ('TRAIN', 'VAL', 'TEST'):
        raise ValueError('role')
    samples = bundle.samples(role)
    if sorted({s.key.asset for s in samples}) != list(ASSETS):
        raise ValueError('all and only five crypto assets')
    features, ids, ys = [], [], []
    for aid, asset in enumerate(ASSETS):
        selected = [s for s in samples if s.key.asset == asset]
        indices = [s.key.row_index for s in selected]
        features.append(bundle.batch(asset, indices))
        ids.extend([aid]*len(indices)); ys.extend(s.target for s in selected)
    result = {'x': np.concatenate(features), 'asset_id': np.asarray(ids, np.int64),
              'target': np.asarray(ys, np.float64), 'samples': samples}
    if result['x'].shape != (len(samples),96,15) or not np.isfinite(result['target']).all():
        raise ValueError('data shape or target')
    return result


def train_scales(data):
    """Original-TRAIN persistence losses, each asset has equal total weight."""
    x, y, ids = data['x'], data['target'], data['asset_id']
    reference = torch.from_numpy(x[:,-1,14].astype(np.float64))
    mse, qlike = per_row_losses(reference, torch.from_numpy(y))
    m, q = mse.numpy(), qlike.numpy()
    scales = (float(np.mean([m[ids==i].mean() for i in range(5)])),
              float(np.mean([q[ids==i].mean() for i in range(5)])))
    if not all(math.isfinite(z) and z > 1e-12 for z in scales):
        raise ValueError('degenerate persistence TRAIN scales')
    return scales


def forecast(model, data, device='cpu', batch_size=128):
    model.eval(); output=[]
    with torch.inference_mode():
        for j in range(0,len(data['target']),batch_size):
            x = torch.as_tensor(data['x'][j:j+batch_size],device=device)
            a = torch.as_tensor(data['asset_id'][j:j+batch_size],device=device)
            p,_ = model(x,a); output.append(p.detach().cpu().numpy().astype(np.float64))
    pred=np.concatenate(output)
    if len(pred)!=len(data['target']) or not np.isfinite(pred).all():
        raise ValueError('forecast shape or finite')
    return pred


def summarize(prediction, target, asset_ids):
    cells={}
    for i,name in enumerate(ASSETS):
        mask=asset_ids==i
        if not mask.any():
            raise ValueError('asset absent')
        cells[name]=canonical_metrics(prediction[mask],target[mask])
    keys=('log_mse','qlike','log_mae','log_rmse')
    overall={k:float(np.mean([cells[name][k] for name in ASSETS])) for k in keys}
    if not all(math.isfinite(v) for v in overall.values()):
        raise ValueError('nonfinite metrics')
    return {'overall':overall,'assets':cells}


def selection_score(metrics, scales):
    return .5*metrics['overall']['log_mse']/scales[0]+.5*metrics['overall']['qlike']/scales[1]


def fit_one(source: bytes, arm, seed, train, val, *, device='cpu', epochs=30,
            patience=6, batch_size=64, event=None):
    """Fit one real or synthetic path. No TEST data accepted or touched."""
    if epochs<1 or patience<1 or batch_size<1:
        raise ValueError('training settings')
    torch.manual_seed(seed)
    model=from_checkpoint(source,arm,seed).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scales=train_scales(train); w=asset_balanced_weights(train['asset_id'])
    if event: event('fits',1)
    history=[]; best_score=float('inf'); best_state=None; best_epoch=None; stale=0
    # Epoch0 is eligible: preserves pretrained DLinear if every update is worse.
    def evaluate(epoch):
        nonlocal best_score,best_state,best_epoch,stale
        metrics=summarize(forecast(model,val,device),val['target'],val['asset_id'])
        score=selection_score(metrics,scales)
        if not math.isfinite(score): raise ValueError('nonfinite validation score')
        history.append({'epoch':epoch,**metrics['overall'],'selection_score':score})
        if score<best_score:
            best_score=score; best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
            best_epoch=epoch; stale=0
        elif epoch>0:
            stale+=1
    evaluate(0)
    rng=np.random.default_rng(seed)
    for epoch in range(1,epochs+1):
        model.train()
        for batch in np.array_split(rng.permutation(len(w)), math.ceil(len(w)/batch_size)):
            x=torch.as_tensor(train['x'][batch],device=device)
            a=torch.as_tensor(train['asset_id'][batch],device=device)
            y=torch.as_tensor(train['target'][batch],device=device)
            weight=torch.as_tensor(w[batch],device=device)
            pred,_=model(x,a)
            loss=balanced_loss(pred,y,weight,*scales)
            if not torch.isfinite(loss): raise ValueError('nonfinite train loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if event: event('updates',1)
        if event: event('epochs',1)
        evaluate(epoch)
        if stale>=patience: break
    if best_state is None: raise ValueError('no model state')
    model.load_state_dict(best_state); model.eval()
    record={'schema':'msde_crypto_signed_joint_v1','arm':arm,'seed':seed,
            'source_sha256':hashlib.sha256(source).hexdigest(),'source_checkpoint':source,
            'state_dict':best_state,'train_scales':scales,'selected_epoch':best_epoch,
            'history':history,'selection':'asset_equal_0.5_mse_over_train_scale_plus_0.5_qlike_over_train_scale',
            'epoch0_eligible':True,'assets':ASSETS}
    stream=io.BytesIO(); torch.save(record,stream)
    return model,stream.getvalue(),record


def restore(state: bytes, device='cpu'):
    data=torch.load(io.BytesIO(state),map_location='cpu',weights_only=False)
    if data.get('schema')!='msde_crypto_signed_joint_v1' or tuple(data.get('assets',()))!=ASSETS:
        raise ValueError('candidate checkpoint identity')
    model=from_checkpoint(data['source_checkpoint'],data['arm'],data['seed'])
    model.load_state_dict(data['state_dict'],strict=True)
    model.to(device).eval()
    return model,data

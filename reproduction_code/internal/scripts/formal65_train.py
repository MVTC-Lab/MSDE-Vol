"""Native-model selection/refit and checkpoint recovery for the new65 run."""
from __future__ import annotations
import argparse, copy, io, json, os, pickle, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from internal.scripts import formal65_common as c
from internal.scripts import h22_all_model_control as native
from internal.scripts import h22_window_control as window

def save_torch(path, obj):
    buffer = io.BytesIO(); torch.save(obj, buffer); c.atomic_bytes(path, buffer.getvalue())

def seed_all(seed):
    from publication_benchmark.framework import seed_everything
    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def make_net(model, seed):
    seed_all(seed)
    if model == 'c0':
        from models.MSDE_Vol import C0
        return C0(), {'history_length': 96}
    if model == 'dle':
        from models.MSDE_Vol import WindowDLE
        return WindowDLE(96), {'history_length': 96, 'kernel': 25}
    if model in ('lstm', 'dlinear'):
        return native.shared_net(model, 96, seed)
    if model == 'timebridge':
        return native.tb_model(96)
    if model == 'patchtst':
        from baselines.patchtst import build_model
    elif model == 'itransformer':
        from baselines.itransformer import build_model
    else:
        raise ValueError(f"Unsupported neural model {model!r}")
    return build_model(seed)


def stat_dict(st):
    return {'feature_mean': st.feature_mean.tolist(), 'feature_std': st.feature_std.tolist(),
            'target_mean': st.target_mean, 'target_std': st.target_std,
            'q0_mean': st.q0_mean, 'q0_std': st.q0_std}

def st_from_dict(record):
    from types import SimpleNamespace
    return SimpleNamespace(**{k: np.asarray(v, np.float32) if k in ('feature_mean', 'feature_std') else v
                              for k, v in record.items()})

def raw_forward(model, net, x, q, st, marks=None):
    if model == 'c0': z = net(x, q)
    elif model == 'dle': z = net(x)
    elif model == 'lstm': z = net(x, q)
    elif model == 'timebridge':
        z = net(x, marks, None, None)[:, -1, 14:15]
    else:
        z = net(x) if model in ('dlinear', 'patchtst') else net(x, None, None, None)
        if isinstance(z, tuple): z = z[0]
        z = z[:, 0, 14:15]
    if model in ('c0', 'dle', 'lstm'):
        return np.float32(st.target_mean) + np.float32(st.target_std) * z
    return np.float32(st.feature_mean[14]) + np.float32(st.feature_std[14]) * z

def inputs(d, ix, model):
    if model == 'timebridge':
        x, marks, y = native.tb_inputs(d, ix, 96)
        q = torch.zeros((len(ix), 1), dtype=torch.float32)
        return x, q, y, marks
    x, q, y = native.scaled(d, ix, 96)
    return x, q, y, None

def predict_net(group, net, model, split, device):
    net.eval(); parts = {}
    with torch.no_grad():
        for a, d in sorted(group.items()):
            ix = d.indices[split]
            x, q, _, marks = inputs(d, ix, model)
            predictions = []
            for start in range(0, len(ix), 128):
                stop = start + 128
                m = None if marks is None else marks[start:stop].to(device)
                p = raw_forward(model, net, x[start:stop].to(device), q[start:stop].to(device), d.statistics, m)
                predictions.extend(p.detach().cpu().numpy().reshape(-1))
            p = np.asarray(predictions, np.float64)
            assert len(p) == len(ix) and np.isfinite(p).all()
            parts[a] = (ix, p)
    return window.record(group, parts)

def phase_fit(group, model, seed, folder, phase, epochs=None, smoke=False, device=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    folder.mkdir(parents=True, exist_ok=True)
    signature = c.hash_object({a: {'train': d.dates[d.indices['TRAIN']].tolist(),
                                 'select': d.dates[d.indices['SELECT']].tolist()} for a, d in sorted(group.items())})
    done = folder / 'complete.json'
    checkpoint = folder / 'checkpoint.pt'
    if done.exists():
        meta = c.read(done)
        assert meta['support_signature'] == signature and meta['checkpoint_sha256'] == c.sha(checkpoint)
        return torch.load(checkpoint, map_location='cpu', weights_only=False)
    net, config = make_net(model, seed); net.to(device)
    optimizer = (torch.optim.Adam(net.parameters(), lr=.0001) if model == 'timebridge'
                 else torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001))
    maximum = (50 if model == 'timebridge' else 30) if epochs is None else int(epochs)
    if smoke: maximum = 1
    patience = 10 if model == 'timebridge' else None if model in ('patchtst', 'itransformer') else 6
    tensors = {(a, s): inputs(d, d.indices[s], model) for a, d in group.items()
               for s in ('TRAIN', 'SELECT')}
    history = []; best_loss = float('inf'); best = None; selected = 0; stale = 0; first_epoch = 0
    generator = torch.Generator().manual_seed(seed)
    state_file = folder / 'last_epoch.pt'
    if state_file.exists():
        state = torch.load(state_file, map_location='cpu', weights_only=False)
        assert state['support_signature'] == signature and state['phase'] == phase
        net.load_state_dict(state['net']); optimizer.load_state_dict(state['optimizer'])
        first_epoch = state['completed_epochs']; history = state['history']
        best_loss, best, selected, stale = state['best_loss'], state['best'], state['selected'], state['stale']
        generator.set_state(state['generator']); torch.set_rng_state(state['cpu_rng'])
        if torch.cuda.is_available() and state['cuda_rng'] is not None: torch.cuda.set_rng_state(state['cuda_rng'])
    for epoch in range(first_epoch, maximum):
        if phase == 'selection' and patience is not None and stale >= patience: break
        net.train(); train_loss = 0.
        for ordinal, a in enumerate(sorted(group)):
            x, q, y, marks = tensors[a, 'TRAIN']; n = len(y); st = group[a].statistics
            order = (torch.randperm(n, generator=generator).numpy() if model == 'timebridge'
                     else np.random.default_rng(seed + 1009 * epoch + ordinal).permutation(n))
            batch_size = 32 if model == 'timebridge' else 64
            for begin in range(0, n, batch_size):
                ix = order[begin:begin + batch_size]
                m = None if marks is None else marks[ix].to(device)
                pr = raw_forward(model, net, x[ix].to(device), q[ix].to(device), st, m)
                target = y[ix].to(device)
                if model == 'timebridge':
                    loss = (pr - target).abs().mean() / np.float32(st.feature_std[14])
                else:
                    loss = F.mse_loss(pr, target, reduction='sum' if model == 'lstm' else 'mean') * len(ix) / (len(group) * n)
                assert torch.isfinite(loss), ('nonfinite loss', model, a, epoch)
                optimizer.zero_grad(set_to_none=True); loss.backward()
                if model == 'timebridge':
                    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
                else: torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step(); train_loss += float(loss.detach())
        entry = {'epoch': epoch + 1, 'train_loss': train_loss}
        if phase == 'selection':
            losses = []; net.eval()
            with torch.no_grad():
                for a in sorted(group):
                    x, q, y, marks = tensors[a, 'SELECT']; st = group[a].statistics; parts = []
                    for k in range(0, len(y), 128):
                        m = None if marks is None else marks[k:k+128].to(device)
                        p = raw_forward(model, net, x[k:k+128].to(device), q[k:k+128].to(device), st, m).cpu()
                        parts.append(p)
                    error = torch.cat(parts) - y
                    if model == 'timebridge': error = error / np.float32(st.feature_std[14])
                    losses.append(float((error ** 2).mean()))
            value = float(np.mean(losses)); assert np.isfinite(value)
            entry['holdout_log_mse' if model != 'timebridge' else 'holdout_normalized_mse'] = value
            if value < best_loss:
                best_loss = value; selected = epoch + 1; stale = 0
                best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else: stale += 1
        if model == 'timebridge' and epoch + 1 >= 3:
            for g in optimizer.param_groups: g['lr'] = .0001 * .9 ** (epoch + 1 - 3)
        history.append(entry)
        save_torch(state_file, {'phase': phase, 'support_signature': signature,
            'completed_epochs': epoch + 1, 'net': {k: v.detach().cpu() for k, v in net.state_dict().items()},
            'optimizer': optimizer.state_dict(), 'history': history, 'best_loss': best_loss,
            'best': best, 'selected': selected, 'stale': stale, 'generator': generator.get_state(),
            'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state() if torch.cuda.is_available() else None})
        print(json.dumps({'model': model, 'seed': seed, 'phase': phase, **entry}), flush=True)
    if phase == 'selection':
        assert best is not None and selected >= 1
        net.load_state_dict(best)
    else: selected = maximum
    net.eval()
    assert all(bool(torch.isfinite(p).all()) for p in net.parameters()), ('nonfinite fitted parameter', model, phase)
    record = {'model': model, 'seed': seed, 'phase': phase, 'state_dict': {k: v.detach().cpu() for k, v in net.state_dict().items()},
              'config': config, 'statistics': {a: stat_dict(d.statistics) for a, d in group.items()},
              'selected_epoch': selected, 'history': history, 'support_signature': signature,
              'parameter_count': sum(p.numel() for p in net.parameters())}
    save_torch(checkpoint, record)
    if phase == 'selection' and model in ('c0', 'dle'):
        rows = {s: predict_net(group, net, model, s, device) for s in ('TRAIN', 'SELECT')}
        c.npz(folder / 'calibration_predictions.npz', **{f'{s}_{key}': v for s, row in rows.items() for key, v in row.items()})
    c.write(done, {'status': 'SMOKE_COMPLETE' if smoke else 'FORMAL_TRAIN_COMPLETE',
        'phase': phase, 'model': model, 'seed': seed, 'support_signature': signature,
        'checkpoint_sha256': c.sha(checkpoint), 'selected_epoch': selected,
        'train_rows': sum(len(d.indices['TRAIN']) for d in group.values()),
        'asset_count': len(group), 'parameter_count': record['parameter_count'], 'test_accessed': False})
    return record

def native_fit(horizon, model, seed, folder, smoke):
    group = c.load(horizon, 'final', smoke)
    native.key = lambda d, i: __import__('publication_benchmark.framework', fromlist=['PredictionKey']).PredictionKey(d.asset, horizon, str(d.target_dates[i]))
    native.parent.INNER = c.read(c.WORK / 'support_manifest.json')['first_test_origin']
    signature = c.hash_object({a: d.dates[d.indices['TRAIN']].tolist() for a, d in group.items()})
    done = folder / 'complete.json'; cp = folder / 'checkpoint.pkl'
    if done.exists():
        meta = c.read(done); assert meta['support_signature'] == signature and meta['checkpoint_sha256'] == c.sha(cp)
        return meta
    fitted = {}; stats = {}; config = None
    part_dir = folder / 'assets'; part_dir.mkdir(parents=True, exist_ok=True)
    for a, d in sorted(group.items()):
        ap = part_dir / f'{a}.pkl'
        if ap.exists():
            payload = pickle.loads(ap.read_bytes()); assert payload['support_signature'] == signature
            fit = payload['fit']; config = payload.get('config')
        else:
            if model in c.STAT:
                result, _ = native.stat_fit({a: d}, model); fit = result[a]
            else:
                result, _ = native.xgb_fit({a: d}, 96, seed, smoke)
                fit, config = result['models'][a], result['config']
            c.atomic_bytes(ap, pickle.dumps({'fit': fit, 'config': config, 'support_signature': signature}, protocol=pickle.HIGHEST_PROTOCOL))
        fitted[a] = fit; stats[a] = stat_dict(d.statistics)
        print(json.dumps({'model': model, 'horizon': horizon, 'seed': seed, 'asset': a}), flush=True)
    c.atomic_bytes(cp, pickle.dumps({'model': model, 'models': fitted, 'statistics': stats,
                                   'config': config, 'support_signature': signature}, protocol=pickle.HIGHEST_PROTOCOL))
    meta = {'status': 'SMOKE_COMPLETE' if smoke else 'FORMAL_TRAIN_COMPLETE', 'model': model,
            'seed': seed, 'support_signature': signature, 'checkpoint_sha256': c.sha(cp),
            'train_rows': sum(len(d.indices['TRAIN']) for d in group.values()), 'asset_count': len(group), 'test_accessed': False}
    c.write(done, meta); return meta

def fit(horizon, model, seed, smoke=False, chunk=-1):
    c.check(frozen=not smoke)
    torch.set_num_threads(2)
    folder = c.fit_dir(horizon, model, seed, smoke, chunk)
    folder.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (folder / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.time()
        if model in (*c.STAT, 'xgboost'):
            native_fit(horizon, model, seed, folder, smoke)
        else:
            dev = c.load(horizon, 'selection', smoke)
            if model == 'timebridge' and not smoke: dev = {a: dev[a] for a in sorted(dev)[chunk::8]}
            if model == 'timebridge':
                for a, d in sorted(dev.items()):
                    cp = phase_fit({a: d}, model, seed, folder / a / 'selection', 'selection', smoke=smoke)
                    full = c.load(horizon, 'final', smoke)[a]
                    phase_fit({a: full}, model, seed, folder / a / 'final', 'final', cp['selected_epoch'], smoke)
                c.write(folder / 'complete.json', {'status': 'SMOKE_COMPLETE' if smoke else 'FORMAL_TRAIN_COMPLETE',
                    'model': model, 'horizon': horizon, 'seed': seed, 'assets': sorted(dev),
                    'checkpoint_shas': {a: c.sha(folder / a / 'final/checkpoint.pt') for a in dev}, 'test_accessed': False})
            else:
                cp = phase_fit(dev, model, seed, folder / 'selection', 'selection', smoke=smoke)
                full = c.load(horizon, 'final', smoke)
                final = phase_fit(full, model, seed, folder / 'final', 'final', cp['selected_epoch'], smoke)
                c.write(folder / 'complete.json', {'status': 'SMOKE_COMPLETE' if smoke else 'FORMAL_TRAIN_COMPLETE',
                    'model': model, 'horizon': horizon, 'seed': seed,
                    'checkpoint_sha256': c.sha(folder / 'final/checkpoint.pt'), 'selected_epoch': cp['selected_epoch'],
                    'train_rows': sum(len(d.indices['TRAIN']) for d in full.values()),
                    'asset_count': len(full), 'parameter_count': final['parameter_count'], 'test_accessed': False})
        return {'task': [horizon, model, seed, chunk], 'smoke': smoke, 'seconds': time.time() - started}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--horizon', choices=c.HORIZONS, required=True)
    p.add_argument('--model', choices=(*c.STAT, 'xgboost', *c.NEURAL), required=True)
    p.add_argument('--seed', type=int, default=2026); p.add_argument('--chunk', type=int, default=-1)
    p.add_argument('--smoke', action='store_true'); args = p.parse_args()
    try:
        print(json.dumps(fit(args.horizon, args.model, args.seed, args.smoke, args.chunk)), flush=True)
    except Exception:
        folder = c.fit_dir(args.horizon, args.model, args.seed, args.smoke, args.chunk)
        c.write(folder / f'error_{time.time_ns()}.json', {'status': 'INVALID_IMPLEMENTATION', 'traceback': traceback.format_exc(), 'args': vars(args)})
        raise

if __name__ == '__main__': main()

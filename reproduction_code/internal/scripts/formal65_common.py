"""Shared support and identity rules for the isolated 65-asset formal run."""
from __future__ import annotations
import csv, hashlib, json, os, pickle, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'final_index/final_main_65asset_test'
WORK = ROOT / 'research_state/paper_c/formal65_run_20261014'
ID = 'PAPER_C_FORMAL65_13_MODEL_POINT_20261014'
HORIZONS = {'H1': 1, 'H5_POINT': 5, 'H22_POINT': 22}
SHORT = {'H1': 'H1', 'H5_POINT': 'H5', 'H22_POINT': 'H22'}
SEEDS = (2026, 2027, 2028)
STAT = ('log_har', 'harq', 'qlike_har', 'garch')
NEURAL = ('c0', 'dle', 'lstm', 'dlinear', 'patchtst', 'itransformer', 'timebridge')
MODELS = STAT + ('xgboost', 'lstm', 'dlinear', 'patchtst', 'itransformer', 'timebridge', 'c0', 'horizonbridge_v1c', 'horizonbridge_hc')
PRIMARY = ('log_mse', 'qlike', 'log_mae', 'log_rmse')
MARKET = {'us_equity_volare': 'US40', 'china_index': 'China20', 'binance_spot': 'Crypto5'}

def sha(p):
    digest = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def hash_object(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def atomic_bytes(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(value); f.flush(); os.fsync(f.fileno()); temp = f.name
    os.replace(temp, p)

def write(p, obj):
    atomic_bytes(p, (json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n').encode())

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def npz(p, **values):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        np.savez_compressed(f, **values); f.flush(); os.fsync(f.fileno()); temp = f.name
    os.replace(temp, p)

def tasks():
    return [dict(model=m, horizon=h, seed=s) for h in HORIZONS for m in MODELS
            for s in ((None,) if m in STAT else SEEDS)]

def task_id(t):
    return f"{t['horizon']}/{t['model']}/seed{t['seed'] if t['seed'] is not None else 'single'}"

def statistics(d, indices):
    x = d.values[indices]
    std = x.std(0).astype(np.float32); std[std < 1e-8] = 1.
    target_std = float(d.target[indices].std())
    assert target_std > 0 and np.isfinite(target_std)
    return SimpleNamespace(feature_mean=x.mean(0).astype(np.float32), feature_std=std,
        q0_mean=float(d.q0[indices].mean()), q0_std=max(float(d.q0[indices].std()), 1e-8),
        target_mean=float(d.target[indices].mean()), target_std=target_std)

def build_support():
    from internal.scripts import full65_refit as base
    data = {}
    metadata = read(OUT / 'preparation/metadata_audit_20261014.json')
    cutoff = min(v['first_global_test_origin'] for v in metadata['horizons'].values())
    expected = {}
    for h, step in HORIZONS.items():
        group = {}
        for a, path in sorted(base.asset_paths(SHORT[h]).items()):
            original, audit = base._read_prefix(SHORT[h], a, path)
            group[a] = SimpleNamespace(asset=a, market=original.market, dataset=h,
                dates=original.dates, target_dates=original.target_end_dates,
                values=original.values, target=original.target,
                q0=.5 * np.log(original.values[:, 13]) - original.values[:, 14],
                eligible=original.train, source_sha=audit['file_sha256'], source=str(path))
            declared = metadata['horizons'][h]['asset_details']
            meta = next(x for x in declared if x['asset'] == a)
            assert meta['sha256'] == audit['file_sha256']
        assert len(group) == 65
        data[h] = group
        expected[h] = metadata['horizons'][h]['declared_split_rows']['TEST']
    assets = sorted(data['H1']); assert all(set(data[h]) == set(assets) for h in HORIZONS)
    common = {}; ordered_dates = set()
    for a in assets:
        candidates = []
        for h in HORIZONS:
            d = data[h][a]
            mask = d.eligible & (np.arange(len(d.dates)) >= 95) & (d.target_dates < cutoff)
            candidates.append(set(d.dates[mask]))
        common[a] = sorted(set.intersection(*candidates))
        assert len(common[a]) >= 150, (a, len(common[a]))
        ordered_dates.update(common[a])
    ordered = sorted(ordered_dates)
    proposed_inner = ordered[int(.85 * (len(ordered) - 1))]
    # Keep >=22 holdout origins for every asset, including shorter TRAIN pools.
    latest_inner = min(origins[-22] for origins in common.values())
    inner = min(proposed_inner, latest_inner)
    earliest_inner = max(max(str(data[h][a].target_dates[int(np.searchsorted(data[h][a].dates, common[a][63]))])
                             for h in HORIZONS) for a in assets)
    assert earliest_inner < inner < cutoff, (earliest_inner, inner, cutoff)
    support = {'first_test_origin': cutoff, 'derived_inner_origin': inner,
               'unclamped_inner_origin': proposed_inner, 'assets': {}, 'test_rows': expected}
    for a in assets:
        maps = {h: {str(t): i for i, t in enumerate(data[h][a].dates)} for h in HORIZONS}
        fit = [t for t in common[a] if max(str(data[h][a].target_dates[maps[h][t]]) for h in HORIZONS) < inner]
        select = [t for t in common[a] if t >= inner]
        assert len(fit) >= 64 and len(select) >= 22, (a, len(fit), len(select))
        support['assets'][a] = {'market': data['H1'][a].market, 'FIT': fit, 'SELECT': select,
                               'FULL': common[a], 'sources': {h: data[h][a].source_sha for h in HORIZONS}}
        for h, step in HORIZONS.items():
            d = data[h][a]
            d.indices = {key: np.asarray([maps[h][t] for t in origins], dtype=np.int64)
                         for key, origins in [('TRAIN', fit), ('SELECT', select), ('FULL', common[a])]}
            assert max(d.target_dates[d.indices['TRAIN']]) < inner <= min(d.dates[d.indices['SELECT']])
            assert max(d.target_dates[d.indices['FULL']]) < cutoff
            # Validate actual POINT endpoints and RV values on all training keys.
            ix = d.indices['FULL']; future = ix + step
            assert np.all(future < len(d.dates))
            assert np.array_equal(d.target_dates[ix], d.dates[future]), (h, a, 't+H mismatch')
            assert np.allclose(d.target[ix], d.values[future, 14], rtol=1e-9, atol=1e-9), (h, a, 'POINT numeric mismatch')
            d.statistics = statistics(d, d.indices['TRAIN'])
    assert Counter_markets(data['H1']) == {'US40': 40, 'China20': 20, 'Crypto5': 5}
    return data, support

def Counter_markets(group):
    result = {}
    for d in group.values():
        key = MARKET[d.market]; result[key] = result.get(key, 0) + 1
    return result

def prepare():
    assert not (OUT / 'protocol.json').exists(), 'Frozen already; resume with existing protocol'
    data, support = build_support()
    WORK.mkdir(parents=True, exist_ok=True)
    atomic_bytes(WORK / 'development_cache.pkl', pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
    write(WORK / 'support_manifest.json', support)
    source_paths = [Path(__file__), ROOT / 'internal/scripts/formal65_train.py', ROOT / 'internal/scripts/formal65_execute.py',
        ROOT / 'internal/scripts/full65_refit.py', ROOT / 'internal/scripts/h22_all_model_control.py',
        ROOT / 'internal/scripts/h22_window_control.py', ROOT / 'internal/scripts/full65_horizonbridge.py',
        ROOT / 'publication_benchmark/easy_batch.py', ROOT / 'internal/scripts/benchmark_refit.py',
        ROOT / 'publication_benchmark/framework.py',
        ROOT / 'models/MSDE_Vol.py', ROOT / 'baselines/timebridge.py', ROOT / 'AGENTS.md', ROOT / 'docs/experiment_protocol.md']
    protocol = {'experiment_id': ID, 'status': 'INTEGRATED_PROTOCOL_AWAITING_SMOKE',
        'approval': 'user 2026-10-14: 不要再想上次的H22一样出错，如果不需要讨论细节，按计划执行吧',
        'data_policy': 'existing09 only; CSV flags and all original TEST keys preserved',
        'assets': 65, 'markets': {'US40': 40, 'China20': 20, 'Crypto5': 5},
        'horizons': HORIZONS, 'models': MODELS, 'seeds': SEEDS, 'tasks': tasks(),
        'window': 96, 'native_statistical_inputs': 'HAR/HARQ1/5/22 and causal full return GARCH',
        'training_support': 'common96-eligible original TRAIN origins across threeH, all labels strictly before earliest TEST; equal supports for all models',
        'epoch_selection': 'TRAIN internal 85% unique-origin boundary, clamped to retain >=22 holdout origins per asset; globally mature FIT labels before holdout',
        'final_refit': 'every base expert refit on all registered mature original TRAIN origins using its TRAIN-internal selected epochs; scalers refit on these origins only',
        'model_reuse': 'model implementations reused; all fitted parameters retrained because exact new support differs from legacy authorities',
        'V1C': 'C0+DLE, two-parameter horizon-monotone router fitted to legal internal holdout predictions',
        'HC': 'V1C plus original bounded market SHIFT and .5 bounded H5 center for H5/H22; none for H1',
        'HC_calibration': 'original FIT/internal holdout formulas; frozen before TEST and carried unchanged across final refit; version transfer limitations disclosed',
        'optimizers': {'shared': 'AdamW lr.001 wd.0001 batch64 clip1; max30, patience6 except original transformer30 fixed selection budget',
                       'timebridge': 'Adam lr.0001 batch32 normalized channel14 MAE, max50 patience10, original decay',
                       'xgboost': 'original300/depth4/lr.03; no earlystop; native seeds'},
        'aggregation': 'per-asset losses, asset equal, then seed loss equal; mean per-asset Log-RMSE; seed sample SD ddof1',
        'metrics_authority': 'publication_benchmark.framework.canonical_metrics + utils.finance_metrics for seven metrics; native level conversion clips log to[-50,50], QLIKE epsilon1e-12; report clip counts',
        'reporting': 'all completed qualified cells, irrespective of HC gains; original TEST development exposure disclosed, no fresh blind claim',
        'budget': {'gpu_workers': 8, 'cpu_workers': 4, 'cpu_threads_per_worker': 2, 'wall_hours': 6,
                   'smoke': 'four assets, limited TRAIN/holdout, one epoch per neural phase and two XGB trees; no TEST'},
        'expected': {'prediction_tasks': 93, 'metric_asset_rows': 6045, 'model_horizon_rows': 39,
                     'mean_metric_cells': 156, 'top_csv_files': 10,
                     'prediction_rows': sum(expected_rows for expected_rows in support['test_rows'].values()) * 31},
        'derived_dates': {'earliest_test_origin': support['first_test_origin'], 'inner_origin': support['derived_inner_origin']},
        'support_sha256': sha(WORK / 'support_manifest.json'), 'cache_sha256': sha(WORK / 'development_cache.pkl'),
        'sources': {str(p.relative_to(ROOT)): sha(p) for p in source_paths}}
    write(OUT / 'preparation/protocol_draft.json', protocol)
    write(OUT / 'preparation/support_preflight.json', {'status': 'PASS', 'source_test_numeric_read': False,
        'assets': 65, 'common_full_rows_per_horizon': sum(len(v['FULL']) for v in support['assets'].values()),
        'fit_rows': sum(len(v['FIT']) for v in support['assets'].values()),
        'holdout_rows': sum(len(v['SELECT']) for v in support['assets'].values()),
        'derived_dates': protocol['derived_dates'], 'support_sha256': protocol['support_sha256'],
        'actual_t_plus_H_and_numeric_POINT_on_full_train_checked': True})
    return protocol

def check(frozen=True):
    p = OUT / ('protocol.json' if frozen else 'preparation/protocol_draft.json')
    protocol = read(p)
    assert protocol['experiment_id'] == ID
    assert sha(WORK / 'development_cache.pkl') == protocol['cache_sha256']
    assert sha(WORK / 'support_manifest.json') == protocol['support_sha256']
    for path, expected in protocol['sources'].items():
        assert sha(ROOT / path) == expected, ('Source changed after protocol registration', path)
    return protocol

def load(horizon, phase, smoke=False):
    with (WORK / 'development_cache.pkl').open('rb') as f:
        group = pickle.load(f)[horizon]
    if smoke:
        group = {a: group[a] for a in ('AAPL', 'CSI300', 'CSI1000', 'BTCUSDT')}
    for d in group.values():
        if smoke:
            d.indices['TRAIN'] = d.indices['TRAIN'][-64:]
            d.indices['SELECT'] = d.indices['SELECT'][:24]
            d.indices['FULL'] = d.indices['FULL'][-128:]
        selected = d.indices['TRAIN'] if phase == 'selection' else d.indices['FULL']
        d.statistics = statistics(d, selected)
        d.indices['TRAIN'] = selected
        d.indices['EVAL'] = d.indices['SELECT']
    return group

def fit_dir(h, model, seed, smoke=False, chunk=-1):
    p = WORK / ('smoke' if smoke else 'fits') / h / f'seed{seed}' / model
    return p / f'chunk{chunk}' if chunk >= 0 else p

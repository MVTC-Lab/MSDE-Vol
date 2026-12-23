"""Preparation and guarded single-run adapter for SOURCE_SPEC_V1. No auto launch."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import csv
import gzip
import hashlib
import json
import resource
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from internal.scripts import msde_china_us_harx as core

IDEA = 'H22_CHINA_CAUSAL_US_INPUT_DESIGN_0'
EXPERIMENT = 'MSDE_CHINA_US_HARX_H22_0'
DESIGN = Path('research_context/china_next_candidate_20261028')
OUT = Path('final_index/final_main_65asset_test/analysis/msde_china_us_harx_h22_20261028')
SUPPORT = Path('final_index/final_main_65asset_test/analysis/fixed65_fullsplit_integration_20261016/support_plan.json')
CURRENT = Path('final_index/final_main_65asset_test/analysis/msde_vol_all_h_20261027')
SUPPORT_SHA = 'd061cb7b3e7484898a3f32be50ee91f739cb4d16ebadeb8cf89510a5d281a31e'
METRICS = ('log_mse', 'qlike', 'log_mae', 'log_rmse')
CAPS = dict(OLS_initializations=20, joint_fits=5, Newton_iterations=1500,
            joint_evaluations=63025, native_exports=100)
COMPUTE = dict(cpu_threads=2, gpus=0, rss_GiB=4, main_wall_seconds=600, independent_audit_seconds=600)
M2_RUNS = {2026: 'h22_frozen_pool_continuation_20261020',
           2027: 'h22_m2_seed_replication_20261020',
           2028: 'h22_m2_seed_replication_seed2028_20261020'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('empty report')
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def plan(root=ROOT):
    if sha(root/SUPPORT) != SUPPORT_SHA:
        raise ValueError('original support SHA changed')
    return read(root/SUPPORT)['horizons']['H22_POINT']


def split_keys(hp, role):
    """Use the existing flag interpreter; pinned indices must equal full original support."""
    from internal.scripts.fixed65_fullsplit import read_support
    if role not in ('TRAIN', 'VAL', 'TEST'):
        raise ValueError('original split role')
    keys = []
    for source in sorted(hp['sources'], key=lambda s: s['asset']):
        if source['market'] != 'china_index':
            continue
        support = read_support(Path(source['path']), 'H22_POINT')
        ix = sorted({j for c in hp['cohorts'] for j in c[role+'_indices'].get(source['asset'], [])})
        original = {k.row_index: k for k in support.usable[role]}
        if ix != sorted(original):
            raise ValueError('full China support cannot be dropped')
        for j in ix:
            k = original[j]
            keys.append(dict(asset=source['asset'], market='china_index', origin=str(k.origin),
                             target_date=str(k.target_date), row_index=j))
    if len(keys) != {'TRAIN': 25180, 'VAL': 3520, 'TEST': 7440}[role]:
        raise ValueError('original China count changed')
    return keys


def observations(hp, cutoff):
    groups = {'china_index': {}, 'us_equity_volare': {}}
    for source in hp['sources']:
        if source['market'] not in groups:
            continue
        path = Path(source['path'])
        if sha(path) != source['sha256']:
            raise ValueError('original source changed')
        dates, rv, returns = [], [], []
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                dates.append(row['date'])
                # Never convert any target. Later observations remain inert NaNs.
                for name, values in [('current_log_rv', rv), ('daily_return', returns)]:
                    try:
                        values.append(float(row[name]) if row['date'] <= cutoff else np.nan)
                    except (ValueError, TypeError):
                        values.append(np.nan)
        groups[source['market']][source['asset']] = core.Observations(
            np.asarray(dates), np.asarray(rv), np.asarray(returns))
    if tuple(map(len, (groups['china_index'], groups['us_equity_volare']))) != (20, 40):
        raise ValueError('fixed source universes')
    return groups['china_index'], groups['us_equity_volare']


def labels_and_quality(hp, keys, *, role, sealed=False):
    if role == 'TEST' and not sealed:
        raise PermissionError('TEST numeric labels require all-state seal')
    from internal.data_provider.data_loader import FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS
    quality_columns = list(FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS)
    lookup = {}
    for source in hp['sources']:
        wanted = {r['row_index'] for r in keys if r['asset'] == source['asset']}
        if not wanted:
            continue
        with Path(source['path']).open(encoding='utf-8-sig', newline='') as f:
            for j, row in enumerate(csv.DictReader(f)):
                if j not in wanted:
                    continue
                if row[{'TRAIN': 'use_for_train', 'VAL': 'use_for_validation', 'TEST': 'use_for_test'}[role]] != '1' or row['context_only'] != '0':
                    raise ValueError('original role changed')
                lookup[source['asset'], j] = (float(row['target']), {k: row[k] for k in quality_columns})
    y = np.asarray([lookup[k['asset'], k['row_index']][0] for k in keys])
    if not np.isfinite(y).all():
        raise ValueError('nonfinite target')
    return y, [lookup[k['asset'], k['row_index']][1] for k in keys]


def key(row):
    return row['asset'], row['origin'], row['target_date'], int(row['row_index'])


def prior_rows(root, role, *, sealed=False):
    if role == 'TEST' and not sealed:
        raise PermissionError('saved TEST evaluation requires all-state seal')
    groups = {s: [] for s in (2026, 2027, 2028)}
    with gzip.open(root/CURRENT/'predictions_VAL_TEST.csv.gz', 'rt', encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['horizon'] == 'H22_POINT' and r['split'] == role:
                groups[int(r['seed'])].append(r)
    count = {'VAL': 15010, 'TEST': 31240}[role]
    if any(len(v) != count or len({key(r) for r in v}) != count for v in groups.values()):
        raise ValueError('current full65 reference support')
    return groups


def native(directory, keys, y, prediction, quality, *, arm, state, protocol_sha, smoke=False):
    """Existing standard seven-metric writer; statistical state, no fake checkpoint/history."""
    import pandas as pd
    from internal.scripts.run_finance_baseline import _write_results
    from internal.utils.finance_metrics import log_rv_to_rv
    from internal.utils.finance_result_registry import validate_finance_result_directory, build_summary_row, upsert_summary_row
    for asset in sorted({k['asset'] for k in keys}):
        use = np.asarray([i for i, k in enumerate(keys) if k['asset'] == asset])
        part = [keys[i] for i in use]; result = directory/arm/asset
        result.mkdir(parents=True, exist_ok=False)
        identity = f'{EXPERIMENT}/{"SMOKE" if smoke else "H22_POINT"}/{arm}/{asset}'
        cfg = dict(run_id=identity, setting=identity, model=arm, asset=asset, market='china_index',
                   timestamp=datetime.now(timezone.utc).isoformat(), data_version='09',
                   run_type='SMOKE' if smoke else 'BASELINE', horizon=22, forecast_horizon=22, pred_len=22,
                   seed=2026, deterministic_shared=True, actual_fit_count=1, seq_len=96, effective_history=22,
                   label_len='', enc_in=1, d_model='', n_heads='', batch_size='', learning_rate='',
                   train_epochs='', patience='', results_path=str(directory.parent/'native_registry'),
                   protocol_sha256=protocol_sha, target_definition='single logRV[t+22], direct scalar output',
                   run_command='python -m internal.scripts.msde_china_us_harx_run --run', refit_after_selection=False)
        _write_results(str(result), cfg, np.asarray([k['target_date'] for k in part]),
                       np.asarray(prediction)[use], y[use], log_rv_to_rv(y[use]),
                       pd.DataFrame([quality[i] for i in use]))
        cfg['pred_len'] = 1; write(result/'config.json', cfg)
        write(result/'model_state.json', state)
        (result/'console.log').write_text('Fixed statistical readout; no postselection fitting.\n', encoding='utf-8')
        validate_finance_result_directory(str(result))
        record = build_summary_row(str(result), status='SMOKE' if smoke else 'EVALUATED_FIXED_STATE')
        record['horizon'] = 22
        upsert_summary_row(str(directory.parent/'native_registry/finance/summary_metrics.csv'), record)


class Budget:
    def __init__(self):
        self.start = time.monotonic(); self.counts = {k: 0 for k in CAPS}

    def check(self):
        if time.monotonic()-self.start > COMPUTE['main_wall_seconds']:
            raise TimeoutError('wall budget')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2) > COMPUTE['rss_GiB']:
            raise MemoryError('RSS budget')

    def event(self, name, amount):
        self.check()
        if name not in CAPS or amount < 0 or self.counts[name]+amount > CAPS[name]:
            raise RuntimeError('budget event limit '+name)
        self.counts[name] += amount


def require_approval(out):
    a = read(out/'approval.json')
    if (a.get('approved') is not True or a.get('protocol_sha256') != sha(out/'protocol.json')
            or a.get('caps') != CAPS or a.get('compute') != COMPUTE):
        raise PermissionError('explicit approval must match this exact protocol and budget')


def verify_seal(out):
    seal = read(out/'pretest_seal.json')
    if set(seal['states']) != set(core.ARMS) or seal['protocol_sha256'] != sha(out/'protocol.json'):
        raise ValueError('all five states must be sealed')
    for arm, h in seal['states'].items():
        if sha(out/'states'/f'{arm}.json') != h:
            raise ValueError('sealed state changed')
    return seal


def prepare(root=ROOT):
    out = root/OUT
    if (out/'protocol.json').exists():
        raise FileExistsError('preserve prepared protocol')
    gate = read(root/'research_state/decisions'/f'{IDEA}-gate.yaml')
    if gate['decision'] != 'PROTOTYPE':
        raise PermissionError('PROTOTYPE design required')
    source = read(root/DESIGN/'spec_v1/SOURCE_QUALIFICATION.json')['source_sha256']
    paths = list(source) + [str(CURRENT/'predictions_VAL_TEST.csv.gz'), str(CURRENT/'metrics_by_seed.csv'),
        str(CURRENT/'metrics_assets.csv'), 'configs/msde_vol/current.json', 'configs/msde_vol/crypto_signed_all_h_v2.json',
        str(DESIGN/'spec_v1/EXECUTION_SPEC_ZH.md'), str(DESIGN/'spec_v1/review/INDEPENDENT_REVIEW.json'),
        'internal/scripts/msde_china_us_harx.py', 'internal/scripts/msde_china_us_harx_run.py',
        'tests/test_msde_china_us_harx.py', str(DESIGN/'engineering/engineering.py'),
        'internal/scripts/run_finance_baseline.py', 'internal/utils/finance_metrics.py', 'internal/utils/finance_result_registry.py',
        'internal/scripts/fixed65_fullsplit.py', 'baselines/log_har.py']
    paths += [f'research_state/paper_c/{name}/{file}' for name in M2_RUNS.values()
              for file in ('metrics_overall.csv', 'metrics_markets.csv')]
    sources = {p: sha(root/p) for p in sorted(set(paths))}
    for p, h in source.items():
        if sources[p] != h:
            raise ValueError('qualified source changed')
    check = read(root/DESIGN/'engineering/ENGINEERING_CHECKS.json')
    if check['status'] != 'PASS':
        raise PermissionError('engineering checks required')
    protocol = dict(schema='msde_china_us_harx_protocol_v1', experiment_id=EXPERIMENT,
                    idea_id=IDEA, status='PREPARED_NOT_EXECUTED', arms=list(core.ARMS), primary='US_INTERACT',
                    support_sha256=SUPPORT_SHA, sources=sources, caps=CAPS, compute=COMPUTE,
                    specification=str(DESIGN/'spec_v1/EXECUTION_SPEC_ZH.md'), engineering=check,
                    current_model_unchanged=True, fixed_full_support=True, no_automatic_retry=True)
    write(out/'protocol.json', protocol)
    manifest = read(root/DESIGN/'spec_v1/experiment-manifest.draft.json')
    manifest.update(experiment_id=EXPERIMENT, stage='ENGINEERING_PREPARED', status='PREPARED_NOT_EXECUTED',
                    protocol_sha256=sha(out/'protocol.json'), result_directory=str(OUT))
    manifest['approval'].update(candidate_code_change=True, full_run=False, final_test=False,
                               code_change_basis='User: 继续吧 following isolated integration/smoke plan')
    manifest['commands'] = dict(smoke='python -m unittest tests.test_msde_china_us_harx',
                                validation='full original VAL after TRAIN-only convergence',
                                full='python -m internal.scripts.msde_china_us_harx_run --supervise (requires approval.json)')
    manifest['unresolved'] = ['No actual financial candidate fit or new TEST scoring.',
        'Input vintage/release times unknown; retrospective benchmark only.',
        'Foreign information and interaction skill unverified.']
    write(root/'experiments/manifests'/f'{EXPERIMENT}.json', manifest)
    return dict(protocol_sha256=sha(out/'protocol.json'), sources=len(sources), caps=CAPS, compute=COMPUTE)


def score_rows(rows):
    from publication_benchmark.framework import canonical_metrics
    parts, markets = {}, {}
    for r in rows:
        parts.setdefault(r['asset'], []).append((float(r['prediction']), float(r['target'])))
        markets[r['asset']] = r['market']
    scores = {a: canonical_metrics([p for p, y in v], [y for p, y in v]) for a, v in parts.items()}
    scopes = {s: [a for a in scores if s == 'ALL65' or markets[a] == s]
              for s in ('ALL65', 'china_index', 'us_equity_volare', 'binance_spot')}
    return scores, {s: {m: float(np.mean([scores[a][m] for a in names])) for m in METRICS}
                    for s, names in scopes.items()}


def frozen_comparisons(root, out, scope_rows):
    """Copy sealed baseline metrics after evaluation; never refit external models."""
    refs = []
    with (root/CURRENT/'metrics_by_seed.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['horizon'] == 'H22_POINT':
                refs.append(dict(split=r['split'], scope=r['scope'], model=r['model'], seed=int(r['seed']),
                                 **{m: float(r[m]) for m in METRICS}))
    for seed, name in M2_RUNS.items():
        for filename, scope_column in [('metrics_overall.csv', None), ('metrics_markets.csv', 'market')]:
            with (root/'research_state/paper_c'/name/filename).open(encoding='utf-8-sig', newline='') as f:
                for r in csv.DictReader(f):
                    if r['model'] == 'M2':
                        refs.append(dict(split='TEST', scope=r[scope_column] if scope_column else 'ALL65',
                                         model='original_M2', seed=seed, **{m: float(r[m]) for m in METRICS}))
    csv_write(out/'frozen_reference_metrics.csv', refs)
    changes = []
    for role, scope, model in sorted({(r['split'], r['scope'], r['model']) for r in refs}):
        values = [r for r in refs if (r['split'], r['scope'], r['model']) == (role, scope, model)]
        reference = {m: np.mean([r[m] for r in values]) for m in METRICS}
        for arm in core.ARMS:
            candidate = [r for r in scope_rows if (r['split'], r['scope'], r['model']) == (role, scope, arm)]
            changes.append(dict(split=role, scope=scope, model=arm, reference=model,
                **{m+'_improvement_pct': float(100*(reference[m]-np.mean([r[m] for r in candidate]))/reference[m]) for m in METRICS}))
    csv_write(out/'comparison_references.csv', changes)


def evaluate(root, hp, out, models, budget):
    verify_seal(out)
    asset_rows, scope_rows, clips = [], [], []
    fields = ['horizon', 'split', 'seed', 'model', 'asset', 'market', 'origin', 'target_date', 'row_index', 'target', 'prediction']
    with gzip.open(out/'predictions_VAL_TEST.csv.gz', 'xt', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fields); writer.writeheader()
        for role in ('VAL', 'TEST'):
            budget.check(); keys = split_keys(hp, role)
            cn, us = observations(hp, max(k['origin'] for k in keys))
            features = core.make_features(keys, cn, us)
            y, quality = labels_and_quality(hp, keys, role=role, sealed=True)
            reference = prior_rows(root, role, sealed=True)
            lookup = {key(k): i for i, k in enumerate(keys)}
            predictions = {arm: model.predict(features) for arm, model in models.items()}
            for arm, p in predictions.items():
                clips.append(dict(split=role, model=arm, prediction_domain_clip_rows=int(np.count_nonzero((p < core.LOG_EPS) | (p > 50.))),
                                  target_domain_clip_rows=int(np.count_nonzero((y < core.LOG_EPS) | (y > 50.)))))
                if role == 'TEST':
                    budget.event('native_exports', 20)
                    native(out/'native_TEST', keys, y, p, quality, arm=arm,
                           state=models[arm].state(), protocol_sha=sha(out/'protocol.json'))
                    budget.check()
            for seed, original in reference.items():
                if {key(r) for r in original if r['market'] == 'china_index'} != set(lookup):
                    raise ValueError('China/current key mismatch')
                for r in original:
                    if key(r) in lookup and abs(float(r['target'])-y[lookup[key(r)]]) > 1e-10:
                        raise ValueError('current China target mismatch')
                for arm in ('CURRENT', *core.ARMS):
                    rows = []
                    for r in original:
                        p = (predictions[arm][lookup[key(r)]] if arm != 'CURRENT' and key(r) in lookup
                             else float(r['prediction']))
                        rows.append(dict(horizon='H22_POINT', split=role, seed=seed, model=arm,
                                         **{k: r[k] for k in fields[4:-1]}, prediction=float(p)))
                    writer.writerows(rows)
                    assets, scopes = score_rows(rows)
                    market = {r['asset']: r['market'] for r in rows}
                    asset_rows.extend(dict(horizon='H22_POINT', split=role, seed=seed, model=arm, asset=a,
                                           market=market[a], **v) for a, v in assets.items())
                    scope_rows.extend(dict(horizon='H22_POINT', split=role, seed=seed, model=arm, scope=s, **v)
                                      for s, v in scopes.items())
                    budget.check()
            print(json.dumps(dict(stage='evaluated', split=role, counts=budget.counts)), flush=True)
    csv_write(out/'metrics_assets.csv', asset_rows); csv_write(out/'metrics_scopes.csv', scope_rows)
    csv_write(out/'domain_checks.csv', clips)
    changes, mean_rows = [], []
    index = {(r['split'], r['scope'], r['model'], r['seed']): r for r in scope_rows}
    for role in ('VAL', 'TEST'):
        for scope in ('ALL65', 'china_index', 'us_equity_volare', 'binance_spot'):
            means = {}
            for arm in ('CURRENT', *core.ARMS):
                vals = [index[role, scope, arm, s] for s in (2026, 2027, 2028)]
                deterministic_scope = scope == 'china_index' and arm != 'CURRENT'
                if deterministic_scope and any(max(v[m] for v in vals)-min(v[m] for v in vals) > 1e-12 for m in METRICS):
                    raise ValueError('one deterministic China state changed across system seeds')
                means[arm] = {m: float(vals[0][m] if deterministic_scope else np.mean([v[m] for v in vals])) for m in METRICS}
                mean_rows.append(dict(split=role, scope=scope, model=arm,
                    system_seed_count=3, independent_seed_count=1 if deterministic_scope else 3,
                    deterministic_scope=deterministic_scope, new_China_fit_count=0 if arm == 'CURRENT' else 1,
                    **{k: value for m in METRICS for k, value in [(m+'_mean', means[arm][m]),
                         (m+'_std', 0. if deterministic_scope else float(np.std([v[m] for v in vals], ddof=1)))]}))
            for arm in core.ARMS:
                changes.append(dict(split=role, scope=scope, model=arm,
                    **{m+'_improvement_pct': 100*(means['CURRENT'][m]-means[arm][m])/means['CURRENT'][m] for m in METRICS}))
    csv_write(out/'metrics_mean_sd.csv', mean_rows); csv_write(out/'comparison_current.csv', changes)
    frozen_comparisons(root, out, scope_rows)
    gates = {}
    for role in ('VAL', 'TEST'):
        own = index[role, 'china_index', 'US_INTERACT', 2026]
        current_mean = {m: np.mean([index[role, 'china_index', 'CURRENT', s][m] for s in (2026, 2027, 2028)]) for m in METRICS}
        point = all(index[role, scope, 'US_INTERACT', s][m] <= index[role, scope, 'CURRENT', s][m]*(1+1e-6)
                    for scope in ('china_index', 'ALL65') for s in (2026, 2027, 2028) for m in ('log_mse', 'log_mae', 'log_rmse'))
        def beats(arm):
            ref = index[role, 'china_index', arm, 2026]
            return bool(own['qlike'] <= ref['qlike']*(1-.001) and all(own[m] <= ref[m]*(1+1e-6) for m in ('log_mse', 'log_mae', 'log_rmse')))
        domain = all(r['prediction_domain_clip_rows'] == r['target_domain_clip_rows'] == 0 for r in clips if r['split'] == role and r['model'] == 'US_INTERACT')
        gates[role] = dict(practical=bool(domain and point and own['qlike'] <= current_mean['qlike']*.99),
                           point_protection=bool(point), domain=domain,
                           foreign_information=beats('LOCAL_JOINT') and beats('CHINA_INTERACT'),
                           interaction=beats('US_ADD'), freshness=beats('US_OLD5_INTERACT'))
    write(out/'RESULT_STATUS.json', dict(technical_status='COMPLETE_PENDING_INDEPENDENT_REVIEW', gates=gates,
        scientific_status='MEETS_PREDECLARED_PRACTICAL_GATES' if all(g['practical'] for g in gates.values()) else 'PRACTICAL_GATE_NOT_MET',
        China_deterministic_fits_per_arm=1, full_system_seed_count=3, current_model_changed=False,
        caveats=['Repeated TEST development exposure.', 'No historic release/vintage certification.',
                 'Mechanism gates are separate from current-model practical performance.']))


def run(root=ROOT):
    out = root/OUT; require_approval(out)
    with (out/'execution_started.json').open('x') as f:
        json.dump(dict(pid=os.getpid(), timestamp=datetime.now(timezone.utc).isoformat()), f)
    budget = Budget()
    def alarm(*args):
        raise TimeoutError('hard wall-clock cap')
    signal.signal(signal.SIGALRM, alarm); signal.alarm(COMPUTE['main_wall_seconds'])
    try:
        protocol = read(out/'protocol.json')
        for p, h in protocol['sources'].items():
            if sha(root/p) != h:
                raise ValueError('sealed source changed: '+p)
        hp = plan(root); keys = split_keys(hp, 'TRAIN')
        cn, us = observations(hp, max(k['origin'] for k in keys))
        features = core.make_features(keys, cn, us); y, _ = labels_and_quality(hp, keys, role='TRAIN')
        coordinates = core.Coordinates.fit(features); scales = core.persistence_scales(features, y)
        initial = core.fit_local_ols(features, y, budget.event)
        models, states = {}, {}
        for arm in core.ARMS:
            with (out/f'trace_{arm}.jsonl').open('x', encoding='utf-8') as trace_file:
                def trace(item):
                    trace_file.write(json.dumps(item, allow_nan=False)+'\n'); trace_file.flush()
                model = core.JointHARX(arm, coordinates).fit(features, y, scales, initial, event=budget.event, trace=trace)
            write(out/'states'/f'{arm}.json', model.state())
            states[arm] = sha(out/'states'/f'{arm}.json'); models[arm] = model
            print(json.dumps(dict(stage='state_complete', arm=arm, counters=budget.counts)), flush=True)
        write(out/'pretest_seal.json', dict(states=states, protocol_sha256=sha(out/'protocol.json'),
             timestamp=datetime.now(timezone.utc).isoformat(), counters=budget.counts))
        evaluate(root, hp, out, models, budget)
        write(out/'complete.json', dict(status='COMPLETE_PENDING_INDEPENDENT_REVIEW', counters=budget.counts,
             wall_seconds=time.monotonic()-budget.start, peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2)))
    except BaseException as exc:
        write(out/'failure.json', dict(status='TECHNICAL_FAILURE_OR_TIMEOUT', exception=repr(exc), traceback=traceback.format_exc(), counters=budget.counts))
        raise
    finally:
        signal.alarm(0)


def supervise(root=ROOT):
    out = root/OUT; require_approval(out)
    with (out/'supervisor_started.json').open('x') as f:
        json.dump(dict(pid=os.getpid()), f)
    with (out/'console.log').open('x') as stream:
        process = subprocess.Popen([sys.executable, '-m', 'internal.scripts.msde_china_us_harx_run', '--run'],
                                   cwd=root, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=COMPUTE['main_wall_seconds'])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            code = -1
    write(out/'supervisor_complete.json', dict(returncode=code, worker_pid=process.pid,
          status='COMPLETE' if code == 0 and (out/'complete.json').exists() else 'STOPPED_FAILURE_OR_TIMEOUT', automatic_retry=False))
    if code:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', action='store_true'); parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if sum((args.prepare, args.run, args.supervise)) != 1:
        parser.error('choose one explicit stage')
    if args.prepare:
        print(json.dumps(prepare(), ensure_ascii=False))
    elif args.run:
        run()
    else:
        supervise()

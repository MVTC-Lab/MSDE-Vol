"""Frozen complete Crypto expert path with one C0, two consumers.

State I/O occurs only on explicit construction. No fit, default-entry mutation,
random control model, final-TEST access or production dependency is introduced.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np

from models.MSDE_Vol import bo_predict, hc_prediction
from internal.scripts.msde_crypto_full_expert import ASSETS, HS, SEEDS, finite


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked(root, entry):
    p = (root/entry['path']).resolve()
    if not p.is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('frozen source identity changed: '+entry['path'])
    return p


class FrozenCryptoExperts:
    def __init__(self, root, spec, plan, qualification, *, event=None, allowed_roles=('TRAIN', 'VAL')):
        import torch
        from internal.scripts.fixed65_models import DeepAdapter, load_bundle
        from models.MSDE_Vol import SharedTemporalDecomposition, attach_crypto, attach_dle
        from internal.scripts.formal65_repaired_runtime_compat import require_effective_normalization
        from internal.scripts.msde_crypto_signed_joint_runtime import restore
        self.root = Path(root).resolve()
        self.spec, self.h, self.seed = spec, spec['horizon'], spec['seed']
        self.allowed_roles = tuple(allowed_roles)
        if self.h not in HS or isinstance(self.seed, bool) or self.seed not in SEEDS:
            raise ValueError('explicit H/seed source binding')
        if not self.allowed_roles or not set(self.allowed_roles).issubset({'TRAIN','VAL'}):
            raise PermissionError('engineering adapter permits only TRAIN/VAL; formal TEST needs a separate sealed runner')
        co = next(c for c in plan['horizons'][self.h]['cohorts'] if c['cohort_id'] == spec['crypto_owner'])
        if set(co['evaluation_assets']) != set(ASSETS):
            raise ValueError('canonical Crypto5 owner required')
        self.event = event or (lambda *_: None)
        self.bundle = load_bundle(plan, self.h, spec['crypto_owner'], asset_subset=list(ASSETS))
        self.decomposition = SharedTemporalDecomposition()
        paths = {name: checked(self.root, e) for name, e in spec['cores'].items()}
        pair = spec['cores']['c0']['sha256']+'/'+spec['cores']['dle']['sha256']
        if pair not in qualification:
            raise ValueError('C0/DLE pair lacks original normalization qualification')
        with torch.random.fork_rng(devices=[]):
            self.c0 = DeepAdapter(self.bundle, 'c0', self.seed, 'cpu')
            self.dle = DeepAdapter(self.bundle, 'dle', self.seed, 'cpu')
            self.c0.restore_state(paths['c0'].read_bytes())
            self.dle.restore_state(paths['dle'].read_bytes())
            self.private, record = restore(checked(self.root, spec['private']).read_bytes(), 'cpu')
        require_effective_normalization(self.c0.stats, self.dle.stats)
        attach_dle(self.dle, self.decomposition)
        attach_crypto(self.private, self.decomposition)
        self.private.eval()
        if (record['seed'], record['arm'], tuple(record['assets'])) != (self.seed, 'POS_NEG', ASSETS):
            raise ValueError('matched private state identity')
        self.train_scales = finite(record['train_scales'])
        if self.train_scales.shape != (2,) or min(self.train_scales) <= 0:
            raise ValueError('original persistence TRAIN scales')
        self.cal = read(checked(self.root, spec['calibration']))
        self.bounded = read(checked(self.root, spec['bounded']))
        self.mix = read(checked(self.root, spec['M2']))
        self.head = read(checked(self.root, spec['context_head']))
        if self.cal['seed'] != self.seed or self.h+'/binance_spot' not in self.cal['shifts']:
            raise ValueError('original Crypto HC calibration')
        if (self.head['horizon'], self.head['seed'], self.head['fit_role']) != (self.h, self.seed, 'TRAIN'):
            raise ValueError('context H/seed/TRAIN identity')
        if self.head['source_c0_sha256'] != spec['cores']['c0']['sha256'] or self.head['source_private_sha256'] != spec['private']['sha256']:
            raise ValueError('point/context consumers must use the same matched C0')
        if not set(ASSETS).issubset(self.bounded['assets']) or self.mix['expert_names'] != ['BOUNDED','HC']:
            raise ValueError('original public expert identities')
        if self.h == 'H22_POINT':
            from internal.scripts.h22_joint_asset_error_adapter import check_frozen
            check_frozen(self.bounded)  # Preserve original epoch20 guard.
        self.weights = finite(self.mix['weights']['binance_spot'])
        if self.weights.shape != (2,) or min(self.weights) < 0 or abs(self.weights.sum()-1) > 1e-12:
            raise ValueError('original M2 simplex')

    def enable_approved_test(self, output):
        from internal.scripts.msde_crypto_full_expert_run import require_approval, verify_state_seal
        p = require_approval(Path(output), root=self.root)
        verify_state_seal(Path(output), p)
        key = self.h+'/seed'+str(self.seed)
        if p['tasks'].get(key) != self.spec:
            raise PermissionError('TEST authority belongs to a different source task')
        self.allowed_roles = ('TRAIN', 'VAL', 'TEST')

    def extract(self, queries, *, role):
        import torch
        from internal.scripts import h22_joint_asset_error_adapter as basis
        from internal.scripts import h22_m2_market_average_guard as mix
        from internal.scripts import msde_crypto_context_interaction as context
        if role not in self.allowed_roles:
            raise PermissionError('unapproved role; no final TEST in engineering')
        keys = [(q['asset'], int(q['row_index'])) for q in queries]
        if not keys or keys != sorted(set(keys)) or any(a not in ASSETS for a, _ in keys):
            raise ValueError('canonical unique Crypto queries required')
        for a, ix in keys:
            if ix not in self.bundle.assets[a].indices[role]:
                raise PermissionError('query is outside original '+role)
        raw = np.concatenate([self.bundle.batch(a, [ix for name, ix in keys if name == a])
                              for a in ASSETS if any(name == a for name, _ in keys)]).astype(np.float32)
        if not np.isfinite(raw).all():
            raise ValueError('complete expert inputs must be finite')
        ids = np.array([ASSETS.index(a) for a, _ in keys], np.int64)
        hq = []
        def capture(module, args):
            hq.append(args[0].detach().cpu().numpy().copy())
            self.event('c0_rows', len(args[0]))
        hook = self.c0.net.head.register_forward_pre_hook(capture)
        try:
            with torch.inference_mode():
                cp = finite(self.c0.predict(queries))
        finally:
            hook.remove()
        hq = np.concatenate(hq)
        if hq.shape != (len(keys),33):
            raise ValueError('one matched C0 hidden/q0 record per query')
        with torch.inference_mode():
            dp = finite(self.dle.predict(queries))
        self.event('dle_rows', len(keys))
        hc = finite(hc_prediction(self.cal, self.h, ['binance_spot']*len(keys), cp, dp,
                                  [self.c0.stats[a]['target_std'] for a, _ in keys]))
        histories = {a:raw[ids == ai,:,14].astype(np.float64)
                     for ai,a in enumerate(ASSETS) if np.any(ids == ai)}
        if self.h == 'H22_POINT':
            features = basis.frozen_features(self.bounded, histories)
            values = {a:x[:,:4]@np.asarray(self.bounded['coefficients'][self.bounded['assets'].index(a)])
                      +x[:,4:]@np.asarray(self.bounded['gamma'][self.bounded['market_names'].index('binance_spot')])
                      for a,x in features.items()}
        else:
            values = bo_predict(self.bounded, histories)
        bp = finite(np.concatenate([values[a] for a in ASSETS if a in values]))
        public = bp+self.weights[1]*(hc-bp) if self.h == 'H22_POINT' else mix.predict(
            self.mix, dict(market=np.repeat('binance_spot',len(keys)), bounded=bp, hc=hc))
        seasonal, trend, base = [], [], []
        hooks = [self.private.net.seasonal.register_forward_hook(lambda m,a,v:seasonal.append(v.detach().cpu())),
                 self.private.net.trend.register_forward_hook(lambda m,a,v:trend.append(v.detach().cpu()))]
        try:
            with torch.inference_mode():
                for start in range(0,len(raw),128):
                    x = torch.from_numpy(raw[start:start+128]); aid = torch.from_numpy(ids[start:start+128])
                    value, _ = self.private(x, aid)
                    base.append(value.detach().cpu())
                    self.event('private_rows',len(x))
        finally:
            for hook in hooks:
                hook.remove()
        scale = self.private.feature_std[torch.from_numpy(ids),14].detach().cpu()
        components = np.column_stack(((scale*torch.cat(seasonal)[:,0,0]).numpy().astype(np.float64),
                                      (scale*torch.cat(trend)[:,0,0]).numpy().astype(np.float64)))
        packet = dict(asset_ids=ids, base=torch.cat(base).numpy().astype(np.float64),
                      components=components, valid=np.ones(len(keys),bool),
                      contexts={context.ARMS[0]:hq[:,:32].astype(np.float64)})
        return dict(keys=keys,K=context.predict_head(self.head,packet),U=finite(public),
                    c0=cp,dle=dp,hc=hc,bounded=bp,hq=hq,context_packet=packet)

    def coupled_context_diagnostic(self, packet, weight, *, row=0):
        """One common h perturbed for both consumers; never fit to labels."""
        import copy
        import torch
        from internal.scripts import msde_crypto_context_interaction as context
        ai = int(packet['context_packet']['asset_ids'][row]); asset = ASSETS[ai]
        fs = self.head['features']['statistics'][str(ai)]
        mean, sd = finite(fs['c_mean']), finite(fs['c_std'])
        h = packet['hq'][row,:32].astype(np.float64)
        s = packet['context_packet']['components'][row]
        u = np.tanh((s-finite(fs['component_mean']))/finite(fs['component_std']))
        theta = finite(self.head['theta'])
        gk = (u[0]*theta[:32]+u[1]*theta[32:])*(1-np.tanh((h-mean)/sd)**2)/(4*sd)
        with torch.enable_grad():
            inp = torch.tensor(packet['hq'][row:row+1].copy(), requires_grad=True)
            value = self.c0.net.head(inp)
            gh = torch.autograd.grad(value.sum(), inp)[0][0,:32].detach().numpy().astype(np.float64)
        self.event('point_head_rows',1)
        gate = float(self.cal['gates'][self.h])
        public_factor = float(self.weights[1])*(1-gate)*self.c0.stats[asset]['target_std']
        gu = public_factor*gh
        total = (1-weight)*gk+weight*gu
        col = int(np.argmax(abs(total*sd)))
        probes = np.repeat(packet['hq'][row:row+1],3,axis=0)
        probes[1,col] += .125*sd[col]; probes[2,col] -= .125*sd[col]
        with torch.inference_mode():
            norm = self.c0.net.head(torch.from_numpy(probes)).numpy().reshape(-1).astype(np.float64)
        self.event('point_head_rows',3)
        private_values = []
        for q in probes:
            p = copy.deepcopy(packet['context_packet'])
            p = {k:({arm:v[row:row+1].copy() for arm,v in x.items()} if k=='contexts' else x[row:row+1].copy()) for k,x in p.items()}
            p['contexts'][context.ARMS[0]][0] = q[:32].astype(np.float64)
            private_values.append(float(context.predict_head(self.head,p)[0]))
        dk = np.asarray(private_values)-private_values[0]
        du = public_factor*(norm-norm[0])
        change = (1-weight)*dk+weight*du
        bound = 128*np.finfo(np.float32).eps*abs(weight*public_factor)*max(1.,float(abs(norm).max()))
        bound += 128*np.finfo(float).eps*max(1.,float(abs(packet['K'][row])))
        return dict(coordinate=col,private_jacobian=gk.tolist(),public_jacobian=gu.tolist(),
                    total_jacobian=total.tolist(),weighted_private_change=((1-weight)*dk).tolist(),
                    weighted_public_change=(weight*du).tolist(),total_change=change.tolist(),
                    arithmetic_bound=bound,effective=bool(max(abs(change))>bound),
                    shared_input='same quantized hidden probes supplied to point head and context',
                    lambda_value=float(weight),labels_used=False)

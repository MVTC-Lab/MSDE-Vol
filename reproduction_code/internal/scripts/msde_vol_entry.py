"""Configured frozen65 MSDE-Vol inference, including real US/China predictors.

No training, model selection, prediction-cache provider or import-time I/O.
The scientific manifest and original baseline classes remain compatible.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from internal.scripts.fixed65_models import HCAdapter, load_bundle
from internal.scripts.msde_vol import MSDEVol
from internal.scripts.msde_shared_decomposition_runtime import SharedMSDEVol
from models.MSDE_Vol import bo_predict
from internal.scripts import h22_joint_asset_error_adapter as h22_basis
from internal.scripts import h22_m2_market_average_guard as mix
from models.MSDE_Vol import clock_predict
from internal.scripts import h22_retention_selector as retention
from models.MSDE_Vol import us_design, us_predict, us_raw_features

SCHEMA='msde_frozen65_runtime_v1'
ENTRYPOINT='internal.scripts.msde_vol_entry.load_current'
US_COLUMNS=('rv_current','bipower_variation','jump_variation','upside_rv','downside_rv','daily_return','current_log_rv')


def _json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def checked_path(root, entry):
    root=Path(root).resolve();path=(root/entry['path']).resolve()
    if not path.is_relative_to(root):raise ValueError('registered runtime file outside repository')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=entry['sha256']:raise ValueError('frozen runtime file SHA differs: '+entry['path'])
    return path


class FrozenMarkets:
    """Complete original market paths, all learned state loaded explicitly."""
    def __init__(self, root, config, manifest, horizon, seed):
        self.root,self.config,self.manifest,self.horizon,self.seed=Path(root),config,manifest,horizon,int(seed)
        from tools.support import read_support
        self.plan=read_support(checked_path(self.root,config['support']),config['support'])
        self.hc_factory=None;self.bundles={};self.models={};self.market_states={}
        self.feature_packs={};self.us_observations=None;self.counts={'legacy_rows':0,'HC_rows':0,'bounded_rows':0}

    def attach(self,factory):
        if self.hc_factory is not None:raise RuntimeError('HC provider already installed')
        self.hc_factory=factory
        return self.predict

    def bundle(self,market):
        if market not in self.bundles:
            hp=self.plan['horizons'][self.horizon]
            owner=[co for co in hp['cohorts'] if {self.manifest['asset_markets'][a] for a in co['evaluation_assets']}=={market}]
            if len(owner)!=1:raise ValueError('one registered owner cohort per market')
            co=owner[0]
            self.bundles[market]=load_bundle(self.plan,self.horizon,co['cohort_id'],asset_subset=co['evaluation_assets'])
        return self.bundles[market]

    def windows(self,asset,indices):
        if asset not in self.manifest['asset_markets']:raise ValueError('asset outside registered65')
        market=self.manifest['asset_markets'][asset]
        return self.bundle(market).batch(asset,indices)

    def state(self,market):
        if market not in self.market_states:
            spec=self.config['market_models'][self.horizon+'/'+market]
            core=spec['cores'][str(self.seed)]
            cal=_json(checked_path(self.root,core['calibration']))
            if cal['seed']!=self.seed:raise ValueError('HC seed identity')
            bundle=self.bundle(market)
            if self.hc_factory is None:raise RuntimeError('native/shared HC factory required')
            self.models[market]=self.hc_factory(bundle,cal,
                checked_path(self.root,core['c0']).read_bytes(),checked_path(self.root,core['dle']).read_bytes())
            headspec=spec['heads'][str(self.seed)]
            head=_json(checked_path(self.root,headspec['readout']))
            if market=='china_index':
                selection=_json(checked_path(self.root,headspec['retention']))
                alpha=selection['alpha']
                alpha=float(alpha['alpha'] if isinstance(alpha,dict) else alpha)
                head=dict(beta=head['beta'],alpha=alpha,names=sorted(bundle.assets))
            elif market=='us_equity_volare':
                head=dict(theta=head['theta'],moments=head.get('moments',head.get('preprocessing')))
                if head['moments'] is None:raise ValueError('original US TRAIN moments required')
            else:raise ValueError('private crypto model handled by the original router')
            self.market_states[market]=dict(bounded=_json(checked_path(self.root,spec['bounded'])),
                mix=_json(checked_path(self.root,spec['mixes'][str(self.seed)])),head=head)
        return self.market_states[market]

    def _record(self,market,queries):
        bundle=self.bundle(market);keys=[]
        for q in queries:
            if q['asset'] not in bundle.assets:raise ValueError('query assigned to wrong owner')
            key=bundle.assets[q['asset']].keys.get(int(q['row_index']))
            if key is None:raise ValueError('query outside original registered09 usable origins')
            keys.append(key)
        # Date metadata is used for existing causal lookup only; labels are absent.
        return dict(asset=np.array([k.asset for k in keys]),market=np.repeat(market,len(keys)),
            origin=np.array([k.origin for k in keys]),target_date=np.array([k.target_date for k in keys]),
            row_index=np.array([k.row_index for k in keys],dtype=np.int64))

    def _us_store(self):
        if self.us_observations is None:
            store={}
            for source in self.plan['horizons'][self.horizon]['sources']:
                if source['market']!='us_equity_volare':continue
                path=checked_path(self.root,dict(path=source['path'],sha256=source['sha256']))
                with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
                store[source['asset']]=dict(date=np.array([r['date'][:10] for r in rows]),
                    values=np.array([[float(r[c]) for c in US_COLUMNS] for r in rows]))
            self.us_observations=store
        return self.us_observations

    def _china_pack(self,rec):
        x=np.zeros((len(rec['asset']),6));quality=np.zeros(len(x),dtype=bool)
        spec=self.config['china_features'][self.horizon]
        for asset in sorted(set(rec['asset'])):
            if asset not in self.feature_packs:
                with np.load(checked_path(self.root,spec[asset]),allow_pickle=False) as z:
                    required=('origin','target_date_metadata','row_index','features','quality')
                    data={k:z[k].copy() for k in required}
                identities=list(zip(data['origin'].astype(str),data['target_date_metadata'].astype(str),data['row_index'].astype(int)))
                if len(set(identities))!=len(identities):raise ValueError('duplicate observed CLOCK feature keys')
                self.feature_packs[asset]=(data,dict(zip(identities,range(len(identities)))))
            data,lookup=self.feature_packs[asset];loc=np.flatnonzero(rec['asset']==asset)
            indices=[lookup[str(rec['origin'][i]),str(rec['target_date'][i]),int(rec['row_index'][i])] for i in loc]
            x[loc]=data['features'][indices];quality[loc]=data['quality'][indices]
        return dict(q=quality,CLOCK7=x,record=rec)

    def predict(self,inputs):
        if not inputs:return []
        output=np.empty(len(inputs),dtype=np.float64)
        for market in sorted({self.manifest['asset_markets'][q['asset']] for q in inputs}):
            if market not in ('china_index','us_equity_volare'):raise ValueError('US/China provider only')
            pos=[i for i,q in enumerate(inputs) if self.manifest['asset_markets'][q['asset']]==market]
            queries=[inputs[i] for i in pos];rec=self._record(market,queries);state=self.state(market)
            hc=np.asarray(self.models[market].predict(queries),dtype=np.float64)
            histories={a:self.windows(a,rec['row_index'][rec['asset']==a])[:,:,14].astype(np.float64)
                       for a in sorted(set(rec['asset']))}
            if self.horizon=='H22_POINT':
                # Preserve the adopted H22 frozen-basis arithmetic, including scale placement.
                features=h22_basis.frozen_features(state['bounded'],histories)
                by_asset={}
                for asset,features0 in features.items():
                    s=state['bounded'];ai=s['assets'].index(asset);mi=s['market_names'].index(market)
                    by_asset[asset]=features0[:,:4]@np.asarray(s['coefficients'][ai])+features0[:,4:]@np.asarray(s['gamma'][mi])
            else:by_asset=bo_predict(state['bounded'],histories)
            bp=np.empty(len(queries))
            for asset,value in by_asset.items():bp[rec['asset']==asset]=value
            if self.horizon=='H22_POINT':
                w=np.asarray(state['mix']['weights'][market],float)
                if w.shape!=(2,) or min(w)<0 or abs(w.sum()-1)>1e-12:raise ValueError('original M2 simplex')
                anchor=bp+w[1]*(hc-bp)
            else:anchor=mix.predict(state['mix'],dict(market=rec['market'],bounded=bp,hc=hc))
            head=state['head']
            if market=='china_index':
                endpoint=clock_predict(self._china_pack(rec),anchor,'CLOCK7',head['beta'],head['names'])
                result=retention.blend(anchor,endpoint,head['alpha'])
            else:
                raw=us_raw_features(self._us_store(),rec)
                result=us_predict(anchor,us_design(raw,'COMPOSITION',head['moments']),head['theta'])
            output[pos]=result
            self.counts['HC_rows']+=len(pos);self.counts['bounded_rows']+=len(pos)
        if not np.isfinite(output).all():raise ValueError('nonfinite complete market prediction')
        self.counts['legacy_rows']+=len(inputs)
        return output.tolist()


class ConfiguredMSDEVol:
    """One callable for all65, using original frozen heads and real observations."""
    def __init__(self,runtime_config,horizon,seed,*,repository_root=None,use_shared=True):
        self.root=Path(repository_root or Path(__file__).resolve().parents[2]).resolve()
        self.config=_json(runtime_config) if isinstance(runtime_config,(str,Path)) else runtime_config
        if self.config.get('schema')!=SCHEMA:raise ValueError('frozen65 runtime schema')
        for path,digest in self.config['implementation'].items():
            checked_path(self.root,dict(path=path,sha256=digest))
        manifest=_json(checked_path(self.root,self.config['scientific_config']))
        if horizon not in manifest['horizons'] or seed not in manifest['seeds'] or isinstance(seed,bool):
            raise ValueError('registered horizon/seed required')
        self.provider=FrozenMarkets(self.root,self.config,manifest,horizon,seed)
        self.use_shared=use_shared
        if use_shared:
            self.model=SharedMSDEVol(manifest,horizon,seed,legacy_factory=self.provider.attach,
                windows=self.provider.windows,repository_root=self.root,device='cpu')
        else:
            self.model=MSDEVol(manifest,horizon,seed,legacy_predict=self.provider.attach(HCAdapter),
                windows=self.provider.windows,repository_root=self.root,device='cpu')

    def predict(self,inputs):return self.model.predict(inputs)

    def diagnostics(self):
        return dict(**self.model.diagnostics(),runtime_entrypoint=ENTRYPOINT,
            configured_market_paths=True,provider_counts=dict(self.provider.counts),
            scientific_model_changed=False,new_training=False)


def load_current(horizon,seed,*,repository_root=None):
    """Recommended configured entry. Legacy MSDEVol class remains unchanged."""
    root=Path(repository_root or Path(__file__).resolve().parents[2]).resolve()
    pointer=_json(root/'configs/msde_vol/current.json');runtime=pointer.get('runtime')
    if not runtime or runtime.get('entrypoint')!=ENTRYPOINT:raise ValueError('configured runtime has not been adopted')
    checked_path(root,dict(path=pointer['config'],sha256=pointer['sha256']))
    config=_json(checked_path(root,runtime))
    if config['scientific_config']!={'path':pointer['config'],'sha256':pointer['sha256']}:
        raise ValueError('runtime bound to another scientific model')
    return ConfiguredMSDEVol(config,horizon,seed,repository_root=root)

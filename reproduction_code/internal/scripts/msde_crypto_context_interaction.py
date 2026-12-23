"""Isolated frozen-C0/crypto interaction candidate. No import-time data access.

Only the64-coefficient readout is estimated. Baseline models and current entry
are unchanged. All data-dependent normalization has an explicit TRAIN role.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import torch
from scipy.optimize import Bounds,LinearConstraint,minimize

from internal.scripts.msde_crypto_signed_joint import ASSETS,LOG_EPS
from internal.scripts.msde_crypto_signed_joint_runtime import restore
from internal.scripts.fixed65_models import DeepAdapter
from models.MSDE_Vol import SharedTemporalDecomposition, attach_crypto
from internal.scripts.h22_china_intraday_core import ArtificialReadout

ARMS=('CONTEXT_INTERACTION','RANDOM_CONTEXT','RAW_CONTEXT')
SCHEMA='msde_crypto_context_interaction_v1'
RADIUS=.15
STD_FLOOR=1e-6
MAX_CALLS=6002
MAX_ITER=500


def finite(x):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError('nonfinite required numeric values')
    return x


def ids_checked(ids,n,*,all_assets=False):
    ids=np.asarray(ids)
    if ids.shape!=(n,) or ids.dtype.kind not in 'iu' or np.any((ids<0)|(ids>=len(ASSETS))):
        raise ValueError('canonical five-coin integer asset IDs required')
    if all_assets and set(ids.tolist())!=set(range(5)):raise ValueError('complete five-coin TRAIN support required')
    return ids.astype(np.int64,copy=False)


def arrays_digest(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        a=v.detach().cpu().contiguous().numpy();h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


class FrozenFeatures:
    """Actual frozen source modules, with original flags and affine operations."""
    def __init__(self,private,c0_net,c0_statistics,seed,*,decomposition=None,event=None):
        from models.MSDE_Vol import C0
        if private.arm!='POS_NEG' or not isinstance(c0_net,C0):raise ValueError('original adopted sources required')
        self.event=event or (lambda *_:None);self.seed=int(seed)
        installed=getattr(private.net,'decomposition',None)
        self.component=decomposition if decomposition is not None else (installed if isinstance(installed,SharedTemporalDecomposition) else SharedTemporalDecomposition())
        self.private=attach_crypto(private,self.component).eval();self.c0=c0_net.eval()
        self.stats=copy.deepcopy(c0_statistics)
        for name in ASSETS:
            s=self.stats[name];mu,sd=finite(s['feature_mean']),finite(s['feature_std'])
            if mu.shape!=(15,) or sd.shape!=(15,) or np.any(sd<=0):raise ValueError('original C0 coordinates')
        # Randomness does not alter the restored source model or caller RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed+1000003);self.random=C0().eval()
        self.random_sha256=arrays_digest(self.random)

    @classmethod
    def from_payloads(cls,private_payload,c0_payload,seed,**kwargs):
        with torch.random.fork_rng(devices=[]):
            private,record=restore(private_payload,'cpu')
            c0=DeepAdapter(None,'c0',seed,'cpu');c0.restore_state(c0_payload)
        if record['seed']!=seed or record['arm']!='POS_NEG':raise ValueError('private source seed/arm')
        obj=cls(private,c0.net,c0.stats,seed,**kwargs)
        obj.train_scales=tuple(float(x) for x in record['train_scales'])
        if len(obj.train_scales)!=2 or min(obj.train_scales)<=0 or not np.isfinite(obj.train_scales).all():
            raise ValueError('frozen persistence TRAIN scales')
        return obj

    def extract(self,raw,asset_ids):
        raw=np.asarray(raw)
        if raw.dtype!=np.float32 or raw.ndim!=3 or raw.shape[1:]!=(96,15) or not len(raw):
            raise ValueError('original float32 Nx96x15 windows required')
        ids=ids_checked(asset_ids,len(raw))
        if not np.isfinite(raw[:,:,14]).all():raise ValueError('private RV history unavailable')
        valid=np.isfinite(raw).all(axis=(1,2))
        seasonal=[];trend=[];base=[]
        hooks=[self.private.net.seasonal.register_forward_hook(lambda m,a,o:seasonal.append(o.detach().cpu())),
               self.private.net.trend.register_forward_hook(lambda m,a,o:trend.append(o.detach().cpu()))]
        try:
            with torch.inference_mode():
                for start in range(0,len(raw),128):
                    xx=torch.from_numpy(raw[start:start+128]);aa=torch.from_numpy(ids[start:start+128])
                    value,_=self.private(xx,aa);base.append(value.detach().cpu())
                    self.event('neural_private_rows',len(xx))
        finally:
            for hook in hooks:hook.remove()
        base=torch.cat(base).numpy().astype(np.float64)
        scale=self.private.feature_std[torch.from_numpy(ids),14].detach().cpu()
        ss=scale*torch.cat(seasonal)[:,0,0];tt=scale*torch.cat(trend)[:,0,0]
        components=np.column_stack((ss.numpy().astype(np.float64),tt.numpy().astype(np.float64)))
        contexts={a:np.zeros((len(raw),32),dtype=np.float64) for a in ARMS}
        with torch.inference_mode():
            for aid,name in enumerate(ASSETS):
                loc=np.flatnonzero((ids==aid)&valid)
                mean=np.asarray(self.stats[name]['feature_mean'],np.float32)
                std=np.asarray(self.stats[name]['feature_std'],np.float32)
                for start in range(0,len(loc),128):
                    at=loc[start:start+128];x=torch.from_numpy((raw[at]-mean)/std)
                    h,_=self.c0.gru(self.c0.input(x));rh,_=self.random.gru(self.random.input(x))
                    contexts[ARMS[0]][at]=h[:,-1].numpy().astype(np.float64)
                    contexts[ARMS[1]][at]=rh[:,-1].numpy().astype(np.float64)
                    z=x.numpy().astype(np.float64);w=z[:,-22:]
                    contexts[ARMS[2]][at]=np.column_stack((z[:,-1],w.mean(1),w[:,:,14].std(1),np.abs(np.diff(w[:,:,14],axis=1)).mean(1)))
                    self.event('neural_c0_rows',len(at));self.event('neural_random_rows',len(at))
        if not np.isfinite(base).all() or not np.isfinite(components).all():raise ArithmeticError('invalid frozen private output')
        for c in contexts.values():
            if not np.isfinite(c[valid]).all():raise ArithmeticError('valid input produced invalid frozen context')
        return dict(asset_ids=ids,base=base,components=components,contexts=contexts,valid=valid)


def _mean(x):
    value=x.mean(0);constant=np.all(x==x[:1],axis=0)
    value[constant]=x[0,constant]  # exact constant means, no column selection
    return value


def _moments(x):
    mean=_mean(x);std=x.std(0);return mean,np.where(std<STD_FLOOR,1.,std)


def _packet(packet,arm,*,all_assets=False):
    if arm not in ARMS:raise ValueError('fixed experimental context arm')
    base=finite(packet['base']);n=len(base);ids=ids_checked(packet['asset_ids'],n,all_assets=all_assets)
    c=np.asarray(packet['contexts'][arm],np.float64);st=finite(packet['components']);q=np.asarray(packet['valid'])
    if base.shape!=(n,) or c.shape!=(n,32) or st.shape!=(n,2) or q.shape!=(n,) or q.dtype!=np.bool_:
        raise ValueError('aligned fixed context arrays and observation mask')
    if not np.isfinite(c[q]).all():raise ArithmeticError('context nonfinite on observable input')
    return ids,c,st,q


def fit_feature_state(packet,arm,*,role,event=None):
    if role!='TRAIN':raise PermissionError('context statistics fit only on original TRAIN')
    event=event or (lambda *_:None);ids,c,st,q=_packet(packet,arm,all_assets=True)
    event('feature_statistic_fits',1);event('normalizer_rows',len(ids))
    states={}
    for aid,name in enumerate(ASSETS):
        at=(ids==aid)&q
        if not at.any():raise ValueError('no valid TRAIN context for '+name)
        cc=finite(c[at]);xx=st[at];cm,cs=_moments(cc);sm,sd=_moments(xx)
        z=np.tanh((cc-cm)/cs);pm=_mean(z);phi=(z-pm)/2
        u=np.tanh((xx-sm)/sd);b=np.concatenate((u[:,0,None]*phi,u[:,1,None]*phi),axis=1)
        states[str(aid)]=dict(c_mean=cm.tolist(),c_std=cs.tolist(),phi_mean=pm.tolist(),
            component_mean=sm.tolist(),component_std=sd.tolist(),product_mean=_mean(b).tolist(),valid_rows=int(at.sum()))
    return dict(schema=SCHEMA,arm=arm,fit_role='TRAIN',assets=list(ASSETS),statistics=states)


def feature_matrix(state,packet,*,event=None):
    if state['schema']!=SCHEMA or state['fit_role']!='TRAIN' or state['assets']!=list(ASSETS):
        raise ValueError('fixed training-statistics identity')
    ids,c,st,q=_packet(packet,state['arm']);d=np.zeros((len(ids),64),np.float64)
    for aid in sorted(set(ids.tolist())):
        s=state['statistics'][str(aid)];at=(ids==aid)&q
        cm,cs,pm,sm,sd,bm=[finite(s[k]) for k in ('c_mean','c_std','phi_mean','component_mean','component_std','product_mean')]
        if any(v.shape!=shape for v,shape in zip((cm,cs,pm,sm,sd,bm),((32,),(32,),(32,),(2,),(2,),(64,)))) or min(cs.min(),sd.min())<=0:
            raise ValueError('corrupt feature statistics')
        if not at.any():continue
        phi=(np.tanh((c[at]-cm)/cs)-pm)/2;u=np.tanh((st[at]-sm)/sd)
        b=np.concatenate((u[:,0,None]*phi,u[:,1,None]*phi),axis=1)
        d[at]=(b-bm)/2
    # Unavailable observations stay neutral AFTER every centering operation.
    if not np.isfinite(d).all() or np.max(abs(d))>1+2e-15:raise ArithmeticError('bounded feature contract')
    if event:event('feature_rows',len(d))
    return d


def feature_diagnostics(d):
    d=finite(d);sv=np.linalg.svd(d,compute_uv=False)
    tol=max(d.shape)*np.finfo(float).eps*(sv[0] if len(sv) else 0.)
    return dict(nominal_columns=64,effective_rank=int(np.sum(sv>tol)),
        nonconstant_columns=int(np.sum(np.ptp(d,axis=0)>1e-12)),column_variance=d.var(0).tolist())


def check_domain(base,target=None):
    base=finite(base)
    if base.ndim!=1 or not len(base) or np.any(base-RADIUS<LOG_EPS) or np.any(base+RADIUS>50):
        raise ValueError('entire private plus/minus L1 radius domain must avoid clipping')
    if target is not None:
        y=finite(target)
        if y.shape!=base.shape or np.any((y<LOG_EPS)|(y>50)):raise ValueError('unclipped TRAIN target domain')


class ContextReadout(ArtificialReadout):
    """Same FP64 gap algebra, explicit inherited scales and execution identity."""
    def __init__(self,design,base,target,asset_ids,train_scales,*,scope,event=None):
        if scope not in ('ARTIFICIAL','FINANCIAL'):raise ValueError('explicit readout identity')
        self.scope=scope;self.event=event or (lambda *_:None);self.calls=0
        self.d,self.m,self.y=finite(design),finite(base),finite(target)
        if self.d.shape!=(len(self.m),64) or np.max(abs(self.d))>1+2e-15:raise ValueError('fixed64 bounded design')
        check_domain(self.m,self.y);ids=ids_checked(asset_ids,len(self.m),all_assets=True)
        self.w=np.array([1/(5*np.sum(ids==i)) for i in ids]);self.penalty=np.full(64,.1)
        self.sM,self.sQ=map(float,train_scales)
        if not np.isfinite([self.sM,self.sQ]).all() or min(self.sM,self.sQ)<=0:raise ValueError('positive frozen parent loss scales')

    def evaluate(self,beta):
        if self.calls>=MAX_CALLS:raise RuntimeError('per-readout complete objective-call ceiling')
        self.event('objective_calls',1);self.calls+=1;b=finite(beta)
        if b.shape!=(64,):raise ValueError('theta64')
        e=self.m+self.d@b-self.y;v=np.exp(-e)
        f=.5*np.sum(self.w*e*e)/self.sM+.5*np.sum(self.w*(np.expm1(-e)+e))/self.sQ+.001*np.sum(b*b)
        g=self.d.T@(self.w*(e/self.sM+.5*(1-v)/self.sQ))+.002*b
        if not np.isfinite(f) or not np.isfinite(g).all():raise ArithmeticError('readout nonfinite')
        return float(f),g,None

    def gradient_error_estimate(self,beta):
        self.event('gradient_bound_calls',1)
        return super().gradient_error_estimate(beta)

    def solve(self,*,financial_approved=False):
        if self.scope=='FINANCIAL' and not financial_approved:raise PermissionError('explicit full-run approval required')
        self.event('readout_fits',1);k=64;eye=np.eye(k);zero=np.zeros(k)
        matrix=np.vstack((np.c_[eye,-eye],np.c_[-eye,-eye],np.r_[zero,np.ones(k)]))
        constraints=LinearConstraint(matrix,-np.inf,np.r_[np.zeros(2*k),RADIUS])
        def fg(z):
            f,g,_=self.evaluate(z[:k]);return f,np.r_[g,zero]
        def iteration(z):self.event('readout_iterations',1)
        initial=self.evaluate(zero)[0]
        result=minimize(fg,np.zeros(2*k),jac=True,method='SLSQP',
            bounds=Bounds(np.r_[np.full(k,-RADIUS),zero],np.full(2*k,RADIUS)),
            constraints=constraints,callback=iteration,options=dict(maxiter=MAX_ITER,ftol=1e-12))
        b=finite(result.x[:k]);size=math.fsum(abs(float(x)) for x in b)
        if not result.success or size>RADIUS+1e-9:raise ArithmeticError('readout solver failed: '+str(result.message))
        repaired=bool(size>np.nextafter(RADIUS,0.))
        if repaired:b*=np.nextafter(np.nextafter(RADIUS,0.)/size,0.)
        certificate=self.gap(b,'l1')
        if certificate['gap_upper_estimate']>1e-7 or certificate['objective']>initial+1e-10:
            raise ArithmeticError('readout certificate failed: '+json.dumps(certificate))
        return b,dict(success=True,iterations=int(result.nit),calls=self.calls,scope=self.scope,
            initial_objective=initial,certificate=certificate,feasible_roundoff_repair=repaired)


def predict_head(state,packet,*,event=None):
    theta=finite(state['theta'])
    if theta.shape!=(64,) or math.fsum(abs(float(x)) for x in theta)>RADIUS:
        raise ValueError('feasible frozen theta64 required')
    check_domain(packet['base']);d=feature_matrix(state['features'],packet,event=event)
    result=finite(packet['base'])+d@theta
    if event:event('head_forward_rows',len(result))
    if not np.isfinite(result).all():raise ArithmeticError('nonfinite augmented prediction')
    return result


class ContextAugmentedPredictor:
    """Optional candidate wrapper; original market paths and order preserved."""
    def __init__(self,baseline_predict,windows,extractor,state,*,enabled=False):
        self.baseline_predict,self.windows,self.extractor,self.state=baseline_predict,windows,extractor,state
        self.enabled=enabled
        if enabled and (state.get('seed')!=extractor.seed or state.get('horizon')!='H22_POINT'):
            raise ValueError('candidate head horizon/seed differs from frozen sources')

    def predict(self,inputs):
        original=np.asarray(self.baseline_predict(inputs),np.float64)
        if original.shape!=(len(inputs),) or not np.isfinite(original).all():raise ValueError('baseline output contract')
        if not self.enabled:return original.tolist()
        at=[i for i,q in enumerate(inputs) if q['asset'] in ASSETS]
        if not at:return original.tolist()
        keys=sorted({(inputs[i]['asset'],int(inputs[i]['row_index'])) for i in at})
        raw=[];ids=[]
        for aid,name in enumerate(ASSETS):
            indices=[ix for asset,ix in keys if asset==name]
            if indices:raw.append(self.windows(name,indices));ids.extend([aid]*len(indices))
        packet=self.extractor.extract(np.concatenate(raw).astype(np.float32),np.asarray(ids,np.int64))
        by_key=dict(zip(keys,packet['base']))
        if any(original[i]!=by_key[inputs[i]['asset'],int(inputs[i]['row_index'])] for i in at):
            raise ValueError('restored private numeric path differs from current baseline')
        prediction=dict(zip(keys,predict_head(self.state,packet)))
        for i in at:original[i]=prediction[inputs[i]['asset'],int(inputs[i]['row_index'])]
        return original.tolist()

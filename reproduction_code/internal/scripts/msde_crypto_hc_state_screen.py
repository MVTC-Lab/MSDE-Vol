"""Frozen HC/state interaction screening math. No I/O or work at import."""
from __future__ import annotations
import numpy as np
from internal.scripts import msde_crypto_joint_readout as old

ASSETS=old.ASSETS
ARMS=('HC_BO_STATE','HC_HAR','PRIVATE_STATE')
METRICS=('log_mse','log_rmse','log_mae','qlike')
SCHEMA='hc_bo_interaction_direction_v1'
EPS=np.finfo(float).eps
finite=old.finite


class QualificationFailure(ArithmeticError):
    def __init__(self,message,details):
        super().__init__(message);self.details=details


def authority(role,scope,approved):
    if role!='TRAIN' or scope not in ('ARTIFICIAL','FINANCIAL'):
        raise PermissionError('input and supervised direction estimates require original TRAIN')
    if scope=='FINANCIAL' and not approved:
        raise PermissionError('explicit sealed financial diagnostic budget required')


def validate(packet,basis):
    a=np.asarray(packet['asset']);k,hc,y=[finite(packet[n]) for n in ('K','hc','target')]
    b=finite(basis)
    if k.ndim!=1 or any(v.shape!=k.shape for v in (a,hc,y)) or b.shape!=(len(k),6):
        raise ValueError('aligned scalar cache and original basis6 required')
    if set(a)!=set(ASSETS):raise ValueError('all original Crypto5 assets')
    scale=finite(packet['asset_scale'])
    if scale.shape!=k.shape or np.min(scale)<=0:raise ValueError('positive original per-asset BOUNDED scales')
    for name in ASSETS:
        if not np.all(scale[a==name]==scale[a==name][0]):raise ValueError('frozen asset-specific scale')
    old.domain(k,hc,y)
    return old.inherited.asset_weights(a)


def legacy45(packet,basis):
    a=np.asarray(packet['asset']);b=finite(basis)
    f={name:b[a==name] for name in ASSETS}
    d=old.design(f,a,finite(packet['hc'])-packet['K'],'STATE_HC')
    private_state=np.column_stack([b[:,j]*(a==name) for name in ASSETS for j in (4,5)])
    interaction=np.column_stack([b[:,j]*b[:,t] for j in (1,2,3) for t in (4,5)])
    quadratic=finite(packet['asset_scale'])[:,None]*np.column_stack([b[:,j]*b[:,t] for j in (1,2,3) for t in range(j,4)])
    z=np.column_stack((d,private_state,interaction,quadratic))
    if z.shape!=(len(a),45):raise AssertionError('registered old45 column semantics')
    return finite(z)


def raw_features(packet,basis,means,stds):
    x=finite(basis)[:,[4,5,2,3]]
    normalized=(x-finite(means))/finite(stds)
    k,hc=finite(packet['K']),finite(packet['hc']);delta=hc-k
    return finite(np.column_stack((delta[:,None]*normalized[:,:2],
        delta[:,None]*normalized[:,2:],k[:,None]*normalized[:,:2])))


def residuals(packet,basis,state,*,role):
    if role not in ('TRAIN','VAL'):raise PermissionError('no TEST in this diagnostic')
    if state['schema']!=SCHEMA:raise ValueError('screen input state identity')
    validate(packet,basis)
    f=raw_features(packet,basis,state['means'],state['stds'])
    z=legacy45(packet,basis)/finite(state['z_scale'])
    return finite(f-z@finite(state['projection']))


def fit_inputs(packet,basis,*,role,scope='ARTIFICIAL',approved=False,event=None):
    authority(role,scope,approved);event=event or (lambda *_:None)
    w=validate(packet,basis);b=finite(basis);n=len(w);sw=np.sqrt(w)
    x=b[:,[4,5,2,3]];means=w@x;stds=np.sqrt(w@((x-means)**2))
    tau_sigma=512*EPS*(n+1)*np.maximum(1.,np.sqrt(w@(x*x)))
    if np.any(stds<=tau_sigma):
        raise QualificationFailure('input standard deviation unresolved',dict(stds=stds,tau_sigma=tau_sigma))
    event('normalization_statistics',8)
    z=legacy45(packet,b);event('legacy_basis_rows',n)
    scale=np.sqrt(w@(z*z));tau_z=512*EPS*(n+1)*np.maximum(1.,scale)
    if np.any((scale>0)&(scale<=tau_z)):
        raise QualificationFailure('old column scale unresolved',dict(z_scale=scale,tau_z=tau_z))
    zero=scale==0;scale=scale.copy();scale[zero]=1.
    event('normalization_statistics',45)
    f=raw_features(packet,b,means,stds);event('raw_interaction_rows',3*n)
    a=sw[:,None]*z/scale
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    rcond=512*EPS*max(a.shape);keep=s>rcond*s[0];rank=int(keep.sum())
    if rank==0:raise QualificationFailure('old space has no resolved columns',dict(singular=s,rcond=rcond))
    projection=(vt[keep].T/s[keep])@(u[:,keep].T@(sw[:,None]*f))
    event('projection_solves',1);event('projection_coefficients',270)
    r=finite(f-(z/scale)@projection);event('residual_interaction_rows',3*n)
    condition=float(s[0]/s[keep][-1])
    state=dict(schema=SCHEMA,fit_role='TRAIN_INPUT_ONLY',means=means.tolist(),stds=stds.tolist(),
        tau_sigma=tau_sigma.tolist(),z_scale=scale.tolist(),zero_columns=np.flatnonzero(zero).tolist(),
        z_singular_values=s.tolist(),z_rank=rank,z_condition=condition,rcond=float(rcond),
        projection=projection.tolist(),groups={})
    for i,arm in enumerate(ARMS):
        fs=f[:,2*i:2*i+2];rs=r[:,2*i:2*i+2]
        singular=np.linalg.svd(sw[:,None]*rs,compute_uv=False)
        tau=float(2048*EPS*(n+45)*max(1.,np.linalg.norm(sw[:,None]*fs,2))*(1+condition))
        relative=512*EPS*max(n,2);bound=max(tau,float(relative*singular[0]))
        record=dict(singular_values=singular.tolist(),tau_R=tau,rcond=float(relative),
                    rank=int(np.sum(singular>bound)),acceptance_floor=bound)
        state['groups'][arm]=record
    if any(v['rank']!=2 for v in state['groups'].values()):
        raise QualificationFailure('main/control residual pair not rank2',dict(preprocessor=state))
    return state,r


def estimate_direction(packet,r,state,arm,scales,*,role,scope='ARTIFICIAL',approved=False,event=None):
    authority(role,scope,approved);event=event or (lambda *_:None)
    if arm not in ARMS or state['schema']!=SCHEMA:raise ValueError('registered direction group')
    r=finite(r);w=old.inherited.asset_weights(np.asarray(packet['asset']));n=len(w)
    if r.shape!=(n,2):raise ValueError('two residual feature columns')
    sm,sq=map(float,finite(scales))
    if min(sm,sq)<=0:raise ValueError('original positive TRAIN scales')
    e=finite(packet['K'])-finite(packet['target'])
    with np.errstate(over='raise',invalid='raise'):
        point=e/sm-.5*np.expm1(-e)/sq
        curvature=1/sm+.5*np.exp(-e)/sq
        g=r.T@(w*point);h=r.T@((w*curvature)[:,None]*r)+2e-5*np.eye(2)
    safety=512*EPS*(n+2)*max(1.,float(np.linalg.norm(h,2)))
    lower=float(np.linalg.eigvalsh(h)[0]-safety)
    if lower<=0:raise QualificationFailure('direction Hessian not numerically positive',dict(H=h,g=g,lower=lower))
    event('direction_solves',1);event('direction_coefficients',2);event('train_direction_target_rows',n)
    v=np.linalg.solve(h,-g);d=r@v;rho=float(np.sqrt(w@(d*d)))
    tau=float(state['groups'][arm]['tau_R']*np.linalg.norm(v)+
              512*EPS*(n+2)*max(1.,np.linalg.norm(np.sqrt(w)[:,None]*r,2)*np.linalg.norm(v)))
    record=dict(arm=arm,fit_role='TRAIN_DIRECTION_ONLY',gradient=g.tolist(),Hessian=h.tolist(),
        Hessian_lower=lower,Hessian_safety=float(safety),raw_coefficients=v.tolist(),
        TRAIN_RMS=rho,tau_direction=tau,scales=[sm,sq],parameter_updates=0)
    if not np.isfinite(rho) or rho<=tau:
        raise QualificationFailure('TRAIN direction RMS unresolved',dict(direction=record))
    coefficient=finite(v/rho);d=finite(r@coefficient)
    record.update(unit_coefficients=coefficient.tolist(),unit_TRAIN_RMS=float(np.sqrt(w@(d*d))),
                  TRAIN_J_derivative=float(g@coefficient))
    return record,d


def apply_direction(r,direction,*,role):
    if role not in ('TRAIN','VAL'):raise PermissionError('no TEST direction evaluation')
    if direction['fit_role']!='TRAIN_DIRECTION_ONLY':raise ValueError('fixed original TRAIN direction')
    return finite(finite(r)@finite(direction['unit_coefficients']))


def metric_direction(packet,d,*,role,event=None):
    if role not in ('TRAIN','VAL'):raise PermissionError('no TEST loss derivative')
    event=event or (lambda *_:None);d=finite(d)
    asset=np.asarray(packet['asset']);k,y=finite(packet['K']),finite(packet['target'])
    if d.shape!=k.shape or y.shape!=k.shape or asset.shape!=k.shape:raise ValueError('aligned fixed direction')
    if set(asset)!=set(ASSETS):raise ValueError('exact original Crypto5 coverage')
    old.domain(k,y);e=k-y;records=[]
    for a in ASSETS:
        at=asset==a
        if not np.any(at):raise ValueError('all five original assets')
        er,dr=e[at],d[at];rms=float(np.sqrt(np.mean(er*er)))
        with np.errstate(over='raise',invalid='raise'):
            terms=dict(log_mse=2*er*dr,log_mae=np.where(er==0,abs(dr),np.sign(er)*dr),
                       qlike=-np.expm1(-er)*dr)
            deriv={m:float(np.mean(v)) for m,v in terms.items()}
            mag={m:float(np.mean(abs(v))) for m,v in terms.items()}
            if rms>0:
                deriv['log_rmse']=float(np.mean(er*dr)/rms);mag['log_rmse']=float(np.mean(abs(er*dr))/rms)
            else:deriv['log_rmse']=mag['log_rmse']=float(np.sqrt(np.mean(dr*dr)))
            base=dict(log_mse=float(np.mean(er*er)),log_rmse=rms,log_mae=float(np.mean(abs(er))),
                      qlike=float(np.mean(np.expm1(-er)+er)))
        records.append(dict(asset=a,rows=int(at.sum()),derivatives=deriv,magnitudes=mag,baseline=base,
                            direction_RMS=float(np.sqrt(np.mean(dr*dr)))))
    event('metric_direction_rows',len(d));event('macro_cells',1);event('asset_cells',5)
    macro={m:float(np.mean([v['derivatives'][m] for v in records])) for m in METRICS}
    margin={m:float(512*EPS*(1+len(d))*max(1.,np.mean([v['magnitudes'][m] for v in records]))) for m in METRICS}
    baseline={m:float(np.mean([v['baseline'][m] for v in records])) for m in METRICS}
    w=old.inherited.asset_weights(asset)
    return dict(derivatives=macro,FP64_allowance=margin,baseline=baseline,assets=records,
        direction_RMS=float(np.sqrt(w@(d*d))),
        guard_compatible=bool(all(macro[m]<=margin[m] for m in ('log_mse','log_mae'))),
        Q_improving=bool(macro['qlike'] < -margin['qlike']),
        four_direction_support=bool(macro['qlike'] < -margin['qlike'] and all(macro[m]<=margin[m] for m in METRICS)))


def decide(rows):
    cells={}
    for row in rows:
        key=(row['seed'],row['role'],row['arm'])
        if key in cells:raise ValueError('duplicate direction cell')
        cells[key]=row
    expected={(s,role,arm) for s in (2026,2027,2028) for role in ('TRAIN','VAL') for arm in ARMS}
    if set(cells)!=expected:raise ValueError('all18 registered direction cells required')
    def means(arm):
        selected=[cells[s,'VAL',arm] for s in (2026,2027,2028)]
        return ({m:float(np.mean([r['derivatives'][m] for r in selected])) for m in METRICS},
                {m:float(np.mean([r['FP64_allowance'][m] for r in selected])) for m in METRICS})
    main,tau=means(ARMS[0]);q=main['qlike'] < -tau['qlike']
    four=q and all(main[m]<=tau[m] for m in METRICS)
    seed_support=sum(cells[s,'VAL',ARMS[0]]['four_direction_support'] for s in (2026,2027,2028))
    q_support=sum(cells[s,'VAL',ARMS[0]]['Q_improving'] for s in (2026,2027,2028))
    train_ok=all(cells[s,'TRAIN',ARMS[0]]['guard_compatible'] for s in (2026,2027,2028))
    paired=[]
    for control in ARMS[1:]:
        cm,ct=means(control);difference=main['qlike']-cm['qlike'];margin=tau['qlike']+ct['qlike']
        n=sum(cells[s,'VAL',ARMS[0]]['derivatives']['qlike']-cells[s,'VAL',control]['derivatives']['qlike'] <
              -(cells[s,'VAL',ARMS[0]]['FP64_allowance']['qlike']+cells[s,'VAL',control]['FP64_allowance']['qlike'])
              for s in (2026,2027,2028))
        paired.append(dict(control=control,metric_direction_differences={m:main[m]-cm[m] for m in METRICS},
                           QLIKE_direction_difference=float(difference),FP64_margin=float(margin),
                           supporting_seeds=int(n),supported=bool(difference < -margin and n>=2)))
    controls=all(x['supported'] for x in paired)
    if train_ok and four and seed_support>=2 and controls:status='DIRECTION_SUPPORT_ONLY'
    elif train_ok and q and q_support>=2 and controls:status='TRADEOFF_DIRECTION_ONLY'
    elif not train_ok:status='NO_GO_TRAIN_GUARD_DIRECTION'
    elif not q or q_support<2:status='NO_GO_VAL_DIRECTION'
    else:status='NO_GO_MATCHED_CONTROLS'
    return dict(status=status,main_VAL_direction=main,main_FP64_allowance=tau,TRAIN_guard_compatible=train_ok,
        strict_seed_support=int(seed_support),QLIKE_seed_support=int(q_support),paired_controls=paired,
        automatic_training=False,automatic_adoption=False,
        limits=['Fixed local direction, not finite prediction/TEST performance','Ordinary FP64 allowances, not interval proof or significance',
                'Projection is observed frozen linear-space qualification, not global/causal information proof',
                'PRIVATE_STATE raw F is HC-independent; shared Z residualization can still depend on HC'])

"""Opt-in finite amplitude for an already frozen TRAIN direction. No I/O."""
from __future__ import annotations
import math
import numpy as np
from internal.scripts import msde_crypto_hc_state_screen as screen

ASSETS,ARMS=screen.ASSETS,screen.ARMS
EPS=screen.EPS
GUARD,GAP=1e-8,1e-7
MAX_CALLS=180
LOG_MIN,LOG_MAX=math.log(1e-12),50.
SCHEMA='hc_state_frozen_ray_amplitude_v1'
finite=screen.finite


from models.MSDE_Vol import (
    crypto_reference_columns as old_columns,
    crypto_direction_values as direction_values,
    crypto_state_predict as predict,
)






class ScalarRay:
    def __init__(self,packet,direction_vector,direction,scales,*,role,scope='ARTIFICIAL',approved=False,event=None,trace=None):
        screen.authority(role,scope,approved)
        self.event=event or (lambda *_:None);self.record=trace or (lambda *_:None);self.scope=scope;self.arm=direction['arm']
        self.k,self.y,self.d=map(finite,(packet['K'],packet['target'],direction_vector))
        if self.k.ndim!=1 or self.y.shape!=self.k.shape or self.d.shape!=self.k.shape:
            raise ValueError('aligned original scalar TRAIN packet')
        screen.old.domain(self.k,self.y)
        if set(packet['asset'])!=set(ASSETS):raise ValueError('complete original five assets')
        if direction['fit_role']!='TRAIN_DIRECTION_ONLY':raise ValueError('reuse TRAIN direction')
        self.w=screen.old.inherited.asset_weights(np.asarray(packet['asset']))
        self.scales=finite(scales)
        if self.scales.shape!=(2,) or min(self.scales)<=0:raise ValueError('original Signed scales')
        self.unit=finite(direction['unit_coefficients']);self.reg=float(1e-5*(self.unit@self.unit))
        self.e0=self.k-self.y;self.m0=float(self.w@(self.e0*self.e0));self.a0=float(self.w@abs(self.e0))
        self.A=float(self.w@(self.d*self.d));self.B=float(self.w@(self.e0*self.d))
        if not self.A>0 or abs(self.A-1)>512*EPS*(len(self.k)+3):
            raise ValueError('stage1 unit TRAIN prediction RMS must replay')
        self.calls=0;self.cache={};self.trace=[]
        self.event('target_initializations',1)

    def evaluate(self,t):
        t=float(t)
        if not np.isfinite(t) or t<0:raise ValueError('nonnegative finite ray point')
        if t in self.cache:return self.cache[t]
        if self.calls>=MAX_CALLS:raise RuntimeError('single-fit inclusive180 target-call cap')
        self.calls+=1;self.event('target_calls',1);self.event('target_rows',len(self.k))
        change=t*self.d;p=self.k+change
        domain=bool(np.all((p>=LOG_MIN)&(p<=LOG_MAX)))
        if not domain:
            result=dict(t=t,domain=False,feasible=False)
        else:
            e=self.e0+change;sm,sq=self.scales
            with np.errstate(over='raise',invalid='raise'):
                dm=float(self.w@(change*(2*self.e0+change)))
                dq=float(self.w@(np.exp(-self.e0)*np.expm1(-change)+change))
                da=float(self.w@(abs(e)-abs(self.e0)))
                parts=[.5*dm/sm,.5*dq/sq,self.reg*t*t]
                value=float(sum(parts))
                point=self.d*(e/sm-.5*np.expm1(-e)/sq)
                gradient=float(self.w@point+2*self.reg*t)
                hessian=float(self.w@(self.d*self.d*(1/sm+.5*np.exp(-e)/sq))+2*self.reg)
                gm=dm/max(self.m0,1e-8)-GUARD;ga=da/max(self.a0,1e-8)-GUARD
                tau_g=float(512*EPS*(len(e)+3)*max(1.,float(self.w@abs(point))+2*self.reg*abs(t)))
                tau_f=float(512*EPS*(len(e)+3)*max(1.,sum(abs(v) for v in parts)))
            if not all(np.isfinite(v) for v in (value,gradient,hessian,gm,ga,tau_g,tau_f)):
                raise ArithmeticError('nonfinite unclipped original target or guards')
            result=dict(t=t,domain=True,feasible=bool(max(gm,ga)<=0),value=value,gradient=gradient,
                hessian=hessian,guards=[gm,ga],tau_g=tau_g,tau_f=tau_f)
        self.cache[t]=result;self.trace.append(result);self.record(result)
        return result

    @staticmethod
    def certificate(result,outer):
        t,g=result['t'],result['gradient'];tg=result['tau_g'];tf=result['tau_f']
        gap=float(max(0.,(g+tg)*t,-(g-tg)*(outer-t))+tf)
        return dict(gap_upper=gap,lower=result['value']-gap,outer=outer,tau_g=tg,tau_f=tf,
            gradient=g,scope='FP64 convex finite-interval FW bound; not interval proof')

    def solve(self,*,approved=False):
        if self.scope=='FINANCIAL' and not approved:raise PermissionError('specific full-run approval')
        self.event('scalar_fits',1);self.event('fitted_coefficients',1)
        initial=self.evaluate(0.)
        if not initial['feasible'] or initial['value']!=0:raise ArithmeticError('exact feasible K origin')
        cap=GUARD*max(self.m0,1e-8);rad=math.sqrt(self.B*self.B+self.A*cap)
        tm=cap/(rad+self.B) if self.B>=0 else (rad-self.B)/self.A
        pos=self.d>0;neg=self.d<0
        domains=np.r_[(LOG_MAX-self.k[pos])/self.d[pos],(LOG_MIN-self.k[neg])/self.d[neg]]
        td=float(domains.min())
        if not min(tm,td)>0:raise ArithmeticError('no resolved positive ray domain')
        pad=lambda value:512*EPS*(len(self.k)+3)*max(1.,abs(value),abs(self.B)/self.A)
        outer=min(tm+pad(tm),td+pad(td));upper=self.evaluate(outer)
        lo,hi=0.,outer;feasibility_steps=0
        if upper['feasible']:lo=outer
        else:
            for _ in range(80):
                mid=(lo+hi)/2
                if mid in (lo,hi):break
                candidate=self.evaluate(mid);feasibility_steps+=1;self.event('feasibility_bisections',1)
                if candidate['feasible']:lo=mid
                else:hi=mid
        inner=lo;cover=outer if upper['feasible'] else hi
        right=self.evaluate(inner);left=initial;selected=left;gradient_steps=0
        if left['gradient']>=0:selected=left
        elif right['gradient']<=0:selected=right
        else:
            low,high=0.,inner
            for _ in range(80):
                mid=(low+high)/2
                if mid in (low,high):break
                selected=self.evaluate(mid);gradient_steps+=1;self.event('gradient_bisections',1)
                if self.certificate(selected,cover)['gap_upper']<=GAP:break
                if selected['gradient']<0:low=mid
                else:high=mid
        cert=self.certificate(selected,cover)
        if not selected['feasible'] or cert['gap_upper']>GAP or cert['gap_upper']<0:
            raise ArithmeticError('single-run original-J feasibility/gap certificate failed')
        self.event('certificates',1)
        return dict(schema=SCHEMA,arm=self.arm,fit_role='TRAIN',amplitude=selected['t'],
            physical_pair_coefficients=(selected['t']*self.unit).tolist(),ridge_physical=self.reg,
            scales=self.scales.tolist(),original_GUARD=GUARD,objective=selected['value'],guards=selected['guards'],
            certificate=cert,TRAIN_bounds=dict(MSE_root=tm,domain_root=td,outer_initial=outer,
            inner_feasible=inner,outer_cover=cover),target_calls_inclusive=self.calls,
            feasibility_bisections=feasibility_steps,gradient_bisections=gradient_steps)


def activity(packet,basis,pre,direction,state,base,primitive,gate,*,event=None):
    """VAL input interventions only; frozen F and old Z are both recomputed."""
    event=event or (lambda *_:None);n=len(packet['K']);w=screen.old.inherited.asset_weights(packet['asset'])
    t=state['amplitude'];coef=finite(direction['unit_coefficients'])
    idx=ARMS.index(direction['arm']);pair=slice(2*idx,2*idx+2)
    if direction['arm']!='HC_BO_STATE':raise ValueError('main conditional activity only')
    b=finite(basis)
    old=finite(packet['K']);base=finite(base)
    def threshold(p):
        rms=lambda x:float(np.sqrt(w@(x*x)))
        return float(2*max(10*2e-9,512*EPS*(n+45)*max(1.,rms(old),rms(base),rms(p))))
    changed=dict(packet);changed['hc']=finite(packet['hc'])+float(gate)*(finite(packet['c0'])-finite(packet['dle']))
    event('activity_rows',n);dp=predict(changed,b,pre,direction,state,event=event)
    db=b.copy();db[:,4:6]=finite(pre['means'])[:2]
    event('activity_rows',n);bp=predict(packet,db,pre,direction,state,event=event)
    effects={}
    for name,p in [('DLE',dp),('BO_STATE',bp)]:
        rms=float(np.sqrt(w@((p-base)**2)));tau=threshold(p)
        effects[name]=dict(output_RMS=rms,new_correction_RMS=rms,threshold=tau,effective=bool(rms>tau))
    part={k:np.asarray(packet[k])[:1].copy() for k in ('asset','K','hc','asset_scale')}
    values=[];corrections=[]
    for dk,dh in zip(primitive['K_change'],primitive['HC_change']):
        v=dict(part);v['K']=part['K']+dk;v['hc']=part['hc']+dh
        event('activity_rows',1);pred=predict(v,b[:1],pre,direction,state,event=event)
        values.append(float(pred[0]));corrections.append(float(pred[0]-v['K'][0]))
    change=finite(values)-values[0];new_change=finite(corrections)-corrections[0]
    normalized=(b[0,4:6]-finite(pre['means'])[:2])/finite(pre['stds'])[:2]
    a=float(t*(normalized@coef-finite(pre['projection'])[22,pair]@coef/float(pre['z_scale'][22])))
    total_bound=abs(1-a)*primitive['K_arithmetic']+abs(a)*primitive['HC_arithmetic']
    correction_bound=abs(a)*(primitive['K_arithmetic']+primitive['HC_arithmetic'])
    tau=threshold(base)
    effects['C0']=dict(total_output_change=change.tolist(),new_correction_change=new_change.tolist(),
        local_HC_coefficient=a,total_threshold=max(tau,total_bound),new_correction_threshold=max(tau,correction_bound),
        total_effective=bool(np.max(abs(change))>max(tau,total_bound)),
        effective=bool(np.max(abs(new_change))>max(tau,correction_bound)),
        scope='same hidden input propagated through K/HC and all F/Z; first canonical VAL query')
    return dict(effects=effects,all_new_sources_effective=all(x['effective'] for x in effects.values()),
        amplitude=t,no_TEST_intervention=True,causal_accuracy_claim=False)

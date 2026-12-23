"""Frozen log-prediction attenuation; no data access or import-time fitting."""
from __future__ import annotations
import math
import numpy as np

RETENTION=.8
MAX_CALLS=260
ALPHA_TOL=1e-12
TIE_TOL=1e-10
METRICS=('log_mse','qlike','log_mae','log_rmse')
POINT=np.array([0,2,3])
LOWER=math.log(1e-12)
UPPER=50.
ARTIFICIAL_COUNTS={'selection_solves':0,'joint_evaluations':0}


from models.MSDE_Vol import (
    blend_clock_readout as blend,
)


class Curve:
    def __init__(self,asset,target,baseline,endpoint,*,scope,event=None):
        if scope not in ('ARTIFICIAL','FINANCIAL'):raise ValueError('explicit scope required')
        self.scope,self.event,self.calls=scope,event,0
        self.asset=np.asarray(asset).astype(str)
        self.y,self.m,self.p=[np.asarray(v,dtype=np.float64) for v in (target,baseline,endpoint)]
        n=len(self.asset)
        if not n or self.asset.ndim!=1 or any(v.shape!=(n,) for v in (self.y,self.m,self.p)):
            raise ValueError('nonempty aligned scalar rows required')
        for v in (self.y,self.m,self.p):
            if not np.isfinite(v).all() or np.min(v)<LOWER or np.max(v)>UPPER:raise ValueError('official log domain')
        self.names,self.ids=np.unique(self.asset,return_inverse=True)
        self.count=np.bincount(self.ids).astype(float);self.d=self.p-self.m
        self.nasset=len(self.names)

    def evaluate(self,alpha):
        if self.calls>=MAX_CALLS:raise RuntimeError('per-selection evaluation cap')
        if self.event:self.event('joint_evaluations',1)
        if self.scope=='ARTIFICIAL':
            if ARTIFICIAL_COUNTS['joint_evaluations']>=10000:raise RuntimeError('artificial evaluation cap')
            ARTIFICIAL_COUNTS['joint_evaluations']+=1
        self.calls+=1
        z=blend(self.m,self.p,alpha);e=z-self.y
        def macro(v):return float(np.mean(np.bincount(self.ids,weights=v,minlength=self.nasset)/self.count))
        mse_i=np.bincount(self.ids,weights=e*e,minlength=self.nasset)/self.count
        cross_i=np.bincount(self.ids,weights=e*self.d,minlength=self.nasset)/self.count
        rms=np.sqrt(mse_i);rgrad=np.divide(cross_i,rms,out=np.zeros_like(rms),where=rms>0)
        loss=np.array([float(mse_i.mean()),macro(np.expm1(-e)+e),macro(abs(e)),float(rms.mean())])
        grad=np.array([float(2*cross_i.mean()),macro(self.d*(1-np.exp(-e))),macro(np.sign(e)*self.d),float(rgrad.mean())])
        if not np.isfinite(loss).all() or not np.isfinite(grad).all():raise ArithmeticError('nonfinite curve')
        return loss,grad


def support_lower_bound(value,gradient,alpha,left,right):
    """Minimum of the max of three affine supports, solved by intersections."""
    v,g=np.asarray(value),np.asarray(gradient)
    intercept=v-g*alpha;points=[float(left),float(right)]
    for i in range(3):
        for j in range(i):
            den=g[i]-g[j]
            if den!=0:
                x=float((intercept[j]-intercept[i])/den)
                if left<=x<=right:points.append(x)
    return min(float(np.max(intercept+g*x)) for x in points)


def select(curve,*,financial_approved=False):
    if curve.scope=='FINANCIAL' and not financial_approved:raise PermissionError('financial selection not approved')
    if curve.event:curve.event('selection_solves',1)
    if curve.scope=='ARTIFICIAL':
        if ARTIFICIAL_COUNTS['selection_solves']>=32:raise RuntimeError('artificial solve cap')
        ARTIFICIAL_COUNTS['selection_solves']+=1
    l0,_=curve.evaluate(0.);l1,_=curve.evaluate(1.)
    if np.any(l0<=0):raise ValueError('strictly positive baseline normalization losses required')
    gain=float(l0[1]-l1[1]);gain_floor=128*np.finfo(float).eps*max(1.,abs(l0[1]),abs(l1[1]))
    if gain<=gain_floor:raise ValueError('positive numerically distinguishable QLIKE gain required')
    cap=float(l0[1]-RETENTION*gain)
    lo,hi=0.,1.
    for _ in range(60):
        if hi-lo<=ALPHA_TOL:break
        mid=(lo+hi)/2;lm,_=curve.evaluate(mid)
        if lm[1]<=cap:hi=mid
        else:lo=mid
    feasible_left=hi
    def objective(x):
        loss,_=curve.evaluate(x)
        return float(np.max(loss[POINT]/l0[POINT]-1))
    a,b=feasible_left,1.;rho=(math.sqrt(5)-1)/2
    x1=b-rho*(b-a);x2=a+rho*(b-a);f1,f2=objective(x1),objective(x2)
    for _ in range(90):
        if b-a<=ALPHA_TOL:break
        if f1<=f2:
            b,x2,f2=x2,x1,f1;x1=b-rho*(b-a);f1=objective(x1)
        else:
            a,x1,f1=x1,x2,f2;x2=a+rho*(b-a);f2=objective(x2)
    candidates=sorted(set([feasible_left,1.,a,b,x1,x2]))
    vals=[objective(x) for x in candidates];best=min(vals);opt_x=candidates[int(np.argmin(vals))]
    best_x=min(x for x,v in zip(candidates,vals) if v<=best+TIE_TOL)
    # Find the smallest alpha in the numerical minimizer sublevel set.
    if objective(feasible_left)<=best+TIE_TOL:
        alpha=feasible_left
    else:
        left,right=feasible_left,best_x
        for _ in range(60):
            if right-left<=ALPHA_TOL:break
            mid=(left+right)/2
            if objective(mid)<=best+TIE_TOL:right=mid
            else:left=mid
        alpha=right
    loss,grad=curve.evaluate(alpha);relative=loss[POINT]/l0[POINT]-1
    slope=grad[POINT]/l0[POINT];t=float(max(relative))
    opt_loss,opt_grad=curve.evaluate(opt_x)
    opt_relative=opt_loss[POINT]/l0[POINT]-1;opt_slope=opt_grad[POINT]/l0[POINT]
    lower=max(support_lower_bound(relative,slope,alpha,lo,1.),
              support_lower_bound(opt_relative,opt_slope,opt_x,lo,1.))
    # Deliberately conservative FP64 estimate; not a formal interval guarantee.
    margin=float(1e-10*(1+max(np.max(abs(relative)),np.max(abs(opt_relative)))+max(np.max(abs(slope)),np.max(abs(opt_slope)))))
    gap=float(max(0.,t-lower)+margin);retained=float((l0[1]-loss[1])/gain)
    if loss[1]>cap or retained<RETENTION-1e-10 or gap>1e-7:raise ArithmeticError('selection feasibility/certificate failed')
    return dict(alpha=float(alpha),retention_required=RETENTION,retention_achieved=retained,
        baseline_losses=dict(zip(METRICS,l0.tolist())),endpoint_losses=dict(zip(METRICS,l1.tolist())),
        selected_losses=dict(zip(METRICS,loss.tolist())),worst_relative_log_harm=t,calls=curve.calls,
        root_bracket=[float(lo),float(hi)],tie_tol=TIE_TOL,alpha_tol=ALPHA_TOL,
        certificate=dict(lower_bound=float(lower-margin),raw_support_bound=lower,
             roundoff_margin=margin,gap_upper_estimate=gap,
             support_points=[float(alpha),float(opt_x)],
             margin_formula='1e-10*(1+max_two_points(abs(relative_losses))+max_two_points(abs(relative_gradients)))',
             scope='FP64 conservative estimate under ordinary exp/dot rounding assumptions; not interval proof'),
        scope=curve.scope)

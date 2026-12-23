"""Frozen log-prediction pooling. No IO or model fitting at import time."""
from __future__ import annotations
import time
import numpy as np
from scipy.optimize import linprog

SCHEMA = 'h22_frozen_market_robust_fusion_v1'
ARMS = ('M2', 'R2', 'M3', 'R3', 'G3')
POINT_TOL = 1e-8
GAP_TOL = 1e-7
MAX_ITER = 1000
MAX_LP_SECONDS = 15.
KEYS = ('asset', 'market', 'node', 'origin', 'target_date', 'row_index', 'target', 'bounded', 'hc', 'qhar')


def validate(record):
    missing=set(KEYS)-set(record)
    if missing: raise ValueError('Missing fields: '+str(sorted(missing)))
    n=len(record['target'])
    if not n or any(len(record[k])!=n for k in KEYS): raise ValueError('Incomplete record')
    for k in ('target','bounded','hc','qhar'):
        if np.asarray(record[k]).shape!=(n,) or not np.isfinite(record[k]).all(): raise ValueError('Invalid numeric field '+k)
    for k in ('bounded','hc','qhar','target'):
        # Registered canonical domain; without this the convex extension need not equal the clipped metric.
        if np.any((record[k]<np.log(1e-12)) | (record[k]>50.)): raise ValueError('Outside registered QLIKE domain '+k)
    keys=list(zip(record['asset'],record['origin'],record['target_date'],record['row_index']))
    if len(set(keys))!=n: raise ValueError('Duplicate keys')
    if any(str(o)>=str(t) for o,t in zip(record['origin'],record['target_date'])): raise ValueError('Future POINT target identity')
    amap={}
    for a,m in zip(record['asset'],record['market']):
        if a in amap and amap[a]!=m: raise ValueError('Inconsistent asset market')
        amap[a]=m
    return amap


def _cell_weights(assets):
    names,ids,counts=np.unique(assets,return_inverse=True,return_counts=True)
    return 1./(len(names)*counts[ids])


class Problem:
    def __init__(self,record,arm):
        amap=validate(record)
        if arm not in ARMS: raise ValueError('Unknown arm')
        self.arm=arm;self.market_names=sorted(set(amap.values()))
        self.market_mass=np.array([sum(m==x for m in amap.values())/len(amap) for x in self.market_names])
        self.names=['HC'] if arm.endswith('2') else ['HC','QHAR']
        self.groups=1 if arm=='G3' else len(self.market_names)
        self.size=self.groups*len(self.names)
        self.robust=arm in ('R2','R3','G3')
        self.record=record
        self.y=np.asarray(record['target'],float);self.base=np.asarray(record['bounded'],float)
        self.design=np.zeros((len(self.y),self.size))
        ids=np.array([0 if arm=='G3' else self.market_names.index(m) for m in record['market']])
        for j,k in enumerate(('hc','qhar')[:len(self.names)]):
            self.design[np.arange(len(ids)),ids*len(self.names)+j]=record[k]-self.base
        self.cells=[]
        for mi,m in enumerate(self.market_names):
            nodes=sorted(set(np.asarray(record['node'])[np.asarray(record['market'])==m]))
            for node in nodes:
                ix=np.flatnonzero((np.asarray(record['market'])==m)&(np.asarray(record['node'])==node))
                w=_cell_weights(np.asarray(record['asset'])[ix])
                if len(set(np.asarray(record['asset'])[ix]))!=sum(v==m for v in amap.values()):
                    raise ValueError('Incomplete market-block coverage')
                y,b=self.y[ix],self.base[ix];e=b-y;d=y-b
                losses=np.array([w@(np.expm1(d)-d),w@(e*e),w@abs(e)])
                scales=np.maximum(losses,1e-8)
                self.cells.append(dict(market=m,node=node,ix=ix,w=w,scales=scales,baseline_losses=losses,mass=self.market_mass[mi]/len(nodes)))
        if not np.isclose(sum(c['mass'] for c in self.cells),1): raise ValueError('Cell mass')

    def evaluate(self,x):
        x=np.asarray(x,float)
        if x.shape!=(self.size,) or not np.isfinite(x).all(): raise ValueError('Weight coordinates')
        z=self.base+self.design@x
        values=[];gradients=[];cons=[];jac=[]
        for c in self.cells:
            ix,w,sc=c['ix'],c['w'],c['scales'];ref=c['baseline_losses'];a=self.design[ix];e=z[ix]-self.y[ix];d=-e
            ex=np.expm1(d)
            values.append(float((w@(ex-d)-ref[0])/sc[0]))
            gradients.append(a.T@(-w*ex)/sc[0])
            cons.extend([float((w@(e*e)-ref[1])/sc[1]),float((w@abs(e)-ref[2])/sc[2])])
            jac.extend([a.T@(2*w*e)/sc[1],a.T@(w*np.sign(e))/sc[2]])
        v,g=np.asarray(values),np.asarray(gradients)
        mass=np.array([c['mass'] for c in self.cells]);worst=int(np.argmax(v))
        if self.robust:
            f=.5*(mass@v)+.5*v[worst];fg=.5*(mass@g)+.5*g[worst]
        else:f=mass@v;fg=mass@g
        return float(f),fg,np.array(cons),np.array(jac),v

    def simplex(self):
        a=np.zeros((self.groups,self.size))
        for j in range(self.groups):a[j,j*len(self.names):(j+1)*len(self.names)]=1
        return a

    def solve(self,event=None):
        """Convex cutting planes, feasible incumbent and box-dual lower certificate."""
        event=event or (lambda *_:None)
        event('pool_solves',1);start=time.monotonic();calls=0
        planes=[];rhs=[];best=np.zeros(self.size);best_value=0.;lower=-1.
        def evaluate(x):
            nonlocal calls
            event('pool_evaluations',1);calls+=1
            if calls>MAX_ITER+2: raise RuntimeError('Pool evaluation cap')
            return self.evaluate(x)
        def add(x,result):
            f,g,c,j,_=result
            planes.append(np.r_[g,-1.]);rhs.append(float(g@x-f))
            for value,grad in zip(c,j):
                planes.append(np.r_[grad,0.]);rhs.append(float(grad@x-value+POINT_TOL))
        initial=evaluate(best)
        if abs(initial[0])>1e-10 or np.max(initial[2])>1e-10: raise ValueError('Anchor must be feasible and zero objective')
        add(best,initial)
        base=np.c_[self.simplex(),np.zeros(self.groups)]
        bounds=[(0.,1.)]*self.size+[(-1.,0.)]
        objective=np.r_[np.zeros(self.size),1.]
        gap=np.inf;feasibility=0.
        for iteration in range(1,MAX_ITER+1):
            event('pool_lp_solves',1)
            a=np.vstack([base,np.asarray(planes)]);b=np.r_[np.ones(self.groups),rhs]
            lp=linprog(objective,A_ub=a,b_ub=b,bounds=bounds,method='highs',
                options=dict(time_limit=MAX_LP_SECONDS,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            if not lp.success: raise RuntimeError('Pool LP failed: '+str(lp.message))
            # For any nonpositive multipliers, this expression lower-bounds the LP over its finite box.
            dual=np.minimum(np.asarray(lp.ineqlin.marginals),0.)
            reduced=objective-a.T@dual
            lo=np.r_[np.zeros(self.size),-1.];hi=np.r_[np.ones(self.size),0.]
            lower_raw=float(dual@b+np.minimum(reduced*lo,reduced*hi).sum())
            safety=1e-10*(1+abs(dual@b)+np.sum(abs(reduced)))
            lower=max(lower,lower_raw-safety)
            x=np.asarray(lp.x[:-1]);result=evaluate(x)
            f,_,con,_,_=result
            residual=float(max(0.,np.max(con),np.max(self.simplex()@x-1),-np.min(x)))
            if residual<=POINT_TOL and f<best_value:
                best,best_value,feasibility=x.copy(),float(f),residual
            gap=best_value-lower
            if gap < -1e-8: raise RuntimeError('Lower certificate exceeds feasible objective')
            if gap<=GAP_TOL:break
            add(x,result)
        else:raise RuntimeError('Pool cutting-plane iteration cap')
        final=evaluate(best)
        return dict(schema=SCHEMA,arm=self.arm,market_names=self.market_names,expert_names=['BOUNDED']+self.names,
            weights=self.weights(best),coordinates=best.tolist(),
            diagnostics=dict(objective=best_value,conservative_lower_bound=lower,gap=max(0.,gap),
                feasibility=feasibility,iterations=iteration,evaluations=calls,seconds=time.monotonic()-start,
                certificate='convex supporting planes plus finite-box LP dual; numerical safety, not interval arithmetic',
                anchor_only=bool(np.max(abs(best))<=1e-10),cell_constraints=final[2].tolist(),
                cell_relative_qlike=final[4].tolist()))

    def weights(self,x):
        x=np.asarray(x).reshape(self.groups,len(self.names));result={}
        for j,m in enumerate(self.market_names):
            row=x[0 if self.groups==1 else j]
            result[m]=np.r_[1-row.sum(),row].tolist()
        return result


def predict(state,record):
    validate(record)
    if state['schema']!=SCHEMA or state['arm'] not in ARMS:raise ValueError('Pool state identity')
    pred=np.empty(len(record['target']))
    cols=['bounded','hc'] if len(state['expert_names'])==2 else ['bounded','hc','qhar']
    for m in sorted(set(record['market'])):
        ix=np.asarray(record['market'])==m
        w=np.asarray(state['weights'][m])
        if len(w)!=len(cols) or min(w)<-POINT_TOL or abs(w.sum()-1)>1e-10: raise ValueError('Invalid saved simplex')
        pred[ix]=np.column_stack([record[k][ix] for k in cols])@w
    if not np.isfinite(pred).all():raise ValueError('Nonfinite prediction')
    return pred


def subset(record,keep):return {k:np.asarray(v)[keep] for k,v in record.items()}

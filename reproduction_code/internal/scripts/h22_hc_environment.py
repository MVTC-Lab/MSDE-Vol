"""Isolated whole-HC continuation; new financial execution needs SHA approval."""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import signal
import time
import zipfile

import numpy as np
import torch

from internal.scripts.fixed65_fullsplit import file_sha, macro_metrics
from internal.scripts.fixed65_models import HCAdapter, load_bundle, record
from publication_benchmark.framework import canonical_metrics

def adversary(excess, prior, temperature=.1, cap=3.):
    """max q.e - tau*KL(q||p), sum(q)=1 and 0<q<=cap*p."""
    e, p = np.asarray(excess, float), np.asarray(prior, float)
    if e.shape != p.shape or e.ndim != 1 or not np.isfinite(e).all():
        raise ValueError("finite matching vectors required")
    if not np.all(p > 0) or not np.isclose(p.sum(), 1., atol=1e-12):
        raise ValueError("positive normalized environment prior required")
    if not np.isfinite([temperature, cap]).all() or temperature <= 0 or cap <= 1:
        raise ValueError("positive temperature and cap>1 required")
    # Capped log-sum-exp centering avoids overflow without clipping the loss.
    x = (e - e.max()) / temperature
    lo, hi = float(x.min() - np.log(cap)), 0.
    for _ in range(100):
        mid = (lo + hi) / 2
        q = p * np.exp(np.minimum(np.log(cap), x - mid))
        if q.sum() > 1:
            lo = mid
        else:
            hi = mid
    q = p * np.exp(np.minimum(np.log(cap), x - (lo + hi) / 2))
    if abs(q.sum() - 1) > 1e-10 or np.any(q > cap*p + 1e-12):
        raise ArithmeticError("adversarial weights violate their set")
    # xlogy limit at underflow zero; no prediction or target clipping.
    positive = q > 0
    kl = float(np.sum(q[positive] * np.log(q[positive] / p[positive])))
    value = float(q @ e - temperature * kl)
    return value, q


def objective(excess, prior, beta=.25, temperature=.1, cap=3.):
    """Return value and derivative with respect to environment excess loss."""
    if not 0 <= beta <= 1:
        raise ValueError("beta outside [0,1]")
    e, p = np.asarray(excess, float), np.asarray(prior, float)
    robust, q = adversary(e, p, temperature, cap)
    return float((1-beta) * (p @ e) + beta * robust), (1-beta)*p + beta*q


ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "final_index/final_main_65asset_test/analysis/fixed65_fullsplit_matched_refs_20261016"
PLAN = ROOT / "final_index/final_main_65asset_test/analysis/fixed65_fullsplit_integration_20261016/support_plan.json"
DEFAULT_OUT = ROOT / "research_state/paper_c/h22_hc_relative_environment_20261016"
ID = "H22_HC_RELATIVE_ENVIRONMENT_0"
ARMS = ("ROBUST", "MEAN", "LEVEL")


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hc(bundle, device="cpu"):
    cid = bundle.cohort["cohort_id"]
    with zipfile.ZipFile(REF / "model_and_native_results.zip") as z:
        cal = json.loads(z.read(f"tasks/{cid}/HC_calibration.json"))
        states = [z.read(f"tasks/{cid}/H22_POINT/{kind}/checkpoint.pth") for kind in ("c0", "dle")]
    # Existing checkpoints define SHIFT only for their evaluation market.
    # Extend absent nonowner TRAIN markets by zero, never later-issuer SHIFT.
    # Original evaluation-market predictions remain exactly unchanged.
    added=[]
    for asset in bundle.assets.values():
        key="H22_POINT/"+asset.market
        if key not in cal["shifts"]:
            cal["shifts"][key]={"selected":{"standardized_shift":0.},"source":"zero nonowner TRAIN extension"}
            added.append(asset.market)
    cal["nonowner_TRAIN_zero_shift_extension"]=sorted(added)
    return HCAdapter(bundle, cal, *states, device=device)


def scores(rows, prediction):
    return macro_metrics(rows, prediction, canonical_metrics)["overall"]


class Continuation:
    def __init__(self, hc, train, arm, budget=lambda:None, before_step=lambda:None, after_step=lambda:None):
        self.hc, self.train, self.arm, self.budget = hc, train, arm, budget
        self.before_step,self.after_step=before_step,after_step
        self.epoch, self.steps = 0, 0
        self.names = sorted({r.key.asset for r in train})
        self.locations = {a: np.array([i for i,r in enumerate(train) if r.key.asset==a]) for a in self.names}
        self.y = np.array([r.target for r in train],float)
        self.w = np.empty(len(train))
        for a, ix in self.locations.items():
            self.w[ix] = 1/(len(self.names)*len(ix))
        labels = [hc.bundle.assets[r.key.asset].market+"/"+r.key.origin[:4] for r in train]
        self.group_names = sorted(set(labels))
        self.groups = np.array([self.group_names.index(g) for g in labels])
        self.prior = np.bincount(self.groups, weights=self.w)
        self.h0 = self.predict([r.inputs for r in train])
        baseline = self.losses(self.h0)
        self.baseline = baseline
        global_scale = self.prior @ baseline
        self.scale = np.maximum(np.maximum(baseline,.1*global_scale),1e-8)
        self.params = list(hc.c0.net.parameters())+list(hc.dle.net.parameters())
        self.optimizer = torch.optim.AdamW(self.params,lr=1e-4,weight_decay=1e-4)
        self.batches = sum((len(ix)+63)//64 for ix in self.locations.values())

    def raw(self, name, ix):
        h = "H22_POINT"
        gate = self.hc.calibration["gates"][h]
        market = self.hc.bundle.assets[name].market
        shift = self.hc.calibration["shifts"][h+"/"+market]["selected"]["standardized_shift"]
        return ((1-gate)*self.hc.c0._forward(name,ix).reshape(-1).double()
                +gate*self.hc.dle._forward(name,ix).reshape(-1).double()
                +self.hc.c0.stats[name]["target_std"]*shift)

    def predict(self, inputs):
        self.hc.c0.net.eval(); self.hc.dle.net.eval()
        result = np.empty(len(inputs))
        locations = {}
        for i,r in enumerate(inputs): locations.setdefault(r["asset"],[]).append(i)
        with torch.no_grad():
            for name, positions in sorted(locations.items()):
                for start in range(0,len(positions),128):
                    self.budget()
                    loc = positions[start:start+128]
                    result[loc] = self.raw(name,[inputs[i]["row_index"] for i in loc]).cpu().numpy()
        if not np.isfinite(result).all(): raise FloatingPointError("nonfinite HC output")
        return result

    def losses(self, prediction):
        err = np.asarray(prediction)-self.y
        values = np.column_stack((err*err,np.expm1(-err)+err))
        if not np.isfinite(values).all(): raise FloatingPointError("nonfinite exact loss")
        return np.stack([np.bincount(self.groups,weights=self.w*values[:,j])/self.prior for j in range(2)],axis=1)

    def state(self):
        # HCAdapter stores byte snapshots separately from its live networks.
        self.hc.c0_state = self.hc.c0.export_state()
        self.hc.dle_state = self.hc.dle.export_state()
        return self.hc.export_state()

    def restore(self, state):
        hc = HCAdapter.from_state(self.hc.bundle,state,str(self.hc.c0.device))
        self.hc.c0.restore_state(hc.c0_state)
        self.hc.dle.restore_state(hc.dle_state)
        self.hc.calibration = hc.calibration

    def fit_epoch(self):
        current = self.losses(self.predict([r.inputs for r in self.train]))
        excess = ((current-self.baseline)/self.scale) @ np.array([1.,.1])
        beta = .25 if self.arm == "ROBUST" else 0.
        value, group_weights = objective(excess,self.prior,beta=beta)
        self.hc.c0.net.train(); self.hc.dle.net.train()
        device = self.hc.c0.device
        for ordinal,name in enumerate(self.names):
            loc = self.locations[name]
            order = np.random.default_rng(2026+1009*self.epoch+ordinal).permutation(loc)
            for start in range(0,len(order),64):
                self.budget()
                ix = order[start:start+64]
                pred = self.raw(name,[self.train[int(i)].key.row_index for i in ix])
                y = torch.tensor(self.y[ix],dtype=torch.float64,device=device)
                group = self.groups[ix]
                weight = self.w[ix]*group_weights[group]/self.prior[group]
                scale = self.scale[group]
                err = pred-y
                m = torch.tensor(weight/scale[:,0],dtype=torch.float64,device=device)
                q = torch.tensor(.1*weight/scale[:,1],dtype=torch.float64,device=device)
                # Batch objectives average to the epoch's frozen-weight objective
                # at fixed theta; SGD changes theta within the epoch.
                loss = self.batches*torch.sum(m*err.square()+q*(torch.expm1(-err)+err))
                if not bool(torch.isfinite(loss)): raise FloatingPointError("nonfinite continuation loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
                self.before_step()
                self.optimizer.step(); self.steps += 1
                self.after_step()
        self.epoch += 1
        self.hc.c0.epoch += 1; self.hc.dle.epoch += 1
        return dict(start_objective=value,environment_excess=excess.tolist(),
                    environment_weights=group_weights.tolist())


def neural_task(bundle, arm, folder, budget, max_epochs=8):
    budget.use_fit("neural_fits",6)
    model = Continuation(source_hc(bundle,budget.device),bundle.samples("TRAIN"),arm,budget.check,
                         budget.before_step,budget.after_step)
    val = bundle.samples("VAL"); inputs = [r.inputs for r in val]
    initial = scores(val,model.predict(inputs))
    history = [dict(epoch=0,metrics=initial,eligible=True)]
    best_value, best_state, best_epoch = initial["log_mse"],model.state(),0
    stale = 0
    for epoch in range(1,max_epochs+1):
        info = model.fit_epoch()
        budget.epochs += 1; budget.check()
        metric = scores(val,model.predict(inputs))
        eligible = metric["qlike"] <= initial["qlike"]*1.02
        history.append(dict(epoch=epoch,metrics=metric,eligible=eligible,**info))
        if eligible and metric["log_mse"] < best_value:
            best_value,best_state,best_epoch,stale = metric["log_mse"],model.state(),epoch,0
        else: stale += 1
        write(folder/"progress.json",dict(history=history,optimizer_steps=model.steps))
        print(json.dumps(dict(event="EPOCH",cohort=bundle.cohort["cohort_id"],arm=arm,epoch=epoch,
            VAL=metric,eligible=eligible,total_steps=budget.steps)),flush=True)
        if stale>=3: break
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"checkpoint.pth").write_bytes(best_state)
    write(folder/"selection.json",dict(selected_epoch=best_epoch,initial_VAL=initial,history=history,
        optimizer_steps=model.steps,checkpoint_sha256=file_sha(folder/"checkpoint.pth")))
    return dict(folder=str(folder),arm=arm,selected_epoch=best_epoch)


def level_task(bundle, folder, budget):
    from scipy.optimize import minimize
    budget.use_fit("statistical_LEVEL_fits",3)
    hc = source_hc(bundle,budget.device)
    model = Continuation(hc,bundle.samples("TRAIN"),"LEVEL",budget.check)
    markets = sorted({bundle.assets[a].market for a in model.names})
    market_id = np.array([markets.index(bundle.assets[r.key.asset].market) for r in model.train])
    sigma = np.array([hc.c0.stats[r.key.asset]["target_std"] for r in model.train])
    calls=0
    def fun(k):
        nonlocal calls
        budget.check()
        if calls>=400: raise RuntimeError("LEVEL objective call cap")
        calls+=1; budget.level_calls+=1
        pred = model.h0+sigma*k[market_id]
        group_loss = model.losses(pred)
        excess = ((group_loss-model.baseline)/model.scale) @ np.array([1.,.1])
        value, gw = objective(excess,model.prior)
        err = pred-model.y
        coeff = model.w*gw[model.groups]/model.prior[model.groups]
        point_grad = (2*err/model.scale[model.groups,0]
                     +.1*(1-np.exp(-err))/model.scale[model.groups,1])
        grad = np.bincount(market_id,weights=coeff*point_grad*sigma,minlength=len(markets))
        return value,grad
    result = minimize(fun,np.zeros(len(markets)),jac=True,method="L-BFGS-B",
                      bounds=[(-.5,.5)]*len(markets),options=dict(maxiter=200,maxfun=400,ftol=1e-13,gtol=1e-8))
    if not result.success: raise RuntimeError("LEVEL solver: "+str(result.message))
    val = bundle.samples("VAL")
    base = model.predict([r.inputs for r in val])
    sig = np.array([hc.c0.stats[r.key.asset]["target_std"] for r in val])
    mids = np.array([markets.index(bundle.assets[r.key.asset].market) for r in val])
    initial = scores(val,base); candidate = scores(val,base+sig*result.x[mids])
    use = candidate["qlike"] <= 1.02*initial["qlike"] and candidate["log_mse"] < initial["log_mse"]
    k = result.x if use else np.zeros_like(result.x)
    for market,delta in zip(markets,k):
        hc.calibration["shifts"]["H22_POINT/"+market]["selected"]["standardized_shift"] += float(delta)
    state = model.state()
    folder.mkdir(parents=True,exist_ok=True); (folder/"checkpoint.pth").write_bytes(state)
    write(folder/"selection.json",dict(selected=bool(use),coefficients=dict(zip(markets,k.tolist())),
        fitted_coefficients=result.x.tolist(),initial_VAL=initial,fitted_VAL=candidate,
        solver_iterations=int(result.nit),objective_calls=calls,projected_gradient_tolerance=1e-8,
        solver_message=str(result.message),checkpoint_sha256=file_sha(folder/"checkpoint.pth")))
    return dict(folder=str(folder),arm="LEVEL",selected_epoch=1 if use else 0)


def prepare(out):
    if out.exists(): raise FileExistsError("new version directory required")
    ref_protocol=read(REF/"protocol.json")
    assert file_sha(PLAN)==ref_protocol["support_plan_sha256"]
    plan=read(PLAN); cohorts=plan["horizons"]["H22_POINT"]["cohorts"]
    counts=sum(sum((len(ix)+63)//64 for ix in c["TRAIN_indices"].values()) for c in cohorts)
    sources=sorted(set(ref_protocol["source_sha256"])|{
        "internal/scripts/h22_hc_environment.py"})
    smoke_path=ROOT/"research_context/h22_har_conditional_evidence_20261016/candidate_smoke.json"
    if not smoke_path.exists(): raise RuntimeError("candidate smoke not completed")
    smoke=read(smoke_path)
    if smoke.get("status")!="PASS_ARTIFICIAL_PIPELINE_AND_REAL_TRAIN_FORWARD":
        raise RuntimeError("candidate smoke incomplete")
    assert smoke["candidate_source_sha256"]==file_sha(Path(__file__))
    for p,h in ref_protocol["source_sha256"].items(): assert file_sha(ROOT/p)==h,p
    protocol=dict(experiment_id=ID,status="PREPARED_NOT_EXECUTED",seed=2026,horizon="H22_POINT",input96=True,
        support_plan=str(PLAN),support_plan_sha256=file_sha(PLAN),
        source_sha256={p:file_sha(ROOT/p) for p in sources},
        reference_files={p:file_sha(REF/p) for p in ("protocol.json","model_and_native_results.zip","predictions.csv.gz","metrics_model_summary.csv")},
        arms=list(ARMS),neural_fits=6,max_neural_epochs=48,max_neural_optimizer_steps=2*8*counts,
        statistical_LEVEL_fits=3,max_LEVEL_iterations=600,max_LEVEL_objective_calls=1200,
        HAR_fits=0,router_fits=0,SHIFT_fits=0,max_epochs=8,patience=3,
        method=dict(rho=.1,beta=.25,temperature=.1,cap=3,lr=1e-4,weight_decay=1e-4,
            clip=1.,batch_size=64,epoch_start_adversary=True,environment="market/calendar origin year",
            scale_floor=.1,LEVEL_bounds=[-.5,.5],missing_nonowner_SHIFT="zero TRAIN extension; owner predictions unchanged"),
        selection="original full VAL minimum raw equal-asset Log-MSE subject to QLIKE<=1.02 initial HC; epoch0 included; no refit",
        comparison="reuse five matched fixed65 reference models; TEST values only scored after all candidate checkpoints sealed",
        budget_proposal=dict(cpu_threads=2,gpu_count=1,wall_seconds=5400),
        novelty="specific adaptation of established robust optimization; no originality or performance claim",
        full_run_ready=True,financial_fits=0,smoke_path=str(smoke_path),smoke_sha256=file_sha(smoke_path))
    out.mkdir(parents=True); write(out/"protocol.json",protocol)
    write(out/"compute_approval.json",dict(approved=False,protocol_sha256=file_sha(out/"protocol.json"),**protocol["budget_proposal"]))
    return protocol


class Budget:
    def __init__(self,protocol,approval):
        self.p,self.a,self.start=protocol,approval,time.monotonic()
        self.epochs,self.steps=0,0
        self.fits=dict(neural_fits=0,statistical_LEVEL_fits=0);self.level_calls=0
        self.device="cuda" if approval["gpu_count"] else "cpu"
    def check(self):
        if time.monotonic()-self.start>self.a["wall_seconds"]: raise TimeoutError("wall cap")
        if self.epochs>self.p["max_neural_epochs"] or self.steps>self.p["max_neural_optimizer_steps"]: raise RuntimeError("update cap")
    def use_fit(self,name,limit):
        self.check()
        if self.fits[name]>=limit: raise RuntimeError("fit cap")
        self.fits[name]+=1
    def before_step(self):
        self.check()
        if self.steps>=self.p["max_neural_optimizer_steps"]: raise RuntimeError("optimizer step cap")
    def after_step(self): self.steps+=1


def evaluate_task(bundle, task, device="cpu"):
    """Read the sealed whole model, evaluate the complete original TEST."""
    folder=Path(task["folder"]); selection=read(folder/"selection.json")
    assert file_sha(folder/"checkpoint.pth")==selection["checkpoint_sha256"]
    state=(folder/"checkpoint.pth").read_bytes()
    hc=HCAdapter.from_state(bundle,state,device)
    rows=bundle.samples("TEST")
    prediction=np.asarray(hc.predict([r.inputs for r in rows]))
    part=record(bundle,rows,prediction,hc.c0.stats)
    np.savez_compressed(folder/"TEST_predictions.npz",**part)
    assets=[];predictions=[]
    for asset in sorted(set(part["asset"])):
        use=part["asset"]==asset
        metric=canonical_metrics(prediction[use],part["target"][use])
        assets.append(dict(model=task["arm"],asset=asset,market=str(part["market"][use][0]),**metric))
    for i,r in enumerate(rows):
        predictions.append(dict(model=task["arm"],asset=r.key.asset,
            market=bundle.assets[r.key.asset].market,origin=r.key.origin,target_date=r.key.target_date,
            row_index=r.key.row_index,target=r.target,prediction=float(prediction[i])))
    write(folder/"result_metadata.json",dict(model="HC_ENV_"+task["arm"],seed=2026,
        horizon="H22_POINT",input_length=96,prediction_length=1,
        training_epochs=len(selection.get("history",[]))-1 if task["arm"]!="LEVEL" else 0,
        selected_epoch=task["selected_epoch"],learning_rate=1e-4 if task["arm"]!="LEVEL" else None,
        frozen_router=True,frozen_statistics=True,
        SHIFT_role="original fixed plus fitted market LEVEL" if task["arm"]=="LEVEL" else "original fixed",
        no_post_selection_refit=True,
        whole_checkpoint_sha256=file_sha(folder/"checkpoint.pth"),
        counts={role:len(bundle.samples(role)) for role in ("TRAIN","VAL","TEST")}))
    return assets,predictions


def run(out):
    protocol=read(out/"protocol.json"); approval=read(out/"compute_approval.json")
    if not approval.get("approved") or approval.get("protocol_sha256")!=file_sha(out/"protocol.json"):
        raise PermissionError("explicit compute approval bound to final source/contract required")
    if not protocol.get("full_run_ready"): raise RuntimeError("integration and smoke incomplete")
    if approval.get("cpu_threads")!=2 or approval.get("gpu_count")!=1 or not 0<approval.get("wall_seconds",0)<=5400:
        raise PermissionError("approved CPU2/GPU1/at-most5400s required")
    if (out/"execution_started.json").exists(): raise RuntimeError("no automatic second run")
    for name,h in protocol["source_sha256"].items(): assert file_sha(ROOT/name)==h,name
    for name,h in protocol["reference_files"].items(): assert file_sha(REF/name)==h,name
    assert file_sha(PLAN)==protocol["support_plan_sha256"]
    assert file_sha(Path(protocol["smoke_path"]))==protocol["smoke_sha256"]
    if not torch.cuda.is_available(): raise RuntimeError("approved GPU unavailable")
    torch.set_num_threads(2)
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    budget=Budget(protocol,approval)
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError("approved wall cap")))
    signal.setitimer(signal.ITIMER_REAL,approval["wall_seconds"])
    write(out/"execution_started.json",dict(protocol_sha256=file_sha(out/"protocol.json"),approval=approval))
    try:
        plan=read(PLAN); tasks=[]
        for cohort in plan["horizons"]["H22_POINT"]["cohorts"]:
            bundle=load_bundle(plan,"H22_POINT",cohort["cohort_id"])
            for arm in ARMS:
                budget.check(); folder=out/"tasks"/cohort["cohort_id"]/arm
                task=level_task(bundle,folder,budget) if arm=="LEVEL" else neural_task(bundle,arm,folder,budget)
                tasks.append(dict(cohort_id=cohort["cohort_id"],**task))
        write(out/"all_candidates_sealed.json",dict(tasks=tasks))
        summaries=[]; assets=[]; predictions=[]
        for cohort in plan["horizons"]["H22_POINT"]["cohorts"]:
            bundle=load_bundle(plan,"H22_POINT",cohort["cohort_id"])
            for task in [t for t in tasks if t["cohort_id"]==cohort["cohort_id"]]:
                budget.check()
                aa,pp=evaluate_task(bundle,task,budget.device);assets.extend(aa);predictions.extend(pp)
        # Reference target keys are read only after all candidate states are sealed.
        reference_keys={};first_model=None
        with gzip.open(REF/"predictions.csv.gz","rt",encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                first_model=first_model or r["model"]
                if r["model"]==first_model:
                    key=(r["asset"],r["origin"],r["target_date"],int(r["row_index"]))
                    assert key not in reference_keys
                    reference_keys[key]=float(r["true_log_rv"])
        assert len(reference_keys)==31240
        for arm in ARMS:
            own={}
            for r in predictions:
                if r["model"]==arm:
                    key=tuple(r[k] for k in ("asset","origin","target_date","row_index"))
                    assert key not in own; own[key]=r["target"]
            assert own.keys()==reference_keys.keys()
            assert max(abs(y-reference_keys[k]) for k,y in own.items())<1e-12
        for arm in ARMS:
            values=[r for r in assets if r["model"]==arm]; assert len(values)==65
            summaries.append(dict(model=arm,**{k:float(np.mean([r[k] for r in values])) for k in ("log_mse","qlike","log_mae","log_rmse")}))
        for name,rows in (("metrics_summary.csv",summaries),("metrics_asset.csv",assets),("predictions.csv",predictions)):
            with (out/name).open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        write(out/"complete.json",dict(status="COMPLETE_PENDING_INDEPENDENT_REVIEW",**budget.fits,
            LEVEL_objective_calls=budget.level_calls,neural_epochs=budget.epochs,optimizer_steps=budget.steps,
            seconds=time.monotonic()-budget.start,TEST_rows_per_model=31240,summaries=summaries))
    except BaseException as exc:
        write(out/"execution_stopped.json",dict(status="STOPPED_NO_AUTOMATIC_RETRY",error=repr(exc),
            **budget.fits,LEVEL_objective_calls=budget.level_calls,neural_epochs=budget.epochs,
            optimizer_steps=budget.steps,seconds=time.monotonic()-budget.start))
        raise
    finally: signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("prepare","run"))
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT); args=parser.parse_args()
    if args.action=="prepare": print(json.dumps(prepare(args.out),ensure_ascii=False))
    else: run(args.out)

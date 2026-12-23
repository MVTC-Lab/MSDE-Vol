#!/usr/bin/env python3
"""Complete the paper's 11-model H22 comparison on frozen historical support."""
import argparse
import csv
import dataclasses
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from internal.scripts import h22_window_control as parent
from internal.scripts import full65_horizonbridge as bridge

OUT=parent.OUT/"all_models"
STAT=("log_har","harq","qlike_har","garch")
SEQ=("xgboost","lstm","dlinear","timebridge")
PAPER=("log_har","harq","qlike_har","garch","xgboost","lstm","dlinear","patchtst","itransformer","timebridge","HC")
DISPLAY={"log_har":"Log-HAR","harq":"HARQ","qlike_har":"QLIKE-HAR","garch":"GARCH","xgboost":"XGBoost","lstm":"LSTM","dlinear":"DLinear","patchtst":"PatchTST","itransformer":"iTransformer","timebridge":"TimeBridge","HC":"HorizonBridge-HC"}

def directory(model,w,seed,chunk=-1,smoke=False):
    root=OUT/("smoke" if smoke else "fits")/model/f"w{w}"/f"seed{seed}"
    return root/f"chunk{chunk}" if chunk>=0 else root

def prepare():
    data,manifest,sha=parent.load_data()
    assert sha==json.loads((parent.OUT/"protocol.json").read_text())["support_sha256"]
    protocol={"experiment_id":"H22_ALL_PAPER_MODELS_WINDOW_CONTROL_0","evidence":"single historical TRAIN forward diagnostic; not formal TEST",
        "support_sha256":sha,"parent_protocol_sha256":parent.sha(parent.OUT/"protocol.json"),
        "reused_prediction_sha256":parent.sha(parent.OUT/"predictions.npz"),"paper_models":list(PAPER),"assets":65,"seeds":list(parent.SEEDS),
        "splits":json.loads((parent.OUT/"protocol.json").read_text())["splits"],
        "normalization":"same per-asset common mature FIT-origin statistics as parent, identical at both windows; no rolling-window scaler refit",
        "windows":[22,96],"native_baselines":"HAR/QLIKE-HAR 1/5/22 lags; HARQ 22-day BPQ contract; GARCH full causal return filtering and fixed parameters fitted through last common FIT origin. Fit once and reuse in both tables; not assigned artificial sequence windows.",
        "lstm":"official LSTM32+q0/head16; raw Log-MSE sum per batch times equal-asset weight, AdamW .001/.0001, batch64, clip1, epochs30, patience6",
        "dlinear":"official standard DLinear kernel25, shared linear maps, current-log-RV channel inverse scaling; raw mean MSE times equal-asset weight, AdamW .001/.0001, batch64, clip1, epochs30, patience6; distinct from HC DLE target normalization",
        "xgboost":"per-asset flattened Base15 history+q0, 300 trees/depth4/lr.03/subsample.8/colsample.8, official remaining defaults, no early stopping, 3 seeds",
        "timebridge":"official per-asset architecture period8/dmodel64/heads2/FF128/IA1/PD1/CA1; 22 real observations left-replicated twice to 24, 96 unchanged; Adam .0001, batch32, source one-step MAE objective, inner MSE selection, max50/patience10/source lr decay",
        "ranking":"four losses within asset then asset/seed means; average of four within-table ranks; ties average ranks; ALL65, NO_CRYPTO60, US40, CHINA20, CRYPTO5 fixed before new scores",
        "query_policy":"report all completed cells; no query tuning, source/model/window/asset selection or formal paper replacement",
        "test_used_for_fit_or_score":False}
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/"protocol.json"
    if path.exists():assert json.loads(path.read_text())==protocol
    else:parent.save_json(path,protocol)
    parent.save_json(OUT/"preflight.json",{"status":"PASS","support_sha256":sha,"counts":{s:sum(len(v["origins"][s]) for v in manifest.values()) for s in ("TRAIN","SELECT","EVAL")},"global_maturity_violations":0,"assets":len(data["H22"]),"parent_audit_sha256":parent.sha(parent.OUT/"audit.json")})
    print(json.dumps(protocol),flush=True)

def key(d,i):
    from publication_benchmark.framework import PredictionKey
    return PredictionKey(d.asset,"H22_POINT",str(d.target_dates[i]))

def stat_fit(data,model):
    import pandas as pd
    from baselines import LogHAR,QLIKEHAR
    from publication_benchmark.easy_batch import HARQAdapter,HARQTrainingBatch,HARQForecastRequest,GARCHAdapter,GARCHForecastRequest
    fitted={};parts={}
    for a,d in sorted(data.items()):
        train=d.indices["TRAIN"];query=d.indices["EVAL"]
        frame=pd.DataFrame(d.values,columns=parent.base.BASE15)
        frame["target"]=d.target
        if model in ("log_har","qlike_har"):
            adapter=(LogHAR if model=="log_har" else QLIKEHAR)().fit(frame,train,target_column="target")
            prediction=adapter.predict(frame,query)
        elif model=="harq":
            histories=parent.windows(d,train,22).astype(np.float64)
            # Preserve RV/RQ double precision in the published level regression.
            rv=np.exp(np.stack([d.values[i-21:i+1,14] for i in train]))
            rq=np.stack([d.values[i-21:i+1,13] for i in train])
            adapter=HARQAdapter().fit((HARQTrainingBatch(a,rv,rq,np.exp(d.target[train])),))
            requests=[HARQForecastRequest(key(d,i),np.exp(d.values[i-21:i+1,14]),d.values[i-21:i+1,13]) for i in query]
            prediction=[r.y_pred_log_rv for r in adapter.predict(requests)]
        else:
            endpoint=int(train[-1]);assert d.dates[endpoint]<parent.INNER
            adapter=GARCHAdapter().fit({a:d.values[:endpoint+1,0]})
            requests=[GARCHForecastRequest(key(d,i),d.values[:int(i)+1,0]) for i in query]
            prediction=[r.y_pred_log_rv for r in adapter.predict(requests)]
        fitted[a]=adapter;parts[a]=(query,np.asarray(prediction,dtype=np.float64))
    return fitted,parent.record(data,parts)

def scaled(d,ix,w):
    st=d.statistics
    x=(parent.windows(d,ix,w)-st.feature_mean.astype(np.float32))/st.feature_std.astype(np.float32)
    q=((d.q0[ix]-st.q0_mean)/st.q0_std).astype(np.float32)[:,None]
    return torch.from_numpy(x),torch.from_numpy(q),torch.from_numpy(d.target[ix].astype(np.float32)[:,None])

def shared_net(model,w,seed):
    from baselines.lstm import LSTMConfig, _LSTMHead
    from baselines.dlinear import DLinearConfig, _DLinear
    config=LSTMConfig(history_length=w,seed=seed) if model=="lstm" else DLinearConfig(sequence_length=w,seed=seed)
    return (_LSTMHead(config) if model=="lstm" else _DLinear(config)),dataclasses.asdict(config)

def shared_fit(data,model,w,seed,epochs,device):
    torch.manual_seed(seed);net,config=shared_net(model,w,seed);net.to(device)
    tensors={(a,s):scaled(d,d.indices[s],w) for a,d in data.items() for s in ("TRAIN","SELECT")}
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    def forward(x,q,st):
        if model=="lstm":return st.target_mean+st.target_std*net(x,q)
        return np.float32(st.feature_mean[14])+np.float32(st.feature_std[14])*net(x)[:,0,14:15]
    best=None;lossbest=float("inf");stale=0;selected=None;history=[]
    for epoch in range(epochs):
        net.train()
        for ordinal,a in enumerate(sorted(data)):
            x,q,y=tensors[a,"TRAIN"];n=len(y);st=data[a].statistics
            order=np.random.default_rng(seed+epoch*1009+ordinal).permutation(n)
            for k in range(0,n,64):
                ix=order[k:k+64]
                prediction=forward(x[ix].to(device),q[ix].to(device),st)
                loss=F.mse_loss(prediction,y[ix].to(device),reduction="sum" if model=="lstm" else "mean")*len(ix)/(len(data)*n)
                assert torch.isfinite(loss)
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        net.eval();losses=[]
        with torch.no_grad():
            for a in sorted(data):
                x,q,y=tensors[a,"SELECT"]
                p=torch.cat([forward(x[k:k+256].to(device),q[k:k+256].to(device),data[a].statistics).cpu() for k in range(0,len(y),256)])
                losses.append(float(F.mse_loss(p,y)))
        value=float(np.mean(losses));history.append(value)
        print(json.dumps({"epoch":epoch+1,"inner_log_mse":value}),flush=True)
        if value<lossbest:lossbest=value;selected=epoch+1;stale=0;best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            stale+=1
            if stale>=6:break
    assert best is not None
    net.load_state_dict(best);net.eval();parts={}
    with torch.no_grad():
        for a,d in sorted(data.items()):
            ix=d.indices["EVAL"];x,q,_=scaled(d,ix,w)
            p=np.concatenate([forward(x[k:k+256].to(device),q[k:k+256].to(device),d.statistics).cpu().numpy().reshape(-1) for k in range(0,len(ix),256)])
            parts[a]=(ix,p)
    checkpoint={"state_dict":best,"config":config,"statistics":{a:vars(d.statistics) for a,d in data.items()},"selected_epoch":selected,"history":history}
    return checkpoint,parent.record(data,parts),sum(p.numel() for p in net.parameters())

def xgb_fit(data,w,seed,smoke):
    from publication_benchmark.easy_batch import XGBoostConfig
    from xgboost import XGBRegressor
    config=dataclasses.asdict(XGBoostConfig(random_state=seed));models={};parts={}
    for a,d in sorted(data.items()):
        st=d.statistics
        def features(ix):
            x,q,_=scaled(d,ix,w)
            return np.concatenate((x.numpy().reshape(len(ix),-1),q.numpy()),axis=1)
        net=XGBRegressor(objective=config["objective"],n_estimators=2 if smoke else config["n_estimators"],max_depth=config["max_depth"],learning_rate=config["learning_rate"],subsample=config["subsample"],colsample_bytree=config["colsample_bytree"],min_child_weight=config["min_child_weight"],reg_lambda=config["reg_lambda"],reg_alpha=config["reg_alpha"],random_state=seed,n_jobs=1,verbosity=0)
        train=d.indices["TRAIN"];net.fit(features(train),(d.target[train]-st.target_mean)/st.target_std)
        ix=d.indices["EVAL"];parts[a]=(ix,st.target_mean+st.target_std*net.predict(features(ix)));models[a]=net
    return {"models":models,"config":config,"statistics":{a:vars(d.statistics) for a,d in data.items()}},parent.record(data,parts)

def tb_inputs(d,ix,w):
    from publication_benchmark.framework import time_marks
    x,_,y=scaled(d,ix,w)
    dates=time_marks(d.dates)
    marks=np.stack([dates[i-w+1:i+1] for i in ix]).astype(np.float32)
    if w==22:
        x=torch.cat((x[:,:1].repeat(1,2,1),x),1)
        marks=np.concatenate((np.repeat(marks[:,:1],2,axis=1),marks),axis=1)
    return x,torch.from_numpy(marks),y

def tb_model(w):
    from publication_benchmark.framework import TB_CONFIG
    from baselines.timebridge import Model
    config={**TB_CONFIG,"seq_len":24 if w==22 else 96,"num_p":None}
    return Model(SimpleNamespace(**config)),config

def tb_fit(data,w,seed,dest,smoke,device):
    reports={};parts={}
    for a,d in sorted(data.items()):
        checkpoint=dest/f"{a}.pt";marker=dest/f"{a}.json"
        if checkpoint.exists() and marker.exists():
            meta=json.loads(marker.read_text());assert meta["checkpoint_sha256"]==parent.sha(checkpoint)
            state=torch.load(checkpoint,map_location="cpu",weights_only=False)
            net,_=tb_model(w);net.load_state_dict(state["state_dict"]);net.to(device)
        else:
            from publication_benchmark.framework import seed_everything
            seed_everything(seed);net,config=tb_model(w);net.to(device)
            tx,tm,ty=tb_inputs(d,d.indices["TRAIN"],w);sx,sm,sy=tb_inputs(d,d.indices["SELECT"],w)
            st=d.statistics;ym=np.float32(st.feature_mean[14]);ys=np.float32(st.feature_std[14])
            ty=(ty-ym)/ys;sy=(sy-ym)/ys
            optimizer=torch.optim.Adam(net.parameters(),lr=.0001);generator=torch.Generator().manual_seed(seed)
            best=None;bestloss=float("inf");stale=0;selected=None;history=[]
            for epoch in range(2 if smoke else 50):
                net.train()
                for indices in torch.randperm(len(tx),generator=generator).split(32):
                    p=net(tx[indices].to(device),tm[indices].to(device),None,None)[:,-1,14:15]
                    loss=(p-ty[indices].to(device)).abs().mean();assert torch.isfinite(loss)
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
                    optimizer.step()
                net.eval()
                with torch.no_grad():
                    p=net(sx.to(device),sm.to(device),None,None)[:,-1,14:15]
                    value=float(F.mse_loss(p,sy.to(device)))
                history.append(value)
                if value<bestloss:bestloss=value;stale=0;selected=epoch+1;best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                else:
                    stale+=1
                    if stale>=10:break
                if epoch+1>=3:
                    for group in optimizer.param_groups:group["lr"]=.0001*(.9**(epoch+1-3))
            assert best is not None
            state={"state_dict":best,"config":config,"statistics":vars(st),"selected_epoch":selected,"history":history}
            torch.save(state,checkpoint);net.load_state_dict(best)
            meta={"asset":a,"selected_epoch":selected,"parameter_count":sum(p.numel() for p in net.parameters()),"checkpoint_sha256":parent.sha(checkpoint)}
            parent.save_json(marker,meta)
        net.eval();ix=d.indices["EVAL"];x,m,_=tb_inputs(d,ix,w);st=d.statistics
        with torch.no_grad():p=net(x.to(device),m.to(device),None,None)[:,-1,14].cpu().numpy()
        parts[a]=(ix,np.float32(st.feature_mean[14])+np.float32(st.feature_std[14])*p);reports[a]=meta
        print(json.dumps(meta),flush=True)
        del net
    return reports,parent.record(data,parts)

def fit(model,w,seed,chunk=-1,smoke=False):
    assert (OUT/"protocol.json").exists()
    torch.set_num_threads(2)
    dest=directory(model,w,seed,chunk,smoke);dest.mkdir(parents=True,exist_ok=True)
    marker=dest/"complete.json"
    if marker.exists():
        old=json.loads(marker.read_text());assert old["prediction_sha256"]==parent.sha(dest/"predictions.npz");return old
    all_data,_,sha=parent.load_data(smoke)
    if not smoke:assert sha==json.loads((OUT/"protocol.json").read_text())["support_sha256"]
    data=all_data["H22"]
    if model=="timebridge" and chunk>=0 and not smoke:
        assets=sorted(data)[chunk::8];data={a:data[a] for a in assets}
    start=time.time();device=torch.device("cuda" if torch.cuda.is_available() else "cpu");params=None
    if model in STAT:
        objects,row=stat_fit(data,model);checkpoint=dest/"checkpoint.pkl";checkpoint.write_bytes(pickle.dumps(objects,protocol=pickle.HIGHEST_PROTOCOL));extra={"checkpoint_sha256":parent.sha(checkpoint)}
    elif model=="xgboost":
        objects,row=xgb_fit(data,w,seed,smoke);checkpoint=dest/"checkpoint.pkl";checkpoint.write_bytes(pickle.dumps(objects,protocol=pickle.HIGHEST_PROTOCOL));extra={"checkpoint_sha256":parent.sha(checkpoint)}
    elif model in ("lstm","dlinear"):
        objects,row,params=shared_fit(data,model,w,seed,2 if smoke else 30,device);checkpoint=dest/"checkpoint.pt";torch.save(objects,checkpoint);extra={"checkpoint_sha256":parent.sha(checkpoint),"selected_epoch":objects["selected_epoch"]}
    else:
        reports,row=tb_fit(data,w,seed,dest,smoke,device);extra={"assets":reports};params=next(iter(reports.values()))["parameter_count"]
    assert np.isfinite(row["prediction"]).all()
    bridge.atomic_npz(dest/"predictions.npz",**row)
    result={"status":"FIT_COMPLETE","model":model,"window":w,"seed":seed,"chunk":chunk,"asset_count":len(data),"support_sha256":sha,"prediction_sha256":parent.sha(dest/"predictions.npz"),"elapsed_seconds":time.time()-start,"parameter_count":params,"test_used_for_fit_or_score":False,**extra}
    parent.save_json(marker,result);return result

def tasks():
    cpu=[(m,0,2026,-1) for m in STAT]+[("xgboost",w,s,-1) for w in (96,22) for s in parent.SEEDS]
    # Start long-window TimeBridge first, then alternate other neural families.
    gpu=[("timebridge",96,s,0) for s in parent.SEEDS]+[(m,96,s,-1) for m in ("lstm","dlinear") for s in parent.SEEDS]
    gpu += [("timebridge",w,s,c) for c in range(8) for w in (96,22) for s in parent.SEEDS if not (w==96 and c==0)]
    gpu += [(m,22,s,-1) for m in ("lstm","dlinear") for s in parent.SEEDS]
    return cpu,gpu

def load_prediction(model,w,seed):
    if model in STAT:paths=[directory(model,0,2026)]
    elif model=="timebridge":paths=[directory(model,w,seed,c) for c in range(8)]
    else:paths=[directory(model,w,seed)]
    parts=[]
    for dest in paths:
        meta=json.loads((dest/"complete.json").read_text());assert parent.sha(dest/"predictions.npz")==meta["prediction_sha256"]
        with np.load(dest/"predictions.npz",allow_pickle=False) as z:parts.append({k:z[k] for k in z.files})
    row={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};order=np.lexsort((row["origin"],row["asset"]))
    return {k:v[order] for k,v in row.items()}

def csv_write(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarize():
    from scipy.stats import rankdata
    protocol=json.loads((OUT/"protocol.json").read_text());assert protocol["reused_prediction_sha256"]==parent.sha(parent.OUT/"predictions.npz")
    records={};assetrows=[]
    with np.load(parent.OUT/"predictions.npz",allow_pickle=False) as z:
        for model in PAPER:
            for w in (22,96):
                for s in parent.SEEDS:
                    if model in ("HC","itransformer","patchtst"):
                        prefix=f"{model}_w{w}_s{s}_";row={k:z[prefix+k] for k in ("asset","market","origin","target_date","target","prediction")}
                    else:row=load_prediction(model,w,s)
                    reference={k:z[f"HC_w22_s2026_{k}"] for k in ("asset","market","origin","target_date","target")}
                    # Parent's compact export omits numerical asset_id; compare
                    # actual asset/date identities and targets directly.  Chunk
                    # local integer IDs must never act as global identities.
                    for k in reference:
                        assert np.array_equal(reference[k],row[k]),(model,w,s,k,"support mismatch")
                    records[model,w,s]=row
                    for a in np.unique(row["asset"]):
                        use=row["asset"]==a;assetrows.append({"model":model,"window":w,"seed":s,"asset":a,"market":row["market"][use][0],**bridge.metrics(row["target"][use],row["prediction"][use])})
    summaries=[]
    for block in ("ALL65","NO_CRYPTO60","US40","CHINA20","CRYPTO5"):
        for w in (22,96):
            group=[]
            for model in PAPER:
                selected=[r for r in assetrows if r["model"]==model and r["window"]==w and (block=="ALL65" or block=="NO_CRYPTO60" and r["market"]!="binance_spot" or bridge.market_block(r["market"])==block)]
                group.append({"model":model,"display":DISPLAY[model],"window":w,"block":block,**{m:float(np.mean([r[m] for r in selected])) for m in bridge.METRICS}})
            for m in bridge.METRICS:
                ranks=rankdata([r[m] for r in group],method="average")
                for r,k in zip(group,ranks):r[m+"_rank"]=float(k)
            for r in group:r["average_rank"]=float(np.mean([r[m+"_rank"] for m in bridge.METRICS]))
            summaries.extend(group)
    csv_write("metrics_asset_seed.csv",assetrows);csv_write("rankings.csv",summaries)
    csv_write("rankings_all65.csv",[r for r in summaries if r["block"]=="ALL65"])
    bridge.atomic_npz(OUT/"predictions.npz",**{f"{m}_w{w}_s{s}_{k}":v for (m,w,s),row in records.items() for k,v in row.items() if k in ("asset","market","origin","target_date","target","prediction")})
    hcranks=[r for r in summaries if r["model"]=="HC"]
    result={"status":"COMPLETE_HISTORICAL_DIAGNOSTIC","paper_model_count":11,"HC_ranks":hcranks,"support_sha256":protocol["support_sha256"],"query_policy":protocol["query_policy"],"native_baselines_shared_between_windows":list(STAT),"timebridge22_padding":"two left repeated rows; only 22 real observations", "test_used_for_fit_or_score":False,"limits":["one short historical forward period","not paper formal TEST ranks","native econometric inputs are not 22/96-step sequence inputs","per-asset TimeBridge versus pooled recurrent/Transformer baselines; topology preserved"]}
    parent.save_json(OUT/"results.json",result);print(json.dumps(result),flush=True)

def launch():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/"controller.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpu,gpu=tasks();alltasks=cpu+gpu
    cpu=[t for t in cpu if not (directory(*t)/"complete.json").exists()];gpu=[t for t in gpu if not (directory(*t)/"complete.json").exists()]
    running={};free=list(range(8));failed=[]
    while cpu or gpu or running:
        for queue,slots in ((gpu,len(free)),(cpu,4-sum(g is None for _,g,_ in running.values()))):
            for _ in range(min(len(queue),slots)):
                t=queue.pop(0);isgpu=t[0] not in STAT and t[0]!="xgboost";g=free.pop(0) if isgpu else None
                model,w,s,c=t;logs=OUT/"logs";logs.mkdir(exist_ok=True);handle=(logs/f"{model}_w{w}_s{s}_c{c}.log").open("a")
                env={**os.environ,"CUDA_VISIBLE_DEVICES":"" if g is None else str(g),"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}
                cmd=[sys.executable,str(Path(__file__).resolve()),"fit","--model",model,"--window",str(w),"--seed",str(s),"--chunk",str(c)]
                process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT);running[process]=(t,g,handle)
        time.sleep(5)
        for p,(t,g,handle) in list(running.items()):
            if p.poll() is None:continue
            handle.close();del running[p]
            if g is not None:free.append(g)
            if p.returncode:failed.append({"task":t,"exit_code":p.returncode})
        parent.save_json(OUT/"status.json",{"status":"RUNNING","total":len(alltasks),"complete":sum((directory(*t)/"complete.json").exists() for t in alltasks),"failed":failed,"pending":len(cpu)+len(gpu),"running":[{"task":t,"gpu":g,"pid":p.pid} for p,(t,g,_) in running.items()]})
    if failed:
        parent.save_json(OUT/"status.json",{"status":"FIT_FAILURE","total":len(alltasks),"failed":failed});return 1
    summarize();parent.save_json(OUT/"status.json",{"status":"COMPLETE_HISTORICAL_DIAGNOSTIC","total":len(alltasks),"complete":len(alltasks),"failed":[]});return 0

def smoke():
    pending=[(m,0) for m in STAT]+[(m,w) for m in SEQ for w in (22,96)];processes=[];gpu=0
    logs=OUT/"smoke_logs";logs.mkdir(exist_ok=True)
    for model,w in pending:
        handle=(logs/f"{model}_w{w}.log").open("w")
        usegpu=model in ("lstm","dlinear","timebridge")
        env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu) if usegpu else "","OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}
        if usegpu:gpu+=1
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"fit","--model",model,"--window",str(w),"--seed","2026","--smoke"],cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
        processes.append((p,handle,model,w))
    failures=[]
    for p,handle,model,w in processes:
        code=p.wait();handle.close()
        if code:failures.append({"model":model,"window":w,"exit_code":code})
    result={"status":"PASS" if not failures else "FAIL","tasks":len(processes),"failures":failures};parent.save_json(OUT/"smoke.json",result);print(json.dumps(result),flush=True)
    return int(bool(failures))

def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=("prepare","fit","launch","summarize","smoke"));p.add_argument("--model",choices=STAT+SEQ,default="log_har");p.add_argument("--window",type=int,choices=(0,22,96),default=22);p.add_argument("--seed",type=int,choices=parent.SEEDS,default=2026);p.add_argument("--chunk",type=int,default=-1);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.command=="prepare":prepare()
    elif a.command=="fit":print(json.dumps(fit(a.model,a.window,a.seed,a.chunk,a.smoke)),flush=True)
    elif a.command=="summarize":
        summarize();parent.save_json(OUT/"status.json",{"status":"COMPLETE_HISTORICAL_DIAGNOSTIC","total":sum(map(len,tasks())),"complete":sum(map(len,tasks())),"failed":[]})
    elif a.command=="smoke":return smoke()
    else:return launch()
    return 0

if __name__=="__main__":raise SystemExit(main())

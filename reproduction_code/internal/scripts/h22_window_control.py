#!/usr/bin/env python3
"""Synchronized historical H22 22/96-step architecture control; no TEST reader."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from internal.scripts import full65_refit as base
from internal.scripts import full65_horizonbridge as bridge
from models.MSDE_Vol import C0

OUT = ROOT / "research_state/paper_c/h22_window_control_0"
SEEDS = (2026, 2027, 2028)
INNER = "2022-07-01"
EVAL = "2022-10-03"
END = "2022-12-29"
MODELS = ("c0", "dle", "itransformer", "patchtst")


def sha(path):
    return bridge.sha(path)


def save_json(path, value):
    bridge.atomic_json(path, value)


def directory(horizon, window, seed, model, smoke=False):
    return OUT / ("smoke" if smoke else "fits") / horizon / f"w{window}" / f"seed{seed}" / model


def read_train(horizon, asset, path):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        assert base.REQUIRED.issubset(reader.fieldnames)
        for row in reader:
            if row["split"].lower() in ("val", "validation", "test") or row["use_for_test"] == "1":
                break
            rows.append(row)
    assert rows and all(r["symbol"] == asset for r in rows)
    dates = np.asarray([r["date"] for r in rows])
    ends = np.asarray([r["target_end_date"] for r in rows])
    assert dates.tolist() == sorted(set(dates.tolist()))
    assert all(r["target_start_date"] == r["target_end_date"] for r in rows)
    assert np.all(ends > dates)
    values = np.asarray([[float(r[k]) for k in base.BASE15] for r in rows])
    target = np.asarray([float(r["target"]) for r in rows])
    eligible = np.asarray([r["use_for_train"] == "1" and r["context_only"] == "0" and r["split"].lower() == "train" for r in rows])
    assert np.isfinite(values).all() and np.isfinite(target).all()
    return SimpleNamespace(asset=asset, market=rows[0]["market"], dates=dates,
                           target_dates=ends, values=values, target=target,
                           eligible=eligible, q0=0.5*np.log(values[:,13])-values[:,14], source_sha=sha(path))


def load_data(smoke=False):
    data = {h: {a: read_train(h, a, p) for a,p in base.asset_paths(h).items()} for h in base.HORIZONS}
    assets = sorted(data["H22"])
    if smoke:
        assets = [a for a in ("AAPL", "CSI300", "CSI1000", "BTCUSDT") if a in assets]
        data = {h: {a:data[h][a] for a in assets} for h in data}
    manifests = {}
    for asset in assets:
        by_h = {}
        for h in data:
            d = data[h][asset]
            pos = np.arange(len(d.dates))
            common = d.eligible & (pos >= 95)
            by_h[h] = {
                "TRAIN": set(d.dates[common & (d.target_dates < INNER)]),
                "SELECT": set(d.dates[common & (d.dates >= INNER) & (d.target_dates < EVAL)]),
                "EVAL": set(d.dates[common & (d.dates >= EVAL) & (d.target_dates < END)]),
            }
        origins = {split: sorted(set.intersection(*(by_h[h][split] for h in data))) for split in ("TRAIN", "SELECT", "EVAL")}
        assert min(map(len,origins.values())) >= 10, (asset,{s:len(x) for s,x in origins.items()})
        if smoke:
            origins = {s: x[-32:] if s=="TRAIN" else x[:12] for s,x in origins.items()}
        for h in data:
            d = data[h][asset]
            mapping = {str(x):i for i,x in enumerate(d.dates)}
            d.indices = {s:np.asarray([mapping[x] for x in origins[s]],dtype=np.int64) for s in origins}
            ix = d.indices["TRAIN"]
            std = d.values[ix].std(0); std[std < 1e-8] = 1.0
            d.statistics = SimpleNamespace(feature_mean=d.values[ix].mean(0),feature_std=std,
                q0_mean=float(d.q0[ix].mean()),q0_std=max(float(d.q0[ix].std()),1e-8),
                target_mean=float(d.target[ix].mean()),target_std=float(d.target[ix].std()))
            assert d.statistics.target_std>0
            assert max(d.target_dates[ix]) < INNER
            assert max(d.target_dates[d.indices["SELECT"]]) < EVAL
            assert max(d.target_dates[d.indices["EVAL"]]) < END
        for h in ("H1","H5"):
            for s in origins:
                lhs=data[h][asset];rhs=data["H22"][asset]
                assert np.array_equal(lhs.values[lhs.indices[s]],rhs.values[rhs.indices[s]]), (asset,h,s,"features")
        manifests[asset] = {"market":data["H22"][asset].market,"origins":origins,
            "source_sha256":{h:data[h][asset].source_sha for h in data}}
    support_sha = base._sha_obj(manifests)
    return data, manifests, support_sha


def prepare():
    data,manifest,support_sha=load_data()
    protocol={
        "experiment_id":"H22_WINDOW_LENGTH_ARCHITECTURE_CONTROL_0",
        "evidence":"historical TRAIN forward diagnostic; not independent TEST",
        "assets":65,"seeds":SEEDS,"windows":[22,96],"target":"log RV at t+22; single point",
        "splits":{"fit_target_before":INNER,"inner_origin_from":INNER,"inner_target_before":EVAL,
                  "query_origin_from":EVAL,"query_target_before":END},
        "support":"all windows/models and H1/H5 calibration anchors share exact origins per asset; 96-step eligible TRAIN only",
        "scalers":"per-asset common mature FIT origins only, identical across window lengths",
        "optimizer":{"AdamW_lr":.001,"weight_decay":.0001,"batch":64,"epochs":30,"clip":1.0,
                     "C0_DLE_patience":6,"transformer":"30 epochs and best INNER equal-asset raw Log-MSE"},
        "HC":"C0/DLE independently refit; monotone two-parameter router jointly fitted on INNER H1/H5/H22; H1/H5 anchors fixed at 22; per-market H22 SHIFT refit on FIT/INNER; H5-derived center fixed and shared across H22 windows",
        "transformers":"original architecture/config except seq_len; PatchTST patch_len16 stride8 retained; input/head dimensions and parameter count change as required and are reported",
        "primary":"65-asset equal-asset then equal-seed Log-MSE",
        "companions":"QLIKE, log-MAE, mean asset log-RMSE; US40/CHINA20/CRYPTO5 and fixed 60-asset subset",
        "uncertainty":"paired calendar-month bootstrap with all same-date asset/seed dependence retained, 2000 draws",
        "interpretation":"point differences and uncertainty reported for all six cells; do not pick a new protocol or exclude assets based on results",
        "test_accessed":False,"support_sha256":support_sha,
    }
    if (OUT/"protocol.json").exists():
        assert json.loads((OUT/"protocol.json").read_text()) == json.loads(json.dumps(protocol))
    else:
        save_json(OUT/"protocol.json",protocol)
    save_json(OUT/"support_manifest.json",manifest)
    report={"status":"PREFLIGHT_PASS","assets":len(manifest),"support_sha256":support_sha,
        "counts":{s:sum(len(v["origins"][s]) for v in manifest.values()) for s in ("TRAIN","SELECT","EVAL")},
        "global_fit_maturity_violations":0,"global_select_maturity_violations":0,
        "formalVAL_TEST_numeric_read":False,"TRAIN_context_numeric_read":True,
        "per_market":{m:{s:sum(len(v["origins"][s]) for v in manifest.values() if v["market"]==m) for s in ("TRAIN","SELECT","EVAL")} for m in sorted({v["market"] for v in manifest.values()})}}
    save_json(OUT/"preflight.json",report)
    print(json.dumps(report),flush=True)


from models.MSDE_Vol import WindowDLE


def record(data,predictions):
    out={k:[] for k in ("asset","market","asset_id","origin","target_date","target","prediction","target_std")}
    for asset_id,asset in enumerate(sorted(data)):
        d=data[asset];ix,pr=predictions[asset];n=len(ix)
        for k,v in {"asset":[asset]*n,"market":[d.market]*n,"asset_id":[asset_id]*n,
                    "origin":d.dates[ix],"target_date":d.target_dates[ix],"target":d.target[ix],
                    "prediction":pr,"target_std":[d.statistics.target_std]*n}.items():out[k].extend(v)
    return {k:np.asarray(v,dtype=np.int64 if k=="asset_id" else np.float64 if k in ("target","prediction","target_std") else str) for k,v in out.items()}


def windows(d,ix,w):
    return np.stack([d.values[i-w+1:i+1] for i in ix]).astype(np.float32)


def run_fit(horizon,window,seed,model,smoke=False):
    torch.set_num_threads(2)
    assert (OUT/"protocol.json").is_file() and (OUT/"preflight.json").is_file(), "prepare before fitting"
    dest=directory(horizon,window,seed,model,smoke);dest.mkdir(parents=True,exist_ok=True)
    marker=dest/"complete.json"
    if marker.exists():
        old=json.loads(marker.read_text());assert old["prediction_sha256"]==sha(dest/"predictions.npz") and old["checkpoint_sha256"]==sha(dest/"checkpoint.pt")
        return old
    data,_,support_sha=load_data(smoke);data=data[horizon]
    torch.manual_seed(seed);np.random.seed(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start=time.time();epochs=2 if smoke else 30
    history=[];gradient_finite=True
    if model in ("c0","dle"):
        net=(C0() if model=="c0" else WindowDLE(window)).to(device)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        tensors={}
        for a,d in data.items():
            for split in ("TRAIN","SELECT"):
                ix=d.indices[split];st=d.statistics
                x=(windows(d,ix,window)-st.feature_mean.astype(np.float32))/st.feature_std.astype(np.float32)
                q=((d.q0[ix]-st.q0_mean)/st.q0_std).astype(np.float32)[:,None]
                tensors[a,split]=(torch.from_numpy(x),torch.from_numpy(q),torch.from_numpy(d.target[ix].astype(np.float32)[:,None]))
        def raw(xx,qq,st):
            standardized=net(xx,qq) if model=="c0" else net(xx)
            return st.target_mean+st.target_std*standardized
        best,best_loss,selected,stale=None,float("inf"),None,0
        for epoch in range(epochs):
            net.train()
            for ordinal,a in enumerate(sorted(data)):
                st=data[a].statistics;x,q,y=tensors[a,"TRAIN"];n=len(y)
                order=np.random.default_rng(seed+epoch*1009+ordinal).permutation(n)
                for k in range(0,n,64):
                    ix=order[k:k+64]
                    loss=F.mse_loss(raw(x[ix].to(device),q[ix].to(device),st),y[ix].to(device))*(len(ix)/(len(data)*n))
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    assert torch.isfinite(loss)
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True);optimizer.step()
            net.eval();losses=[]
            with torch.no_grad():
                for a in sorted(data):
                    x,q,y=tensors[a,"SELECT"]
                    parts=[raw(x[k:k+256].to(device),q[k:k+256].to(device),data[a].statistics).cpu() for k in range(0,len(y),256)]
                    losses.append(float(F.mse_loss(torch.cat(parts),y)))
            value=float(np.mean(losses));history.append(value)
            print(json.dumps({"epoch":epoch+1,"inner_log_mse":value}),flush=True)
            if value<best_loss:
                best_loss=value;selected=epoch+1;stale=0;best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            else:
                stale+=1
                if stale>=6:break
        assert best is not None;net.load_state_dict(best);net.eval()
        records={}
        with torch.no_grad():
            for split in ("TRAIN","SELECT","EVAL"):
                parts={}
                for a,d in sorted(data.items()):
                    ix=d.indices[split];st=d.statistics
                    x=torch.from_numpy((windows(d,ix,window)-st.feature_mean.astype(np.float32))/st.feature_std.astype(np.float32))
                    q=torch.from_numpy(((d.q0[ix]-st.q0_mean)/st.q0_std).astype(np.float32)[:,None])
                    p=np.concatenate([raw(x[k:k+256].to(device),q[k:k+256].to(device),st).cpu().numpy().reshape(-1) for k in range(0,len(ix),256)])
                    parts[a]=(ix,p)
                records[split]=record(data,parts)
    else:
        from publication_benchmark import framework as ta
        from publication_benchmark.framework import ITransformerAdapter,PatchTSTAdapter
        from publication_benchmark.framework import load_itransformer,load_patchtst
        from publication_benchmark.framework import PredictionKey
        ta.HISTORY=window
        base._install_bounded_transformer_fit()
        config=ta.model_config(model);config.seq_len=window
        adapter_cls=ITransformerAdapter if model=="itransformer" else PatchTSTAdapter
        adapter=adapter_cls.__new__(adapter_cls)
        adapter.statistics={a:d.statistics for a,d in data.items()};adapter.seed=seed;adapter.device=device;adapter.config=config
        loader=load_itransformer if model=="itransformer" else load_patchtst
        model_cls,adapter.loader_origins=loader();torch.manual_seed(seed)
        adapter.model=model_cls(config).to(device);adapter.selected_epoch=None
        def batch(split):
            keys=[];values=[];targets=[]
            for a,d in sorted(data.items()):
                ix=d.indices[split];keys.extend(ta_key(a,d,i) for i in ix);values.append(windows(d,ix,window));targets.append(d.target[ix].astype(np.float32))
            return ta.TransformerBatch(tuple(keys),np.concatenate(values),"VAL_SELECT" if split=="SELECT" else "VAL_EVAL" if split=="EVAL" else "TRAIN",np.concatenate(targets))
        def ta_key(a,d,i):return PredictionKey(a,base.HORIZONS[horizon]["dataset"],str(d.target_dates[i]))
        adapter.fit(batch("TRAIN"),batch("SELECT"),max_epochs=epochs)
        assert adapter.last_fit_audit["gradient_finite"] and adapter.last_fit_audit["parameter_finite"]
        selected=adapter.selected_epoch;net=adapter.model;records={}
        for split in ("TRAIN","SELECT","EVAL"):
            whole=batch(split);prediction=[]
            for k in range(0,len(whole.keys),128):
                sub=ta.TransformerBatch(whole.keys[k:k+128],whole.x_history[k:k+128],"VAL_SELECT",whole.target_log_rv[k:k+128])
                prediction.extend(adapter.predict(sub).tolist())
            parts={};offset=0
            for a,d in sorted(data.items()):
                ix=d.indices[split];parts[a]=(ix,np.asarray(prediction[offset:offset+len(ix)]));offset+=len(ix)
            records[split]=record(data,parts)
        history=adapter.last_fit_audit
    checkpoint={"state_dict":{k:v.detach().cpu() for k,v in net.state_dict().items()},
                "statistics":{a:vars(d.statistics) for a,d in data.items()},"window":window,"horizon":horizon,
                "seed":seed,"model":model,"selected_epoch":selected,"support_sha256":support_sha}
    torch.save(checkpoint,dest/"checkpoint.pt")
    for row in records.values():assert np.isfinite(row["prediction"]).all()
    bridge.atomic_npz(dest/"predictions.npz",**{f"{s}_{k}":v for s,r in records.items() for k,v in r.items()})
    result={"status":"FIT_COMPLETE","horizon":horizon,"window":window,"seed":seed,"model":model,
            "asset_count":len(data),"support_sha256":support_sha,"selected_epoch":selected,
            "parameter_count":sum(p.numel() for p in net.parameters()),"history":history,
            "elapsed_seconds":time.time()-start,"checkpoint_sha256":sha(dest/"checkpoint.pt"),
            "prediction_sha256":sha(dest/"predictions.npz"),"test_accessed":False}
    save_json(marker,result);return result


def load_fit(h,w,seed,model):
    dest=directory(h,w,seed,model)
    complete=json.loads((dest/"complete.json").read_text())
    assert complete["prediction_sha256"]==sha(dest/"predictions.npz")
    with np.load(dest/"predictions.npz",allow_pickle=False) as z:
        return {s:{k:z[f"{s}_{k}"] for k in ("asset","market","asset_id","origin","target_date","target","prediction","target_std")} for s in ("TRAIN","SELECT","EVAL")}


def score(row,p,use=None):
    if use is None:use=np.ones(len(p),dtype=bool)
    vals=[bridge.metrics(row["target"][use & (row["asset"]==a)],p[use & (row["asset"]==a)]) for a in np.unique(row["asset"][use])]
    return {k:float(np.mean([r[k] for r in vals])) for k in bridge.METRICS}


def summarize():
    protocol=json.loads((OUT/"protocol.json").read_text());records={};meta={};hcparams={}
    anchors={}
    for h in ("H1","H5"):
        for seed in SEEDS:
            c=load_fit(h,22,seed,"c0");d=load_fit(h,22,seed,"dle")
            anchors[h,seed]={}
            for s in c:
                bridge.align(c[s],d[s]);anchors[h,seed][s]={**c[s],"c0":c[s]["prediction"],"dle":d[s]["prediction"]}
    for w in (22,96):
        blend=dict(anchors)
        for seed in SEEDS:
            c=load_fit("H22",w,seed,"c0");d=load_fit("H22",w,seed,"dle");blend["H22",seed]={}
            for s in c:
                bridge.align(c[s],d[s]);blend["H22",seed][s]={**c[s],"c0":c[s]["prediction"],"dle":d[s]["prediction"]}
        gates,router=bridge.fit_router(blend);hcparams[f"w{w}"]={"router":router,"shifts":{}}
        for seed in SEEDS:
            rowset=blend["H22",seed]
            for r in rowset.values():r["v1c"]=(1-gates["H22"])*r["c0"]+gates["H22"]*r["dle"]
            prediction=rowset["EVAL"]["v1c"].copy()
            for block in ("US40","CHINA20","CRYPTO5"):
                masks={s:np.asarray([bridge.market_block(x)==block for x in r["market"]]) for s,r in rowset.items()}
                shift=bridge.fit_shift(bridge.subset(rowset["TRAIN"],masks["TRAIN"]),bridge.subset(rowset["SELECT"],masks["SELECT"]),gates["H22"],seed)
                hcparams[f"w{w}"]["shifts"][f"{seed}/{block}"]=shift
                prediction[masks["EVAL"]]+=rowset["EVAL"]["target_std"][masks["EVAL"]]*shift["selected"]["standardized_shift"]
            # Center is derived once from common H5 anchors, independent of H22 window.
            ar=anchors["H5",seed];h5gate=json.loads((OUT/"anchor_router.json").read_text())["gates"]["H5"]
            h5select=(1-h5gate)*ar["SELECT"]["c0"]+h5gate*ar["SELECT"]["dle"]
            h5train=(1-h5gate)*ar["TRAIN"]["c0"]+h5gate*ar["TRAIN"]["dle"]
            for block in ("US40","CHINA20","CRYPTO5"):
                masks={s:np.asarray([bridge.market_block(x)==block for x in ar[s]["market"]]) for s in ("TRAIN","SELECT")}
                tr={**ar["TRAIN"],"v1c":h5train};se={**ar["SELECT"],"v1c":h5select}
                delta=bridge.fit_shift(bridge.subset(tr,masks["TRAIN"]),bridge.subset(se,masks["SELECT"]),h5gate,seed)["selected"]["standardized_shift"]
                h5select[masks["SELECT"]]+=ar["SELECT"]["target_std"][masks["SELECT"]]*delta
            center={}
            for a in np.unique(ar["SELECT"]["asset"]):
                use=ar["SELECT"]["asset"]==a;e=ar["SELECT"]["target"][use]-h5select[use];n=len(e);mu=float(e.mean());scale=float(ar["SELECT"]["target_std"][use][0])
                shrink=abs(mu)/(abs(mu)+float(np.mean(abs(e)))/math.sqrt(n)+1e-12)
                center[a]=float(np.clip(mu*shrink,-.2*scale,.2*scale)) if n>=22 else 0.
            prediction+=np.asarray([.5*center[a] for a in rowset["EVAL"]["asset"]])
            records["HC",w,seed]={**rowset["EVAL"],"prediction":prediction}
            for model in ("itransformer","patchtst","c0","dle"):
                records[model,w,seed]=load_fit("H22",w,seed,model)["EVAL"]
    summary=[];by_asset=[];reference=records["HC",22,2026]
    for (model,w,seed),row in records.items():
        bridge.align({k:reference[k] for k in ("asset","market","asset_id","origin","target_date","target")},{k:row[k] for k in ("asset","market","asset_id","origin","target_date","target")})
        for a in np.unique(row["asset"]):
            use=row["asset"]==a;by_asset.append({"model":model,"window":w,"seed":seed,"asset":a,"market":row["market"][use][0],**bridge.metrics(row["target"][use],row["prediction"][use])})
    for model in ("HC","itransformer","patchtst","c0","dle"):
        for w in (22,96):
            for block in ("ALL65","NO_CRYPTO60","US40","CHINA20","CRYPTO5"):
                rows=[r for r in by_asset if r["model"]==model and r["window"]==w and (block=="ALL65" or block=="NO_CRYPTO60" and r["market"]!="binance_spot" or bridge.market_block(r["market"])==block)]
                summary.append({"model":model,"window":w,"block":block,**{m:float(np.mean([r[m] for r in rows])) for m in bridge.METRICS}})
    # Paired month bootstrap: each sampled month carries all seeds/assets jointly.
    months=np.unique(np.char.substr(reference["origin"],0,7)) if hasattr(np.char,"substr") else np.unique([x[:7] for x in reference["origin"]])
    rng=np.random.default_rng(20261002);draws=rng.integers(0,len(months),size=(2000,len(months)));counts=np.stack([(draws==i).sum(1) for i in range(len(months))],1)
    comparisons=[]
    for model in ("HC","itransformer","patchtst"):
        losses=[]
        for w in (22,96):
            cube=[]
            for seed in SEEDS:
                row=records[model,w,seed];error=row["prediction"]-row["target"]
                seedcube=[]
                for a in np.unique(row["asset"]):
                    mask=row["asset"]==a;assetcube=[]
                    for month in months:
                        use=mask & np.asarray([x.startswith(str(month)) for x in row["origin"]]);assetcube.append([float(np.sum(error[use]**2)),float(np.sum(np.expm1(-error[use])+error[use])),int(use.sum())])
                    seedcube.append(assetcube)
                cube.append(seedcube)
            losses.append(np.asarray(cube))
        for metric_index,m in enumerate(("log_mse","qlike")):
            estimates=[]
            for cube in losses:
                sums=np.einsum("dm,sam->dsa",counts,cube[:,:,:,metric_index]);ns=np.einsum("dm,sam->dsa",counts,cube[:,:,:,2]);estimates.append(np.mean(sums/ns,axis=(1,2)))
            gains=100*(1-estimates[1]/estimates[0]);gains=gains[np.isfinite(gains)]
            assert len(gains)>=1000
            lower,upper=np.quantile(gains,[.025,.975])
            a=next(r for r in summary if r["model"]==model and r["window"]==22 and r["block"]=="ALL65")[m];b=next(r for r in summary if r["model"]==model and r["window"]==96 and r["block"]=="ALL65")[m]
            comparisons.append({"model":model,"metric":m,"gain_96_vs_22_pct":100*(1-b/a),"month_bootstrap_95_pct":[float(lower),float(upper)],"valid_bootstrap_draws":len(gains)})
    def write_csv(name,rows):
        with (OUT/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=tuple(rows[0]));writer.writeheader();writer.writerows(rows)
    write_csv("metrics_asset_seed.csv",by_asset);write_csv("metrics_summary.csv",summary)
    archive={f"{model}_w{w}_s{seed}_{k}":v for (model,w,seed),r in records.items() for k,v in r.items() if k in ("asset","market","origin","target_date","target","prediction")}
    bridge.atomic_npz(OUT/"predictions.npz",**archive)
    save_json(OUT/"calibration.json",hcparams)
    result={"status":"COMPLETE_HISTORICAL_DIAGNOSTIC","comparisons":comparisons,"parameter_counts":{},
        "test_accessed":False,"support_identity":True,"global_maturity_violations":0,
        "bootstrap_month_count":len(months),"limited_month_count":len(months)<6,
        "log_rmse_contract":"compute asset RMSE then average assets and seeds, matching official 47-asset reporting",
        "interpretation_limits":["single historical forward fold","query months may be too few for stable significance","window changes linear input/head parameter counts","prior 65-asset VAL ranks have asynchronous-calendar leakage and a different RMSE aggregation"]}
    for model in MODELS:
        for w in (22,96):
            result["parameter_counts"][f"{model}/{w}"]=json.loads((directory("H22",w,2026,model)/"complete.json").read_text())["parameter_count"]
    save_json(OUT/"results.json",result)
    save_json(OUT/"sha256_manifest.json",{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.suffix!=".log" and p.name not in ("sha256_manifest.json","status.json","controller.lock")})
    print(json.dumps(result),flush=True)


def make_anchor_router():
    records={}
    # Original 22-step H22 arm anchors the H5 center once for both windows.
    for h in base.HORIZONS:
        for seed in SEEDS:
            c=load_fit(h,22,seed,"c0");d=load_fit(h,22,seed,"dle")
            records[h,seed]={}
            for s in c:bridge.align(c[s],d[s]);records[h,seed][s]={**c[s],"c0":c[s]["prediction"],"dle":d[s]["prediction"]}
    _,router=bridge.fit_router(records);save_json(OUT/"anchor_router.json",router)


def launch():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/"controller.lock").open("a+")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=[(h,22,s,m) for h in ("H1","H5") for s in SEEDS for m in ("c0","dle")]
    tasks += [("H22",w,s,m) for w in (22,96) for s in SEEDS for m in MODELS]
    pending=[t for t in tasks if not (directory(*t)/"complete.json").exists()];running={};free=list(range(8));failed=[]
    while pending or running:
        while pending and free:
            task=pending.pop(0);gpu=free.pop(0);h,w,s,m=task
            logdir=OUT/"logs";logdir.mkdir(exist_ok=True);handle=(logdir/f"{h}_w{w}_s{s}_{m}.log").open("a")
            env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu),"OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}
            command=[sys.executable,str(Path(__file__).resolve()),"fit","--horizon",h,"--window",str(w),"--seed",str(s),"--model",m]
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT);running[p]=(task,gpu,handle)
        time.sleep(3)
        for p,(task,gpu,handle) in list(running.items()):
            if p.poll() is None:continue
            handle.close();free.append(gpu);del running[p]
            if p.returncode or not (directory(*task)/"complete.json").exists():failed.append({"task":task,"exit_code":p.returncode})
        save_json(OUT/"status.json",{"status":"RUNNING" if not failed else "FIT_FAILURE","total":len(tasks),"complete":sum((directory(*t)/"complete.json").exists() for t in tasks),"pending":len(pending),"running":[{"task":t,"gpu":g,"pid":p.pid} for p,(t,g,_) in running.items()],"failed":failed,"test_accessed":False})
        if failed:
            for p,(_,_,handle) in running.items():p.terminate();p.wait();handle.close()
            return 1
    make_anchor_router();summarize()
    save_json(OUT/"status.json",{"status":"COMPLETE_HISTORICAL_DIAGNOSTIC","total":len(tasks),"complete":len(tasks),"failed":[],"test_accessed":False})
    return 0


def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=("prepare","fit","launch","summarize"));p.add_argument("--horizon",choices=tuple(base.HORIZONS),default="H22");p.add_argument("--window",type=int,choices=(22,96),default=22);p.add_argument("--seed",type=int,choices=SEEDS,default=2026);p.add_argument("--model",choices=MODELS,default="c0");p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.command=="prepare":prepare()
    elif a.command=="fit":print(json.dumps(run_fit(a.horizon,a.window,a.seed,a.model,a.smoke)),flush=True)
    elif a.command=="summarize":make_anchor_router();summarize()
    else:return launch()
    return 0


if __name__=="__main__":raise SystemExit(main())

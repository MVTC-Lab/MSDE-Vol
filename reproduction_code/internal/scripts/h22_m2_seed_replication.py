"""Seeded core checkpoint selection for the public NE and DLE training entry."""

import json
import pickle

from internal.scripts import h22_local_coordinates as local
from internal.scripts import h22_native_coordinates as native
from internal.scripts.fixed65_fullsplit import file_sha, macro_metrics
from internal.scripts.fixed65_models import record
from publication_benchmark.framework import canonical_metrics


write = native.write


def seed_value(value):
    if isinstance(value,bool) or not isinstance(value,int) or value < 0:
        raise ValueError('Explicit nonnegative integer seed required')
    return value


class SeededNativeDeep(native.NativeDeep):
    def __init__(self,bundle,kind,budget,seed):
        local.CoordinateDeep.__init__(self,bundle,kind,seed_value(seed),'A',budget.device)
        self.budget=budget


def select_core(bundle,kind,folder,budget,seed,*,max_epochs=30,patience=6):
    """Same native core estimation; only seed is supplied instead of hardcoded."""
    budget.use('neural_fits','max_neural_fits')
    train,val=local.validate_roles(bundle)
    folder.mkdir(parents=True,exist_ok=False)
    model=SeededNativeDeep(bundle,kind,budget,seed)
    model.initialize(train)
    history=[];state=None;best=float('inf');best_epoch=0;stale=0
    for epoch in range(1,max_epochs+1):
        model.fit_epoch(train);budget.check()
        before=model.export_state()
        scores=macro_metrics(val,model.predict([r.inputs for r in val]),canonical_metrics)['overall']
        if model.export_state()!=before:raise ValueError('VAL mutated core')
        if scores['log_mse']<best:
            state,best,best_epoch,stale=before,scores['log_mse'],epoch,0
        else:stale+=1
        history.append(dict(epoch=epoch,**scores))
        write(folder/'progress.json',dict(seed=seed,history=history,selected_epoch=best_epoch,total_counts=budget.counts()))
        print(json.dumps(dict(event='CORE_EPOCH',cohort=bundle.cohort['cohort_id'],seed=seed,core=kind,
            epoch=epoch,VAL=scores,selected_epoch=best_epoch,counts=budget.counts())),flush=True)
        if stale>=patience:break
    if state is None:raise ValueError('No selected native core')
    model.restore_state(state)
    if model.export_state()!=state:raise ValueError('Core restore mismatch')
    (folder/'checkpoint.pth').write_bytes(state)
    parts={role:record(bundle,rows,model.predict([r.inputs for r in rows]),model.stats)
           for role,rows in [('TRAIN',train),('VAL',val)]}
    meta=dict(seed=seed,arm='A',core=kind,selected_epoch=best_epoch,trained_epochs=len(history),
        history=history,counts=dict(TRAIN=len(train),VAL=len(val)),checkpoint_sha256=file_sha(folder/'checkpoint.pth'),
        refit_after_selection=False,stopping_reason='own_VAL_patience' if stale>=patience else 'max_epochs')
    write(folder/'complete.json',meta)
    with (folder/'TRAIN_VAL_records.pkl').open('xb') as f:pickle.dump(parts,f,protocol=4)
    return state,parts,meta

"""Select a baseline checkpoint on the complete validation split."""


def rows_signature(rows):
    from internal.scripts.fixed65_fullsplit import digest
    return digest([[r.key.asset,r.key.origin,r.key.target_date,r.key.row_index] for r in rows])


def select_neural(adapter, train, val, maximum, patience):
    """Same original-VAL selection as run_checkpoint_flow, before batch TEST."""
    from internal.scripts.fixed65_fullsplit import _check_rows, macro_metrics
    from publication_benchmark.framework import canonical_metrics
    _check_rows(train, 'TRAIN'); _check_rows(val, 'VAL')
    if {r.key for r in train}.intersection(r.key for r in val):
        raise ValueError('TRAIN/VAL overlap')
    if max(r.key.target_date for r in train) > min(r.key.origin for r in val):
        raise ValueError('TRAIN labels unavailable at VAL')
    adapter.initialize(train)
    best, best_loss, stale, selected, history = None, float('inf'), 0, 0, []
    for epoch in range(1, maximum+1):
        adapter.fit_epoch(train)
        before = adapter.export_state()
        metrics = macro_metrics(val, adapter.predict([r.inputs for r in val]), canonical_metrics)['overall']
        if adapter.export_state() != before: raise ValueError('VAL changed fitted state')
        history.append(dict(epoch=epoch, **metrics))
        if metrics['log_mse'] < best_loss:
            best, best_loss, selected, stale = before, metrics['log_mse'], epoch, 0
        else: stale += 1
        if stale >= patience: break
    if best is None: raise ValueError('no finite selected state')
    adapter.restore_state(best)
    if adapter.export_state() != best: raise ValueError('state restoration differs')
    return best, dict(selected_epoch=selected, trained_epochs=len(history), history=history,
        model_config=adapter.config,
        TRAIN_signature=rows_signature(train), VAL_signature=rows_signature(val),
        counts=dict(TRAIN=len(train), VAL=len(val)), refit_after_selection=False)

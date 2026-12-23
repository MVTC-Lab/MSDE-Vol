"""The ten manuscript baselines, restored from their actual selected states."""

from collections import defaultdict
from tools.weights import weights_dir
from pathlib import Path
from tools.release_runtime import ROOT, checked, read

MODELS = (
    "garch",
    "log_har",
    "qlike_har",
    "harq",
    "dlinear",
    "lstm",
    "timebridge",
    "patchtst",
    "itransformer",
    "xgboost",
)
DETERMINISTIC = MODELS[:4]


def restore_adapter(bundle, model, seed, state, device="cpu"):
    from internal.scripts.formal65_fullsplit_adapters import (
        NativeDeepAdapter,
        NativeStatAdapter,
        NativeXGBAdapter,
    )

    adapter = (
        NativeStatAdapter(bundle, model)
        if model in DETERMINISTIC
        else (
            NativeXGBAdapter(bundle, seed)
            if model == "xgboost"
            else NativeDeepAdapter(bundle, model, seed, device)
        )
    )
    adapter.restore_state(state)
    return adapter


def predict(
    model, horizon, seed, queries, *, plan, root=ROOT, role="VAL", allow_test=False, device="cpu"
):
    import numpy as np
    from internal.scripts.fixed65_models import load_bundle
    from internal.scripts.formal65_repaired_common import queries_role

    root = Path(root).resolve()
    if model not in MODELS:
        raise ValueError("Unregistered baseline")
    if model in DETERMINISTIC and seed != 2026:
        raise ValueError("Deterministic models are evaluated once")
    if role == "TEST" and not allow_test:
        raise PermissionError("TEST requires allow_test=True")
    queries_role(plan, horizon, queries, (role,))
    registry = read(root / "configs/baselines.json")["bindings"]
    groups = defaultdict(list)
    for i, q in enumerate(queries):
        binding = registry[f'{horizon}/{seed}/{model}/{q["asset"]}']
        groups[(binding["cohort"], binding["state"]["path"])].append((i, q, binding))
    prediction = np.empty(len(queries), dtype=np.float64)
    for (cohort, _), items in groups.items():
        assets = sorted({q["asset"] for _, q, _ in items})
        bundle = load_bundle(plan, horizon, cohort, asset_subset=assets)
        spec = items[0][2]["state"]
        adapter = restore_adapter(
            bundle, model, seed, checked(spec, weights_dir(root)).read_bytes(), device
        )
        values = adapter.predict([q for _, q, _ in items])
        prediction[[i for i, _, _ in items]] = values
        del adapter, bundle
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite baseline prediction")
    return prediction

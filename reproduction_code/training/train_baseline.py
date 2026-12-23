"""Original baseline TRAIN fit/VAL selection; default prints a plan only."""

from pathlib import Path
import argparse, json, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        choices=[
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
        ],
    )
    p.add_argument("--horizon", required=True, choices=["H1", "H5_POINT", "H22_POINT"])
    p.add_argument("--seed", type=int, choices=[2026, 2027, 2028], default=2026)
    p.add_argument(
        "--market", required=True, choices=["us_equity_volare", "china_index", "binance_spot"]
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    from tools.release_runtime import load_support
    from baselines.paper_models import DETERMINISTIC

    plan = load_support()
    hp = plan["horizons"][a.horizon]
    markets = {s["asset"]: s["market"] for s in hp["sources"]}
    co = next(c for c in hp["cohorts"] if {markets[x] for x in c["evaluation_assets"]} == {a.market})
    if a.model in DETERMINISTIC and a.seed != 2026:
        p.error("Deterministic models use one fit")
    from training.eligibility import apply_fit_cutoff

    pooled = a.model in ("dlinear", "lstm", "patchtst", "itransformer")
    timing = apply_fit_cutoff(co, a.horizon) if pooled else None
    description = {
        "model": a.model,
        "horizon": a.horizon,
        "seed": a.seed,
        "market": a.market,
        "cohort": co["cohort_id"],
        "TRAIN_fitting": True,
        "pooled_timing": timing,
        "VAL_selection": a.model not in DETERMINISTIC and a.model != "xgboost",
        "TEST_evaluated": False,
        "execute": a.execute,
    }
    print(json.dumps(description), flush=True)
    if not a.execute:
        return
    if a.output.exists():
        raise FileExistsError(a.output)
    from tools.bind_data import inspect_data

    if inspect_data():
        raise FileNotFoundError("Run tools/bind_data.py before training")
    from internal.scripts.fixed65_models import load_bundle
    from internal.scripts.formal65_fullsplit_adapters import (
        NativeDeepAdapter,
        NativeStatAdapter,
        NativeXGBAdapter,
        native_policy,
    )
    from internal.scripts.formal65_external_completion import select_neural

    a.output.mkdir(parents=True)
    for asset in co["evaluation_assets"] if a.model == "timebridge" else [None]:
        subset = (
            [asset]
            if asset
            else co["evaluation_assets"] if a.model in DETERMINISTIC or a.model == "xgboost" else None
        )
        bundle = load_bundle(plan, a.horizon, co["cohort_id"], asset_subset=subset)
        train = bundle.samples("TRAIN")
        val = bundle.samples("VAL")
        if a.model in DETERMINISTIC:
            adapter = NativeStatAdapter(bundle, a.model)
            adapter.fit(train)
            state = adapter.export_state()
            meta = {"selected": "deterministic TRAIN fit"}
        elif a.model == "xgboost":
            adapter = NativeXGBAdapter(bundle, a.seed)
            adapter.fit(train)
            state = adapter.export_state()
            meta = {"selected": "fixed original TRAIN fit"}
        else:
            policy = native_policy(a.model)
            adapter = NativeDeepAdapter(bundle, a.model, a.seed, a.device)
            state, meta = select_neural(adapter, train, val, policy["max_epochs"], policy["patience"])
        dest = a.output / asset if asset else a.output
        dest.mkdir(exist_ok=True)
        (
            dest
            / (
                "checkpoint.pth"
                if a.model not in DETERMINISTIC and a.model != "xgboost"
                else "fitted_state.pkl"
            )
        ).write_bytes(state)
        (dest / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()

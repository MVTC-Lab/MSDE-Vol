"""Frozen 11-model replay; no fitting or model selection. Use registered input data."""

from pathlib import Path
import argparse, csv, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "2"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["all"])
    p.add_argument(
        "--horizons",
        nargs="+",
        choices=["H1", "H5_POINT", "H22_POINT"],
        default=["H1", "H5_POINT", "H22_POINT"],
    )
    p.add_argument("--role", choices=["VAL", "TEST"], default="VAL")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument(
        "--controls",
        action="store_true",
        help="Include matched comparison tables and check the full TEST readout reductions",
    )
    p.add_argument(
        "--statistics", action="store_true", help="Rebuild primary paired comparisons for full TEST"
    )
    a = p.parse_args()
    if a.role == "TEST" and not a.allow_test:
        p.error("Explicit --allow-test is required")
    if a.output.exists():
        raise FileExistsError(a.output)
    from baselines.paper_models import MODELS, DETERMINISTIC, predict
    from paper_release import load_model, query_metadata
    from tools.release_runtime import load_support
    from internal.scripts.fixed65_models import load_bundle
    from publication_benchmark.framework import canonical_metrics
    import numpy as np

    models = ["msde_vol", *MODELS] if a.models == ["all"] else a.models
    if not set(models) <= set(["msde_vol", *MODELS]):
        p.error("Unknown model ID")
    if a.controls and "msde_vol" not in models:
        p.error("Controls require msde_vol")
    if len(set(models)) != len(models) or len(set(a.horizons)) != len(a.horizons):
        p.error("Repeated model or horizon")
    controls = []
    diagnostics = [] if a.controls and a.role == "TEST" and len(a.horizons) == 3 else None
    if a.statistics:
        from evaluation.paired import DailyPanel, HORIZONS

        if (
            a.role != "TEST"
            or set(models) != set(["msde_vol", *MODELS])
            or set(a.horizons) != set(HORIZONS)
        ):
            p.error("--statistics requires all eleven models and all three TEST horizons")
        panel = DailyPanel()
    from tools.bind_data import inspect_data

    missing = inspect_data(ROOT)
    if missing:
        raise FileNotFoundError(f"{len(missing)} data files absent; run tools/bind_data.py first")
    if any(m in MODELS for m in models):
        from tools.weights import weights_dir

        weights_dir(ROOT)
    plan = load_support()
    rows = []
    a.output.mkdir(parents=True)
    for h in a.horizons:
        queries = query_metadata(h, a.role)
        targets = {}
        origins = {}
        target_dates = {}
        for co in plan["horizons"][h]["cohorts"]:
            bundle = load_bundle(plan, h, co["cohort_id"], asset_subset=co["evaluation_assets"])
            for sample in bundle.samples(a.role):
                key = (sample.key.asset, sample.key.row_index)
                targets[key] = sample.target
                origins[key] = sample.key.origin
                if diagnostics is not None:
                    target_dates[key] = sample.key.target_date
        positions = {}
        for i, q in enumerate(queries):
            positions.setdefault(q["asset"], []).append(i)
        markets = {s["asset"]: s["market"] for s in plan["horizons"][h]["sources"]}
        for model in models:
            for seed in [2026] if model in DETERMINISTIC else [2026, 2027, 2028]:
                if model == "msde_vol":
                    fitted = load_model(h, seed, role=a.role, allow_test=a.allow_test)
                    if a.controls:
                        from evaluation.controls import evaluate

                        values, records = evaluate(
                            fitted,
                            queries,
                            targets,
                            diagnostics=diagnostics,
                            target_dates=target_dates,
                        )
                        controls.extend(records)
                    else:
                        values = np.asarray(fitted.predict(queries), dtype=np.float64)
                    del fitted
                else:
                    values = predict(
                        model,
                        h,
                        seed,
                        queries,
                        plan=plan,
                        role=a.role,
                        allow_test=a.allow_test,
                        device=a.device,
                    )
                for asset, ix in positions.items():
                    keys = [(asset, queries[i]["row_index"]) for i in ix]
                    true = np.asarray([targets[k] for k in keys])
                    market = markets[asset]
                    if a.statistics:
                        panel.record(
                            h,
                            market,
                            model,
                            np.asarray([origins[k] for k in keys]),
                            values[ix],
                            true,
                        )
                    rows.append(
                        dict(
                            horizon=h,
                            split=a.role,
                            model=model,
                            seed=seed,
                            asset=asset,
                            market=market,
                            **canonical_metrics(values[ix], true),
                        )
                    )
                if a.save_predictions:
                    with (a.output / f"{model}_{h}_{seed}_predictions.csv").open(
                        "x", newline=""
                    ) as f:
                        w = csv.writer(f)
                        w.writerow(["asset", "row_index", "pred_log_rv"])
                        w.writerows(
                            (q["asset"], q["row_index"], float(v)) for q, v in zip(queries, values)
                        )
                print(
                    json.dumps(dict(model=model, horizon=h, seed=seed, queries=len(queries))),
                    flush=True,
                )
    with (a.output / "metrics_assets.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from evaluation.rebuild_tables import aggregate

    tables = aggregate(rows)
    if controls:
        from evaluation.controls import summarize

        tables.update(summarize(controls))
    if diagnostics is not None:
        from evaluation.controls import check_readout_reductions

        check_readout_reductions(
            diagnostics, tables["table06b_readout_reductions.csv"]
        )
    if a.statistics:
        from evaluation.paper_tables import descriptive

        tables.update(panel.summarize(models, DETERMINISTIC))
        tables["tableS08_daily_log_rv.csv"] = descriptive(plan)
    for name, table in tables.items():
        with (a.output / name).open("x", newline="") as f:
            w = csv.DictWriter(f, list(table[0]))
            w.writeheader()
            w.writerows(table)
    print(
        json.dumps({"status": "COMPLETE_FROZEN_REPLAY", "model_fits": 0, "output": str(a.output)})
    )


if __name__ == "__main__":
    main()

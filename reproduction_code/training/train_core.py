"""Public entry to the original C0/DLE core selector. Default is plan-only.

This is one stage of the documented staged model, not an end-to-end retrain.
No TEST queries or losses are evaluated by this entry.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(key, "2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["c0", "dle"], required=True)
    p.add_argument("--horizon", choices=["H1", "H5_POINT", "H22_POINT"], required=True)
    p.add_argument("--seed", type=int, choices=[2026, 2027, 2028], required=True)
    p.add_argument(
        "--market", choices=["us_equity_volare", "china_index", "binance_spot"], required=True
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--wall-seconds", type=int, default=3600)
    p.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly fit this one core; omission only prints the plan",
    )
    a = p.parse_args()
    from tools.release_runtime import load_support

    plan = load_support()
    hp = plan["horizons"][a.horizon]
    markets = {s["asset"]: s["market"] for s in hp["sources"]}
    cohort = next(
        c for c in hp["cohorts"] if {markets[x] for x in c["evaluation_assets"]} == {a.market}
    )
    from training.eligibility import apply_fit_cutoff

    timing = apply_fit_cutoff(cohort, a.horizon)
    counts = {
        role: sum(len(ix) for ix in cohort[role + "_indices"].values()) for role in ["TRAIN", "VAL"]
    }
    output = (
        a.output
        or ROOT / "reproduction_outputs/training" / a.horizon / f"seed{a.seed}" / a.market / a.model
    )
    specification = dict(
        model=a.model,
        horizon=a.horizon,
        seed=a.seed,
        cohort=cohort["cohort_id"],
        market=a.market,
        fit_role_counts=counts,
        timing=timing,
        max_epochs=30,
        patience=6,
        selection="minimum complete VAL LogMSE",
        output=str(output),
        TEST_scoring=False,
        execute=a.execute,
    )
    print(json.dumps(specification, ensure_ascii=False), flush=True)
    if not a.execute:
        return
    if output.exists():
        raise FileExistsError("preserve existing training output: " + str(output))
    from internal.scripts.fixed65_models import load_bundle
    from internal.scripts.h22_m2_seed_replication import select_core
    from internal.scripts.h22_native_coordinates import Budget

    caps = {
        key: 0
        for key in [
            "max_neural_fits",
            "max_neural_epochs",
            "max_neural_optimizer_steps",
            "max_router_fits",
            "max_router_iterations",
            "max_router_objective_calls",
            "max_SHIFT_fits",
            "max_SHIFT_epochs",
            "max_SHIFT_optimizer_steps",
        ]
    }
    caps.update(
        max_neural_fits=1,
        max_neural_epochs=30,
        max_neural_optimizer_steps=30
        * sum(math.ceil(len(ix) / 64) for ix in cohort["TRAIN_indices"].values()),
    )
    budget = Budget(caps, dict(gpu_count=int(a.device == "cuda"), wall_seconds=a.wall_seconds))
    bundle = load_bundle(plan, a.horizon, cohort["cohort_id"])
    select_core(bundle, a.model, output, budget, a.seed, max_epochs=30, patience=6)


if __name__ == "__main__":
    main()

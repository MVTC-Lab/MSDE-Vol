"""Native complete HC estimation with fixed versus target-local coordinates.

Additive replication/adaptation. Production loaders, core optimization, native
calibration, finance metrics and writers remain the authorities. No fitting on
import. All selected complete states are sealed before candidate TEST scoring.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch
from internal.scripts import h22_local_coordinates as local
from internal.scripts import fixed65_models as native
from internal.scripts.fixed65_fullsplit import HORIZONS, _check_rows, file_sha, macro_metrics
from publication_benchmark.framework import canonical_metrics

ROOT, PLAN, REF = local.ROOT, local.PLAN, local.REF
DESIGN = ROOT / "research_context/h22_after_local_coordinates_next_step_20261016"
DEFAULT_OUT = ROOT / "research_state/paper_c/h22_hc_native_coordinates_20261016"
ID = "H22_HC_NATIVE_COORDINATES_MATCHED_0"
ARMS = ("A", "C")
TOL = 1e-6
METRICS = local.METRICS
read, write, csv_write = local.read, local.write, local.csv_write


class Budget:
    def __init__(self, protocol, approval):
        self.p, self.a = protocol, approval
        self.start = time.monotonic()
        self.device = "cuda" if approval["gpu_count"] else "cpu"
        self.neural_fits = self.neural_epochs = self.neural_steps = 0
        self.router_fits = self.router_iterations = self.router_calls = 0
        self.shift_fits = self.shift_steps = self.shift_epochs = 0

    def check(self):
        if time.monotonic() - self.start > self.a["wall_seconds"]:
            raise TimeoutError("approved wall cap")
        for counter, limit in (("neural_fits", "max_neural_fits"), ("neural_epochs", "max_neural_epochs"),
            ("neural_steps", "max_neural_optimizer_steps"), ("router_fits", "max_router_fits"),
            ("router_iterations", "max_router_iterations"), ("router_calls", "max_router_objective_calls"),
            ("shift_fits", "max_SHIFT_fits"), ("shift_steps", "max_SHIFT_optimizer_steps"),
            ("shift_epochs", "max_SHIFT_epochs")):
            if getattr(self, counter) > self.p[limit]:
                raise RuntimeError("budget exceeded: " + counter)

    def use(self, counter, limit, amount=1):
        self.check()
        if getattr(self, counter) + amount > self.p[limit]:
            raise RuntimeError("budget before action: " + counter)
        setattr(self, counter, getattr(self, counter) + amount)

    def counts(self):
        return {name: getattr(self, name) for name in ("neural_fits", "neural_epochs", "neural_steps",
            "router_fits", "router_iterations", "router_calls", "shift_fits", "shift_steps", "shift_epochs")}


class NativeDeep(local.CoordinateDeep):
    """Only the forward coordinates differ; native core update is inherited."""
    def __init__(self, bundle, kind, arm, budget):
        super().__init__(bundle, kind, 2026, arm, budget.device)
        if arm not in ARMS:
            raise ValueError("registered A/C only")
        self.budget = budget

    def initialize(self, train):
        super().initialize(train)
        original_step = self.optimizer.step
        def counted_step(*args, **kwargs):
            self.budget.use("neural_steps", "max_neural_optimizer_steps")
            return original_step(*args, **kwargs)
        self.optimizer.step = counted_step

    def fit_epoch(self, train):
        self.budget.use("neural_epochs", "max_neural_epochs")
        # Same raw float32 MSE, per-asset weights, shuffle, AdamW and clip as
        # DeepAdapter. No batches multiplier and no old-HC-threshold stopping.
        super().fit_epoch(train)


def select_core(bundle, kind, arm, folder, budget, max_epochs=30, patience=6):
    budget.use("neural_fits", "max_neural_fits")
    train, val = local.validate_roles(bundle)
    folder.mkdir(parents=True, exist_ok=False)
    model = NativeDeep(bundle, kind, arm, budget)
    model.initialize(train)
    history, state, best_value, best_epoch, stale = [], None, float("inf"), 0, 0
    for epoch in range(1, max_epochs + 1):
        model.fit_epoch(train)
        budget.check()
        before = model.export_state()
        metric = macro_metrics(val, model.predict([r.inputs for r in val]), canonical_metrics)
        if model.export_state() != before:
            raise ValueError("VAL mutated core")
        scores = metric["overall"]
        adopted = scores["log_mse"] < best_value
        if adopted:
            state, best_value, best_epoch, stale = before, scores["log_mse"], epoch, 0
        else:
            stale += 1
        history.append(dict(epoch=epoch, **scores))
        write(folder / "progress.json", dict(history=history, selected_epoch=best_epoch,
              stopping_rule="own minimum full VAL LogMSE", total_counts=budget.counts()))
        print(json.dumps(dict(event="CORE_EPOCH", cohort=bundle.cohort["cohort_id"], arm=arm,
            core=kind, epoch=epoch, VAL=scores, selected_epoch=best_epoch, counts=budget.counts())), flush=True)
        if stale >= patience:
            break
    if state is None:
        raise ValueError("no selected native core")
    model.restore_state(state)
    if model.export_state() != state:
        raise ValueError("core restore mismatch")
    (folder / "checkpoint.pth").write_bytes(state)
    records = {role: native.record(bundle, rows, model.predict([r.inputs for r in rows]), model.stats)
               for role, rows in (("TRAIN", train), ("VAL", val))}
    train_metrics = macro_metrics(train, records["TRAIN"]["prediction"], canonical_metrics)["overall"]
    selected_val = next(e for e in history if e["epoch"] == best_epoch)
    complete = dict(arm=arm, core=kind, selected_epoch=best_epoch, trained_epochs=len(history),
        history=history, selected_TRAIN=train_metrics, VAL={m: selected_val[m] for m in METRICS},
        counts={"TRAIN": len(train), "VAL": len(val)}, stopping_reason="own_VAL_patience" if stale >= patience else "max_epochs",
        checkpoint_sha256=file_sha(folder / "checkpoint.pth"), refit_after_selection=False)
    write(folder / "complete.json", complete)
    with (folder / "TRAIN_VAL_records.pkl").open("xb") as f:
        pickle.dump(records, f, protocol=4)
    return state, records, complete


def cache_from_zip(plan, cid, h, z):
    """Qualify cached original H1/H5 TRAIN/VAL; old TEST pickle is discarded.

    The original pickle also contains old TEST arrays and is deserialized. They
    never enter calibration, new candidate selection, or scoring here.
    """
    if h not in ("H1", "H5_POINT"):
        raise ValueError("only unchanged horizon cache may be reused")
    hp = plan["horizons"][h]
    co = next(x for x in hp["cohorts"] if x["cohort_id"] == cid)
    records, states, metas = {}, {}, {}
    for kind in ("c0", "dle"):
        prefix = f"tasks/{cid}/{h}/{kind}/"
        state = z.read(prefix + "checkpoint.pth")
        meta = json.loads(z.read(prefix + "complete.json"))
        if hashlib.sha256(state).hexdigest() != meta["checkpoint_sha256"]:
            raise ValueError("cached checkpoint SHA")
        obj = torch.load(io.BytesIO(state), map_location="cpu", weights_only=False)
        info = json.loads(obj["metadata_json"])
        if info["model"] != kind or info["seed"] != 2026:
            raise ValueError("cached core identity")
        loaded = pickle.loads(z.read(prefix + "records.pkl"))
        parts = {role: loaded[role] for role in ("TRAIN", "VAL")}
        del loaded
        sources = {s["asset"]: s for s in hp["sources"]}
        source_values = {}
        for name, source in sources.items():
            path = Path(source["path"])
            if file_sha(path) != source["sha256"]:
                raise ValueError("reuse source changed: " + str(path))
            wanted = set(co["TRAIN_indices"].get(name, [])) | set(co["VAL_indices"].get(name, []))
            with path.open(encoding="utf-8-sig", newline="") as f:
                source_values[name] = {i: r for i, r in enumerate(csv.DictReader(f)) if i in wanted}
        for role, r in parts.items():
            expected = [(name, int(i)) for name in sorted(co[role + "_indices"])
                        for i in co[role + "_indices"][name]]
            actual = [(str(a), int(i)) for a, i in zip(r["asset"], r["row_index"])]
            if actual != expected or len(actual) != meta["counts"][role] or len(set(actual)) != len(actual):
                raise ValueError("cached original role support changed")
            if not all(np.isfinite(r[name]).all() for name in ("target", "prediction", "target_std")):
                raise ValueError("nonfinite cache")
            for j, (name, ix) in enumerate(actual):
                source = source_values[name][ix]
                if (str(r["origin"][j]) != source["date"][:10] or
                    str(r["target_date"][j]) != source["target_start_date"][:10] or
                    abs(float(r["target"][j]) - float(source["target"])) > 1e-12 or
                    str(r["market"][j]) != source["market"] or
                    float(r["target_std"][j]) != info["statistics"][name]["target_std"]):
                    raise ValueError("cached key/target/statistics mismatch")
            if role == "TRAIN" and max(r["target_date"]) > co["training_available_through"]:
                raise ValueError("cached TRAIN not mature")
            if role == "VAL" and (max(r["target_date"]) > co["first_test_origin"] or min(r["origin"]) < max(parts["TRAIN"]["target_date"])):
                raise ValueError("cached VAL timing")
        records[kind], states[kind], metas[kind] = parts, state, meta
    for role in ("TRAIN", "VAL"):
        from internal.scripts.full65_horizonbridge import align
        align(records["c0"][role], records["dle"][role])
    merged = {role: {**records["c0"][role], "c0": records["c0"][role]["prediction"],
                     "dle": records["dle"][role]["prediction"]} for role in ("TRAIN", "VAL")}
    return merged, states, metas


@contextmanager
def calibration_meter(budget):
    """Observe existing solvers; never replace their objectives or iterations."""
    from internal.scripts import full65_horizonbridge as bridge
    original_shift, original_lbfgs, original_adam = bridge.fit_shift, torch.optim.LBFGS.step, torch.optim.AdamW.step
    active = dict(shift=False, router_calls=0)
    def shift(train, val, gate, seed):
        budget.use("shift_fits", "max_SHIFT_fits")
        active["shift"] = True
        before = budget.shift_steps
        try:
            result = original_shift(train, val, gate, seed)
        finally:
            active["shift"] = False
        expected = 20 * math.ceil(len(train["target"]) / 1024)
        if budget.shift_steps - before != expected:
            raise ValueError("native SHIFT step count differs")
        budget.use("shift_epochs", "max_SHIFT_epochs", 20)
        return result
    def adam(opt, *args, **kwargs):
        if not active["shift"]:
            raise RuntimeError("unexpected AdamW inside calibration")
        if sum(p.numel() for group in opt.param_groups for p in group["params"]) != 1:
            raise ValueError("SHIFT must be original scalar")
        budget.use("shift_steps", "max_SHIFT_optimizer_steps")
        return original_adam(opt, *args, **kwargs)
    def lbfgs(opt, closure=None):
        if closure is None:
            raise ValueError("native router closure required")
        def counted():
            if active["router_calls"] >= 998:
                raise RuntimeError("router per-fit objective cap including initial/final")
            budget.use("router_calls", "max_router_objective_calls")
            active["router_calls"] += 1
            return closure()
        result = original_lbfgs(opt, counted)
        p = opt.param_groups[0]["params"][0]
        iterations = int(opt.state[p].get("n_iter", 0))
        budget.use("router_iterations", "max_router_iterations", iterations)
        return result
    budget.use("router_fits", "max_router_fits")
    # Native fit_router_numeric_safe calls objective once before and after step.
    budget.use("router_calls", "max_router_objective_calls", 2)
    bridge.fit_shift, torch.optim.LBFGS.step, torch.optim.AdamW.step = shift, lbfgs, adam
    try:
        yield
    finally:
        bridge.fit_shift, torch.optim.LBFGS.step, torch.optim.AdamW.step = original_shift, original_lbfgs, original_adam


def calibrate(records, budget):
    before = budget.counts()
    with calibration_meter(budget):
        calibration = native.fit_hc_calibration(records, 2026)
    return calibration, {name: budget.counts()[name] - before[name] for name in before}


def core_parity(state, records, meta, old_state, old_records, old_meta):
    new = torch.load(io.BytesIO(state), map_location="cpu", weights_only=False)
    old = torch.load(io.BytesIO(old_state), map_location="cpu", weights_only=False)
    a, b = dict(new["state"]), dict(old["state"])
    if a.keys() != b.keys() or json.loads(new["metadata_json"])["statistics"] != json.loads(old["metadata_json"])["statistics"]:
        raise ValueError("A checkpoint/statistics identity")
    diff = max(float(np.max(abs(a[k] - b[k]))) for k in a)
    pred_diff = max(float(np.max(abs(records[role]["prediction"] - old_records[role]["prediction"]))) for role in ("TRAIN", "VAL"))
    if meta["selected_epoch"] != old_meta["selected_epoch"] or diff > TOL or pred_diff > TOL:
        raise ValueError(f"A replication failed: param={diff}, prediction={pred_diff}")
    return dict(selected_epoch=meta["selected_epoch"], trained_epochs=meta["trained_epochs"],
                max_parameter_abs=diff, max_TRAIN_VAL_prediction_abs=pred_diff, tolerance=TOL)


def build_whole(bundle, calibration, states, arm, device):
    if arm == "A":
        return native.HCAdapter(bundle, calibration, states["c0"], states["dle"], device)
    return local.CoordinateHC(bundle, calibration, states["c0"], states["dle"], "C", device)


def fit_pipeline(bundle, arm, cached, z, folder, budget, max_epochs=30, patience=6, check_reference=True):
    folder.mkdir(parents=True, exist_ok=False)
    records = {h: v for h, v in cached.items()}
    states, components, parts, parity = {}, {}, {}, {}
    cid = bundle.cohort["cohort_id"]
    for kind in ("c0", "dle"):
        states[kind], parts[kind], components[kind] = select_core(bundle, kind, arm, folder / kind, budget, max_epochs, patience)
        if arm == "A" and check_reference:
            prefix = f"tasks/{cid}/H22_POINT/{kind}/"
            old_loaded = pickle.loads(z.read(prefix + "records.pkl"))
            old_parts = {role: old_loaded[role] for role in ("TRAIN", "VAL")}
            del old_loaded
            parity[kind] = core_parity(states[kind], parts[kind], components[kind], z.read(prefix + "checkpoint.pth"),
                                      old_parts, json.loads(z.read(prefix + "complete.json")))
    from internal.scripts.full65_horizonbridge import align
    for role in ("TRAIN", "VAL"):
        align(parts["c0"][role], parts["dle"][role])
    records["H22_POINT"] = {role: {**parts["c0"][role], "c0": parts["c0"][role]["prediction"],
                                      "dle": parts["dle"][role]["prediction"]} for role in ("TRAIN", "VAL")}
    calibration, cal_counts = calibrate(records, budget)
    write(folder / "HC_calibration.json", calibration)
    model = build_whole(bundle, with_nonowner_zero(calibration, bundle), states, arm, budget.device)
    metrics = {}
    for role in ("TRAIN", "VAL"):
        rows = bundle.samples(role)
        pred = np.asarray(model.predict([r.inputs for r in rows]))
        metrics[role] = macro_metrics(rows, pred, canonical_metrics)["overall"]
        row = records["H22_POINT"][role]
        # SHIFT is defined only for evaluation market, as original source HC.
        # TRAIN report uses zero shifts for other markets without fitting them.
        np.savez_compressed(folder / (role + "_whole_predictions.npz"), prediction=pred,
                            target=row["target"], asset=row["asset"], origin=row["origin"], row_index=row["row_index"])
    if arm == "A" and check_reference:
        old_cal = json.loads(z.read(f"tasks/{cid}/HC_calibration.json"))
        original = native.HCAdapter(bundle, old_cal,
            z.read(f"tasks/{cid}/H22_POINT/c0/checkpoint.pth"), z.read(f"tasks/{cid}/H22_POINT/dle/checkpoint.pth"), budget.device)
        deviations = {}
        for role in ("TRAIN", "VAL"):
            # Compare exact owner-support pipeline; nonowner TRAIN SHIFT is not
            # part of the source inference contract and is handled explicitly.
            rows = [r for r in bundle.samples(role) if r.key.asset in bundle.cohort["evaluation_assets"]]
            new = np.asarray(model.predict([r.inputs for r in rows]))
            old = np.asarray(original.predict([r.inputs for r in rows]))
            deviations[role] = float(np.max(abs(new - old)))
        if max(deviations.values()) > TOL:
            raise ValueError("A complete pipeline parity failed")
        parity["whole_owner_TRAIN_VAL"] = deviations
    state = model.export_state()
    if local.restore_whole(bundle, state, budget.device).export_state() != state:
        raise ValueError("whole pipeline roundtrip")
    (folder / "checkpoint.pth").write_bytes(state)
    selection = dict(arm=arm, cohort_id=cid, components=components, TRAIN=metrics["TRAIN"], VAL=metrics["VAL"],
        calibration_counts=cal_counts, A_replication=parity, fallback_to_old_HC=False,
        refit_after_selection=False, selected_kind="native_estimated_complete_pipeline",
        checkpoint_sha256=file_sha(folder / "checkpoint.pth"))
    write(folder / "selection.json", selection)
    return dict(arm=arm, cohort_id=cid, folder=str(folder), checkpoint_sha256=selection["checkpoint_sha256"])


def with_nonowner_zero(calibration, bundle):
    import copy
    value = copy.deepcopy(calibration)
    for asset in bundle.assets.values():
        key = "H22_POINT/" + asset.market
        if key not in value["shifts"]:
            value["shifts"][key] = {"selected": {"standardized_shift": 0.}, "source": "zero nonowner TRAIN extension"}
    return value


def verify_seal(out, protocol):
    tasks = read(out / "all_candidates_sealed.json")["tasks"]
    expected = {(cid, arm) for cid in protocol["cohort_ids"] for arm in ARMS}
    if len(tasks) != len(expected) or {(t["cohort_id"], t["arm"]) for t in tasks} != expected:
        raise ValueError("six complete pipelines not sealed")
    for task in tasks:
        if file_sha(Path(task["folder"]) / "checkpoint.pth") != task["checkpoint_sha256"]:
            raise ValueError("sealed whole checkpoint changed")
    return tasks


def evaluate(bundle, task, out, protocol, device, run_type="FORMAL"):
    verify_seal(out, protocol)
    folder = Path(task["folder"])
    state = (folder / "checkpoint.pth").read_bytes()
    model = local.restore_whole(bundle, state, device)
    rows = bundle.samples("TEST")
    _check_rows(rows, "TEST")
    if len(rows) != bundle.cohort["counts"]["TEST"] or min(r.key.origin for r in rows) != bundle.cohort["first_test_origin"]:
        raise ValueError("complete TEST support")
    pred = np.asarray(model.predict([r.inputs for r in rows]), np.float64)
    if model.export_state() != state:
        raise ValueError("TEST mutated state")
    metric = macro_metrics(rows, pred, canonical_metrics)
    assets = [dict(model=task["arm"], asset=a, market=bundle.assets[a].market, **m) for a, m in metric["assets"].items()]
    predictions = [dict(model=task["arm"], asset=r.key.asset, market=bundle.assets[r.key.asset].market,
                        origin=r.key.origin, target_date=r.key.target_date, row_index=r.key.row_index,
                        target=r.target, prediction=float(v)) for r, v in zip(rows, pred)]
    selection = read(folder / "selection.json")
    registered = native.write_asset_results(folder / "native_results", bundle, rows, pred,
        model="HC_NATIVE_COORD_" + task["arm"], seed=2026, run_type=run_type, state=state,
        history=[dict(epoch=0, **selection["VAL"])], protocol_sha=file_sha(out / "protocol.json"),
        source_checkpoints={"whole": str(folder / "checkpoint.pth"), "selection": str(folder / "selection.json")})
    from internal.utils.finance_result_registry import register_finance_result, build_summary_row, upsert_summary_row
    for item in registered:
        p = Path(item["directory"])
        config = read(p / "config.json")
        config.update(horizon=22, pred_len=1, forecast_horizon=22, coordinate_arm=task["arm"],
            core_selected_epochs={k: s["selected_epoch"] for k, s in selection["components"].items()},
            train_epochs=sum(s["trained_epochs"] for s in selection["components"].values()),
            trainable_parameters=5811, training_history_scope="core own-VAL histories; full native calibration in selection.json",
            run_command="python -m internal.scripts.h22_native_coordinates run --out " + str(out))
        write(p / "config.json", config)
        (p / "run_command.txt").write_text(config["run_command"] + "\n", encoding="utf-8")
        history = []
        for kind, s in selection["components"].items():
            for e in s["history"]:
                history.append(dict(stage=kind, epoch=e["epoch"], val_loss=e["log_mse"],
                                    is_best_epoch=e["epoch"] == s["selected_epoch"]))
        csv_write(p / "training_history.csv", history)
        summary, _ = register_finance_result(str(p))
        row = build_summary_row(str(p))
        row["horizon"] = 22
        row["best_epoch"], row["best_val_loss"] = "", selection["VAL"]["log_mse"]
        upsert_summary_row(summary, row)
    return assets, predictions


def counts_for_plan(plan):
    cohorts = plan["horizons"]["H22_POINT"]["cohorts"]
    batches = sum(sum(math.ceil(len(ix) / 64) for ix in co["TRAIN_indices"].values()) for co in cohorts)
    shift = sum(20 * math.ceil(sum(len(co["TRAIN_indices"][a]) for a in co["evaluation_assets"]) / 1024)
                for hp in plan["horizons"].values() for co in hp["cohorts"])
    return dict(max_neural_fits=12, max_neural_epochs=360, max_neural_optimizer_steps=4 * 30 * batches,
        max_router_fits=6, max_router_iterations=3000, max_router_objective_calls=6000,
        max_SHIFT_fits=18, max_SHIFT_epochs=360, max_SHIFT_optimizer_steps=2 * shift)


def qualify_reuse(plan):
    report = []
    with zipfile.ZipFile(REF / "model_and_native_results.zip") as z:
        for co in plan["horizons"]["H22_POINT"]["cohorts"]:
            for h in ("H1", "H5_POINT"):
                merged, _, _ = cache_from_zip(plan, co["cohort_id"], h, z)
                report.append(dict(cohort=co["cohort_id"], horizon=h,
                    TRAIN=len(merged["TRAIN"]["target"]), VAL=len(merged["VAL"]["target"]), passed=True))
    return report


def prepare(out, smoke_path):
    if out.exists():
        raise FileExistsError("new output directory required")
    ref = read(REF / "protocol.json")
    if file_sha(PLAN) != ref["support_plan_sha256"]:
        raise ValueError("support changed")
    for p, h in ref["source_sha256"].items():
        if file_sha(ROOT / p) != h:
            raise ValueError("original reference implementation changed")
    smoke = read(smoke_path)
    if smoke["status"] != "PASS_NATIVE_SYNTHETIC_AND_REAL_TRAIN_FORWARD_NO_FINANCIAL_FIT":
        raise ValueError("smoke incomplete")
    for p, h in smoke["source_sha256"].items():
        if file_sha(ROOT / p) != h:
            raise ValueError("source changed since smoke")
    review = read(DESIGN / "INDEPENDENT_DESIGN_REVIEW.json")
    if review["decision"] != "PROTOTYPE":
        raise ValueError("design gate")
    plan = read(PLAN)
    reuse = qualify_reuse(plan)
    protected = read(ROOT / "final_index/final_main_65asset_test/analysis/fixed65_fullsplit_integration_20261016/protected_before.json")
    for p, h in protected.items():
        if file_sha(ROOT / p) != h:
            raise ValueError("protected original changed")
    names = sorted(set(ref["source_sha256"]) | {"internal/scripts/h22_local_coordinates.py", "internal/scripts/h22_hc_environment.py",
        "research_context/h22_har_conditional_evidence_20261016/environment_objective.py",
        "internal/scripts/h22_native_coordinates.py", "tests/test_fixed65_models.py",
        "research_context/h22_after_local_coordinates_next_step_20261016/smoke.py",
        "research_context/h22_after_local_coordinates_next_step_20261016/supervisor.py"})
    p = dict(experiment_id=ID, status="PREPARED_NOT_EXECUTED", seed=2026, horizon="H22_POINT", input_length=96,
        primary_arm="C", arms=list(ARMS), cohort_ids=[co["cohort_id"] for co in plan["horizons"]["H22_POINT"]["cohorts"]],
        support_plan_sha256=file_sha(PLAN), source_sha256={n: file_sha(ROOT / n) for n in names},
        design_sha256={str(f.relative_to(ROOT)).replace("\\", "/"): file_sha(f) for f in
            [DESIGN / "PLAN_ZH.md", DESIGN / "IMPLEMENTATION_PLAN_ZH.md", DESIGN / "idea-card.json",
             DESIGN / "INDEPENDENT_DESIGN_REVIEW.json", ROOT / "experiments/manifests/h22_hc_native_coordinates_matched_0-design.json",
             ROOT / "research_state/decisions/H22_HC_NATIVE_COORDINATES_MATCHED_0-gate.yaml"]},
        reference_files={n: file_sha(REF / n) for n in ("protocol.json", "model_and_native_results.zip", "predictions.csv.gz", "metrics_model_summary.csv")},
        protected_files=protected, reuse_qualification=reuse, **counts_for_plan(plan),
        neural_parameter_scope="per-fit C0 5617 or DLE194; whole5811, single-core steps distinct from last joint run",
        HAR_fits=0, H1_H5_neural_fits=0, active_TRAIN_preprocessing_sets=12 * 65,
        core_method=dict(loss="native raw float32 logMSE", optimizer="native AdamW", lr=.001, weight_decay=.0001,
                         batch_size=64, clip=1., max_epochs=30, patience=6, early_stop="own full VAL min LogMSE; no HC threshold"),
        calibration="native fit_hc_calibration: TRAIN monotone3H router; original TRAIN QLIKE SHIFT, fullVAL native point guards",
        selected_model="complete native pipeline without original-HC fallback", full_test_after_all_six_sealed=True,
        A_replication=dict(selected_epoch="exact", parameter_max_abs=TOL, TRAIN_VAL_forecast_max_abs=TOL),
        smoke_path=str(smoke_path), smoke_sha256=file_sha(smoke_path),
        budget_proposal=dict(cpu_threads=2, gpu_count=1, wall_seconds=7200),
        environment=dict(git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            tracked_changes=subprocess.check_output(["git", "status", "--short", "--untracked-files=no"], cwd=ROOT, text=True),
            python=sys.version, numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda, GPU=torch.cuda.get_device_name(0)),
        full_run_ready=True, financial_fits=0)
    out.mkdir(parents=True)
    write(out / "protocol.json", p)
    write(out / "compute_approval.json", dict(approved=False, protocol_sha256=file_sha(out / "protocol.json"),
        **p["budget_proposal"], reason="explicit numerical compute approval required"))
    return p


def run(out):
    protocol, approval = read(out / "protocol.json"), read(out / "compute_approval.json")
    if not approval.get("approved") or not approval.get("user_authorization") or approval.get("protocol_sha256") != file_sha(out / "protocol.json"):
        raise PermissionError("explicit approved numerical budget required")
    if approval["cpu_threads"] != 2 or approval["gpu_count"] != 1 or not 0 < approval["wall_seconds"] <= 7200:
        raise PermissionError("budget contract")
    if (out / "execution_started.json").exists():
        raise RuntimeError("no automatic second run")
    for field in ("source_sha256", "design_sha256", "protected_files"):
        for p, h in protocol[field].items():
            if file_sha(ROOT / p) != h:
                raise ValueError("sealed source/design/artifact changed: " + p)
    for p, h in protocol["reference_files"].items():
        if file_sha(REF / p) != h:
            raise ValueError("reference changed")
    if file_sha(PLAN) != protocol["support_plan_sha256"] or file_sha(Path(protocol["smoke_path"])) != protocol["smoke_sha256"]:
        raise ValueError("support/smoke changed")
    if not torch.cuda.is_available():
        raise RuntimeError("approved GPU unavailable")
    torch.set_num_threads(2)
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    budget = Budget(protocol, approval)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("approved wall cap")))
    signal.setitimer(signal.ITIMER_REAL, approval["wall_seconds"])
    write(out / "execution_started.json", dict(protocol_sha256=file_sha(out / "protocol.json"), approval=approval,
        start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    try:
        plan = read(PLAN)
        tasks = []
        with zipfile.ZipFile(REF / "model_and_native_results.zip") as z:
            for cid in protocol["cohort_ids"]:
                bundle = native.load_bundle(plan, "H22_POINT", cid)
                cached = {h: cache_from_zip(plan, cid, h, z)[0] for h in ("H1", "H5_POINT")}
                for arm in ARMS:
                    budget.check()
                    tasks.append(fit_pipeline(bundle, arm, cached, z, out / "tasks" / cid / arm, budget))
        write(out / "all_candidates_sealed.json", dict(tasks=tasks, TEST_not_scored_before_this_file=True))
        verify_seal(out, protocol)
        assets, predictions = [], []
        for cid in protocol["cohort_ids"]:
            bundle = native.load_bundle(plan, "H22_POINT", cid)
            for task in [t for t in tasks if t["cohort_id"] == cid]:
                budget.check()
                a, p = evaluate(bundle, task, out, protocol, budget.device)
                assets.extend(a)
                predictions.extend(p)
        import gzip
        original, first = {}, None
        with gzip.open(REF / "predictions.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                first = first or r["model"]
                if r["model"] == first:
                    key = (r["asset"], r["origin"], r["target_date"], int(r["row_index"]))
                    if key in original:
                        raise ValueError("duplicate reference key")
                    original[key] = float(r["true_log_rv"])
        summary, markets = [], []
        for arm in ARMS:
            part = [r for r in predictions if r["model"] == arm]
            keyed = {(r["asset"], r["origin"], r["target_date"], r["row_index"]): r["target"] for r in part}
            if len(part) != 31240 or len(original) != 31240 or keyed.keys() != original.keys() or any(abs(y - original[k]) > 1e-12 for k, y in keyed.items()):
                raise ValueError("complete same-key TEST failed")
            aa = [r for r in assets if r["model"] == arm]
            if len(aa) != 65:
                raise ValueError("asset support")
            summary.append(dict(model=arm, **{m: float(np.mean([r[m] for r in aa])) for m in METRICS}))
            for market in sorted({r["market"] for r in aa}):
                mm = [r for r in aa if r["market"] == market]
                markets.append(dict(model=arm, market=market, assets=len(mm), **{m: float(np.mean([r[m] for r in mm])) for m in METRICS}))
        for name, data in (("metrics_summary.csv", summary), ("metrics_asset.csv", assets), ("metrics_market.csv", markets), ("predictions.csv.gz", predictions)):
            csv_write(out / name, data)
        for p, h in protocol["protected_files"].items():
            if file_sha(ROOT / p) != h:
                raise ValueError("protected artifact changed during run")
        write(out / "complete.json", dict(status="COMPLETE_PENDING_INDEPENDENT_REVIEW", **budget.counts(),
            seconds=time.monotonic() - budget.start, TEST_rows_per_model=31240, summaries=summary))
    except BaseException as exc:
        write(out / "execution_stopped.json", dict(status="STOPPED_NO_AUTOMATIC_RETRY", error=repr(exc),
            **budget.counts(), seconds=time.monotonic() - budget.start))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "run", "qualify-reuse"))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--smoke", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        if args.smoke is None:
            raise ValueError("--smoke required")
        print(json.dumps(prepare(args.out, args.smoke), ensure_ascii=False))
    elif args.action == "qualify-reuse":
        print(json.dumps(qualify_reuse(read(PLAN)), ensure_ascii=False))
    else:
        run(args.out)

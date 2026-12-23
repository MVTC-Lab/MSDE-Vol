"""Isolated target-history coordinate experiment; no import-time fitting.

Reuse the original CSV roles, production finance Dataset, canonical metrics,
standard result writer and registry. TEST is delayed until every state is sealed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from internal.scripts import h22_hc_environment as reference
from internal.scripts.fixed65_fullsplit import _check_rows, file_sha, macro_metrics
from internal.scripts.fixed65_models import DeepAdapter, HCAdapter, load_bundle, write_asset_results
from publication_benchmark.framework import canonical_metrics

ROOT = Path(__file__).resolve().parents[2]
PLAN, REF = reference.PLAN, reference.REF
DESIGN_ROOT = ROOT / "research_context/h22_after_alignment_next_step_20261016"
DEFAULT_OUT = ROOT / "research_state/paper_c/h22_hc_local_coordinates_20261016/attempts/scalar_output_metadata_v2"
ID = "H22_HC_LOCAL_COORDINATES_0"
ARMS = ("A", "B", "C")
EPSILON = 1e-5
SCHEMA = "fixed65_target_local_coordinates_HC_1"
METRICS = ("log_mse", "qlike", "log_mae", "log_rmse")


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def coordinates(raw, st, arm, device, epsilon=EPSILON, current=None):
    """Only column14 changes. q0 always uses raw RQ and logRV at the origin."""
    if arm not in ARMS or epsilon != EPSILON:
        raise ValueError("unregistered coordinate contract")
    if raw.ndim != 3 or raw.shape[1:] != (96, 15):
        raise ValueError("expected past96 Base15")
    fm = np.asarray(st["feature_mean"], np.float32)
    fs = np.asarray(st["feature_std"], np.float32)
    # Same float32 operations as DeepAdapter, including q0's original units.
    x = torch.from_numpy((raw - fm) / fs).to(device)
    current = raw[:, -1, :] if current is None else current
    q = ((.5 * np.log(current[:, 13]) - current[:, 14] - st["q0_mean"]) / st["q0_std"]).astype(np.float32)
    q = torch.from_numpy(q[:, None]).to(device)
    if arm == "A":
        mean = torch.full((len(raw), 1), np.float32(st["target_mean"]), device=device)
        scale = torch.full((len(raw), 1), np.float32(st["target_std"]), device=device)
    else:
        target_history = torch.from_numpy(raw[:, :, 14].copy()).to(device)
        mean = target_history.mean(dim=1, keepdim=True)
        if arm == "B":
            divisor = np.float32(st["feature_std"][14])
            scale = torch.full_like(mean, np.float32(st["target_std"]))
        else:
            scale = torch.sqrt((target_history - mean).square().mean(dim=1, keepdim=True) + epsilon)
            divisor = scale
        x[:, :, 14] = (target_history - mean) / divisor
    return x, q, mean, scale


class CoordinateDeep(DeepAdapter):
    def __init__(self, bundle, model, seed, arm, device="cpu"):
        super().__init__(bundle, model, seed, device)
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm

    def _forward(self, name, indices):
        raw = self.bundle.batch(name, indices)
        current = self.bundle.assets[name].dataset.data_x[np.asarray(indices)]
        x, q, mean, scale = coordinates(raw, self.stats[name], self.arm, self.device, current=current)
        z = self.net(x, q) if self.model == "c0" else self.net(x)
        return mean + scale * z


class CoordinateHC:
    def __init__(self, bundle, calibration, c0_state, dle_state, arm, device="cpu"):
        self.bundle, self.calibration, self.arm = bundle, copy.deepcopy(calibration), arm
        seed = calibration["seed"]
        self.c0 = CoordinateDeep(bundle, "c0", seed, arm, device)
        self.dle = CoordinateDeep(bundle, "dle", seed, arm, device)
        self.c0.restore_state(c0_state)
        self.dle.restore_state(dle_state)
        if self.c0.stats != self.dle.stats:
            raise ValueError("inconsistent original TRAIN statistics")

    @classmethod
    def fresh(cls, original, arm, device="cpu"):
        from internal.scripts.formal65_train import make_net
        states = []
        for kind, old in (("c0", original.c0), ("dle", original.dle)):
            adapter = DeepAdapter(original.bundle, kind, old.seed, device)
            adapter.net, adapter.config = make_net(kind, old.seed)
            adapter.net.to(device)
            adapter.stats, adapter.epoch = copy.deepcopy(old.stats), 0
            states.append(adapter.export_state())
        return cls(original.bundle, original.calibration, *states, arm, device)

    def raw(self, name, indices):
        raw = self.bundle.batch(name, indices)
        st = self.c0.stats[name]
        current = self.bundle.assets[name].dataset.data_x[np.asarray(indices)]
        x, q, mean, scale = coordinates(raw, st, self.arm, self.c0.device, current=current)
        c0 = (mean + scale * self.c0.net(x, q)).reshape(-1).double()
        dle = (mean + scale * self.dle.net(x)).reshape(-1).double()
        gate = self.calibration["gates"]["H22_POINT"]
        market = self.bundle.assets[name].market
        shift = self.calibration["shifts"]["H22_POINT/" + market]["selected"]["standardized_shift"]
        return (1 - gate) * c0 + gate * dle + st["target_std"] * shift

    def predict(self, inputs, check=lambda: None):
        self.c0.net.eval()
        self.dle.net.eval()
        result = np.empty(len(inputs), np.float64)
        locations = {}
        for i, row in enumerate(inputs):
            locations.setdefault(row["asset"], []).append(i)
        with torch.no_grad():
            for name, positions in sorted(locations.items()):
                for start in range(0, len(positions), 128):
                    check()
                    loc = positions[start:start + 128]
                    result[loc] = self.raw(name, [inputs[i]["row_index"] for i in loc]).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite local-coordinate predictions")
        return result

    def export_state(self):
        stream = io.BytesIO()
        torch.save({"schema": SCHEMA, "arm": self.arm, "epsilon": EPSILON,
                    "calibration_json": json.dumps(self.calibration, sort_keys=True),
                    "c0_checkpoint": self.c0.export_state(), "dle_checkpoint": self.dle.export_state()}, stream)
        return stream.getvalue()

    @classmethod
    def from_state(cls, bundle, state, device="cpu"):
        obj = torch.load(io.BytesIO(state), map_location="cpu", weights_only=False)
        if obj["schema"] != SCHEMA or obj["epsilon"] != EPSILON:
            raise ValueError("coordinate checkpoint identity")
        return cls(bundle, json.loads(obj["calibration_json"]), obj["c0_checkpoint"], obj["dle_checkpoint"], obj["arm"], device)


def restore_whole(bundle, state, device):
    obj = torch.load(io.BytesIO(state), map_location="cpu", weights_only=False)
    if obj["schema"] == SCHEMA:
        return CoordinateHC.from_state(bundle, state, device)
    return HCAdapter.from_state(bundle, state, device)


def eligible(metric, reference_val, best_value):
    return metric["qlike"] <= 1.02 * reference_val["qlike"] and metric["log_mse"] < best_value


class Trainer:
    def __init__(self, model, train, scale, budget):
        self.model, self.train, self.budget = model, train, budget
        self.scale = np.maximum(np.asarray(scale, np.float64), 1e-8)
        if self.scale.shape != (2,) or not np.isfinite(self.scale).all():
            raise ValueError("invalid common original-HC TRAIN scales")
        self.names = sorted({r.key.asset for r in train})
        self.locations = {a: np.array([i for i, r in enumerate(train) if r.key.asset == a]) for a in self.names}
        self.batches = sum(math.ceil(len(ix) / 64) for ix in self.locations.values())
        self.params = list(model.c0.net.parameters()) + list(model.dle.net.parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=.001, weight_decay=.0001)
        self.steps, self.epoch = 0, 0

    def fit_epoch(self):
        self.model.c0.net.train()
        self.model.dle.net.train()
        loss_sum = 0.
        for ordinal, name in enumerate(self.names):
            loc = self.locations[name]
            order = np.random.default_rng(2026 + 1009 * self.epoch + ordinal).permutation(loc)
            weight = 1 / (len(self.names) * len(loc))
            for start in range(0, len(order), 64):
                self.budget.check()
                part = [self.train[int(i)] for i in order[start:start + 64]]
                pred = self.model.raw(name, [r.key.row_index for r in part])
                y = torch.tensor([r.target for r in part], dtype=torch.float64, device=self.model.c0.device)
                err = pred - y
                loss = self.batches * weight * (err.square() / self.scale[0] + .1 * (torch.expm1(-err) + err) / self.scale[1]).sum()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite raw joint loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
                self.budget.before_step()
                self.optimizer.step()
                self.budget.after_step()
                self.steps += 1
                loss_sum += float(loss.detach()) / self.batches
        self.epoch += 1
        self.model.c0.epoch = self.model.dle.epoch = self.epoch
        return loss_sum


class Budget:
    def __init__(self, protocol, approval):
        self.p, self.a = protocol, approval
        self.start, self.fits, self.epochs, self.steps = time.monotonic(), 0, 0, 0
        self.device = "cuda" if approval["gpu_count"] else "cpu"

    def check(self):
        if time.monotonic() - self.start > self.a["wall_seconds"]:
            raise TimeoutError("approved wall cap")
        if self.fits > self.p["max_neural_fits"] or self.epochs > self.p["max_neural_epochs"] or self.steps > self.p["max_neural_optimizer_steps"]:
            raise RuntimeError("fit, epoch or optimizer cap")

    def before_step(self):
        self.check()
        if self.steps >= self.p["max_neural_optimizer_steps"]:
            raise RuntimeError("optimizer cap")

    def after_step(self):
        self.steps += 1


def validate_roles(bundle):
    train, val = bundle.samples("TRAIN"), bundle.samples("VAL")
    _check_rows(train, "TRAIN")
    _check_rows(val, "VAL")
    if {r.key for r in train}.intersection(r.key for r in val):
        raise ValueError("TRAIN/VAL overlap")
    if max(r.key.target_date for r in train) > min(r.key.origin for r in val):
        raise ValueError("TRAIN target not mature at VAL start")
    if max(r.key.target_date for r in val) > bundle.cohort["first_test_origin"]:
        raise ValueError("VAL target not mature at TEST start")
    if any(r.key.target_date > bundle.cohort["training_available_through"] for r in train):
        raise ValueError("TRAIN target later than model issue date")
    return train, val


def fit_task(bundle, original, reference_train, reference_val, arm, folder, budget, max_epochs=30, patience=6):
    budget.check()
    if budget.fits >= budget.p["max_neural_fits"]:
        raise RuntimeError("fit cap")
    budget.fits += 1
    folder.mkdir(parents=True, exist_ok=False)
    train, val = validate_roles(bundle)
    model = CoordinateHC.fresh(original, arm, budget.device)
    trainer = Trainer(model, train, [reference_train["log_mse"], reference_train["qlike"]], budget)
    if sum(p.numel() for p in trainer.params) != 5811:
        raise ValueError("core parameter contract")
    initial_hashes = {kind: {k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                             for k, v in adapter.net.state_dict().items()}
                      for kind, adapter in (("c0", model.c0), ("dle", model.dle))}
    # Fallback is the existing whole HC; fresh untrained cores are never adopted.
    best_state, best_epoch, best_value = original.export_state(), 0, reference_val["log_mse"]
    history, stale, trained_best = [], 0, None
    for epoch in range(1, max_epochs + 1):
        trajectory_loss = trainer.fit_epoch()
        budget.epochs += 1
        before = model.export_state()
        train_metric = reference.scores(train, model.predict([r.inputs for r in train], budget.check))
        val_metric = reference.scores(val, model.predict([r.inputs for r in val], budget.check))
        if model.export_state() != before:
            raise ValueError("evaluation mutated core state")
        adopted = eligible(val_metric, reference_val, best_value)
        if adopted:
            best_state, best_epoch, best_value, stale = before, epoch, val_metric["log_mse"], 0
        else:
            stale += 1
        if trained_best is None or val_metric["log_mse"] < trained_best["VAL"]["log_mse"]:
            trained_best = dict(epoch=epoch, TRAIN=train_metric, VAL=val_metric)
        history.append(dict(epoch=epoch, TRAIN=train_metric, VAL=val_metric, adopted=bool(adopted),
                            qlike_eligible=bool(val_metric["qlike"] <= 1.02 * reference_val["qlike"]),
                            trajectory_objective=trajectory_loss))
        write(folder / "progress.json", dict(history=history, optimizer_steps=trainer.steps))
        print(json.dumps(dict(event="EPOCH", cohort=bundle.cohort["cohort_id"], arm=arm,
                              epoch=epoch, TRAIN=train_metric, VAL=val_metric, adopted=bool(adopted),
                              total_steps=budget.steps)), flush=True)
        if stale >= patience:
            break
    with (folder / "checkpoint.pth").open("xb") as f:
        f.write(best_state)
    restored = restore_whole(bundle, best_state, budget.device)
    if restored.export_state() != best_state:
        raise ValueError("selected checkpoint immutable roundtrip")
    write(folder / "selection.json", dict(arm=arm, selected_epoch=best_epoch,
          selected_kind="original_HC_fallback" if best_epoch == 0 else "trained_coordinate_HC",
          original_TRAIN=reference_train, original_VAL=reference_val,
          best_trained_by_VAL_LogMSE=trained_best, history=history,
          common_TRAIN_scales=trainer.scale.tolist(), initial_neural_hashes=initial_hashes,
          optimizer_steps=trainer.steps, parameters=5811, raw_initial_forecasts_identical_across_arms=False,
          trained_epochs=len(history), stopping_reason="patience6_without_adoption" if stale >= patience else "max_epochs",
          checkpoint_sha256=file_sha(folder / "checkpoint.pth"), refit_after_selection=False))
    return dict(folder=str(folder), arm=arm, cohort_id=bundle.cohort["cohort_id"], selected_epoch=best_epoch,
                checkpoint_sha256=file_sha(folder / "checkpoint.pth"))


def verify_seal(out, protocol):
    seal = read(out / "all_candidates_sealed.json")
    tasks = seal["tasks"]
    expected = {(c, a) for c in protocol["cohort_ids"] for a in ARMS}
    if len(tasks) != len(expected) or {(t["cohort_id"], t["arm"]) for t in tasks} != expected:
        raise RuntimeError("incomplete candidate sealing")
    for task in tasks:
        if file_sha(Path(task["folder"]) / "checkpoint.pth") != task["checkpoint_sha256"]:
            raise ValueError("sealed checkpoint changed")
    return tasks


def evaluate_task(bundle, task, out, protocol, device, run_type="FORMAL"):
    verify_seal(out, protocol)
    folder = Path(task["folder"])
    selection = read(folder / "selection.json")
    state = (folder / "checkpoint.pth").read_bytes()
    if hashlib.sha256(state).hexdigest() != selection["checkpoint_sha256"]:
        raise ValueError("selected checkpoint SHA")
    model = restore_whole(bundle, state, device)
    rows = bundle.samples("TEST")
    _check_rows(rows, "TEST")
    if len(rows) != bundle.cohort["counts"]["TEST"]:
        raise ValueError("TEST count differs")
    if min(r.key.origin for r in rows) != bundle.cohort["first_test_origin"]:
        raise ValueError("TEST start differs")
    if {r.key for r in rows}.intersection(r.key for r in bundle.samples("TRAIN") + bundle.samples("VAL")):
        raise ValueError("TEST overlap")
    pred = np.asarray(model.predict([r.inputs for r in rows]), np.float64)
    if model.export_state() != state:
        raise ValueError("TEST mutated selected state")
    metric = macro_metrics(rows, pred, canonical_metrics)
    assets = [dict(model=task["arm"], asset=a, market=bundle.assets[a].market, **v)
              for a, v in metric["assets"].items()]
    predictions = [dict(model=task["arm"], asset=r.key.asset, market=bundle.assets[r.key.asset].market,
                        origin=r.key.origin, target_date=r.key.target_date, row_index=r.key.row_index,
                        target=r.target, prediction=float(p)) for r, p in zip(rows, pred)]
    # Writer derives BEST flags from its flattened input: retain actual selection
    # history separately and supply only the adopted whole state to that writer.
    chosen = selection["original_VAL"] if task["selected_epoch"] == 0 else next(
        e["VAL"] for e in selection["history"] if e["epoch"] == task["selected_epoch"])
    writer_history = [dict(epoch=task["selected_epoch"], **chosen)]
    registered = write_asset_results(folder / "native_results", bundle, rows, pred,
        model="HC_LOCAL_" + task["arm"], seed=2026, run_type=run_type, state=state,
        history=writer_history, protocol_sha=file_sha(out / "protocol.json"),
        source_checkpoints={"whole_checkpoint": str(folder / "checkpoint.pth"),
                            "selected_epoch": task["selected_epoch"], "selection_history": str(folder / "selection.json")})
    # Correct inherited generic writer provenance in this isolated new artifact.
    for item in registered:
        p = Path(item["directory"])
        config = read(p / "config.json")
        config.update(run_command="python -m internal.scripts.h22_local_coordinates run --out " + str(out),
                      train_epochs=len(selection["history"]), selected_epoch=task["selected_epoch"],
                      pred_len=1, horizon=22, forecast_horizon=22, trainable_parameters=5811,
                      coordinate_arm=task["arm"], epsilon=EPSILON, frozen_router=True, frozen_SHIFT=True,
                      training_history_scope="adopted state marker; full TRAIN/VAL trajectory in selection.json")
        write(p / "config.json", config)
        (p / "run_command.txt").write_text(config["run_command"] + "\n", encoding="utf-8")
        with (p / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "val_loss", "is_best_epoch", "qlike_eligible"])
            w.writeheader()
            w.writerow(dict(epoch=0, val_loss=selection["original_VAL"]["log_mse"],
                            is_best_epoch=task["selected_epoch"] == 0, qlike_eligible=True))
            for e in selection["history"]:
                w.writerow(dict(epoch=e["epoch"], val_loss=e["VAL"]["log_mse"],
                                is_best_epoch=e["epoch"] == task["selected_epoch"], qlike_eligible=e["qlike_eligible"]))
        from internal.utils.finance_result_registry import register_finance_result, build_summary_row, upsert_summary_row
        summary_path, _ = register_finance_result(str(p))
        # The legacy registry copies pred_len into horizon. Correct only this
        # new isolated row so horizon22 and one scalar output remain explicit.
        summary_row = build_summary_row(str(p))
        summary_row["horizon"] = 22
        upsert_summary_row(summary_path, summary_row)
    return assets, predictions


def csv_write(path, rows):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(out, smoke_path):
    if out.exists():
        raise FileExistsError("new experiment directory required")
    ref = read(REF / "protocol.json")
    if file_sha(PLAN) != ref["support_plan_sha256"]:
        raise ValueError("support plan changed")
    smoke = read(smoke_path)
    if smoke["status"] != "PASS_ARTIFICIAL_AND_REAL_TRAIN_FORWARD_NO_FINANCIAL_FIT":
        raise RuntimeError("smoke not complete")
    sources = sorted(set(ref["source_sha256"]) | {"internal/scripts/h22_hc_environment.py", "internal/scripts/h22_local_coordinates.py",
        "tests/test_fixed65_models.py",
        "research_context/h22_har_conditional_evidence_20261016/environment_objective.py",
        "research_context/h22_after_alignment_next_step_20261016/smoke.py",
        "research_context/h22_after_alignment_next_step_20261016/supervisor.py"})
    for p, sha in ref["source_sha256"].items():
        if file_sha(ROOT / p) != sha:
            raise ValueError("reference source changed: " + p)
    if smoke["source_sha256"] != {p: file_sha(ROOT / p) for p in sources if p in smoke["source_sha256"]}:
        raise ValueError("smoke source mismatch")
    if smoke["source_sha256"].get("internal/scripts/h22_local_coordinates.py") != file_sha(Path(__file__)):
        raise ValueError("candidate changed since smoke")
    plan = read(PLAN)
    hp = plan["horizons"]["H22_POINT"]
    for s in hp["sources"]:
        if file_sha(Path(s["path"])) != s["sha256"]:
            raise ValueError("original CSV changed")
    protected_path = ROOT / "final_index/final_main_65asset_test/analysis/fixed65_fullsplit_integration_20261016/protected_before.json"
    protected = read(protected_path)
    for p, h in protected.items():
        if file_sha(ROOT / p) != h:
            raise ValueError("protected original artifact changed: " + p)
    review = read(DESIGN_ROOT / "INDEPENDENT_DESIGN_REVIEW.json")
    if review["idea_id"] != ID or review["decision"] != "PROTOTYPE" or review["design_blockers"]:
        raise ValueError("independent design gate incomplete")
    counts = sum(sum(math.ceil(len(ix) / 64) for ix in c["TRAIN_indices"].values()) for c in hp["cohorts"])
    if counts != 4960:
        raise ValueError("planned update support differs")
    protocol = dict(experiment_id=ID, status="PREPARED_NOT_EXECUTED", seed=2026,
        horizon="H22_POINT", input_length=96, primary_arm="C", arms=list(ARMS),
        cohort_ids=[c["cohort_id"] for c in hp["cohorts"]], unique_full_counts=hp["unique_full_counts"],
        support_plan_sha256=file_sha(PLAN), source_sha256={p: file_sha(ROOT / p) for p in sources},
        design_sha256={str(p.relative_to(ROOT)).replace("\\", "/"): file_sha(p) for p in
            [DESIGN_ROOT / "IMPLEMENTATION_PLAN_ZH.md", DESIGN_ROOT / "idea-card.json",
             ROOT / "experiments/manifests/h22_hc_local_coordinates_0-design.json",
             DESIGN_ROOT / "INDEPENDENT_DESIGN_REVIEW.json",
             ROOT / "research_state/decisions/H22_HC_LOCAL_COORDINATES_0-gate.yaml"]},
        protected_files=protected,
        reference_files={p: file_sha(REF / p) for p in ("protocol.json", "model_and_native_results.zip", "predictions.csv.gz", "metrics_model_summary.csv")},
        max_neural_fits=9, max_neural_epochs=270, max_neural_optimizer_steps=counts * 3 * 30,
        max_epochs_per_fit=30, patience=6, trainable_parameters=5811,
        HAR_fits=0, router_fits=0, SHIFT_fits=0, epsilon=EPSILON,
        method=dict(optimizer="AdamW", lr=.001, weight_decay=.0001, clip=1., batch_size=64,
                    qlike_weight=.1, raw_loss=True, scale="common original HC full TRAIN equal-asset losses; floor1e-8",
                    row_weight="1/(number_of_TRAIN_assets * number_of_asset_TRAIN_rows)",
                    initialization="same fresh seed2026 neural arrays, different raw-coordinate forecasts",
                    only_changed_input_channel="current_log_rv index14; other14 and q0 original TRAIN processing",
                    frozen_statistics=True, frozen_router=True, frozen_SHIFT=True),
        selection="full original VAL min raw asset-equal LogMSE with QLIKE <=1.02 original VAL HC and MSE better HC; fallback original HC; no refit",
        full_test_only_after_all_candidate_states_sealed=True,
        smoke_path=str(smoke_path), smoke_sha256=file_sha(smoke_path),
        budget_proposal=dict(cpu_threads=2, gpu_count=1, wall_seconds=7200),
        full_run_ready=True, financial_fits=0,
        environment=dict(git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                         preexisting_tracked_changes=subprocess.check_output(["git", "status", "--short", "--untracked-files=no"], cwd=ROOT, text=True),
                         python=sys.version, numpy=np.__version__, torch=torch.__version__,
                         cuda_runtime=torch.version.cuda, gpu=torch.cuda.get_device_name(0)),
        independent_design_review="PROTOTYPE; existing-method adaptation only; source implementation not independently certified")
    out.mkdir(parents=True)
    write(out / "protocol.json", protocol)
    write(out / "compute_approval.json", dict(approved=False, protocol_sha256=file_sha(out / "protocol.json"),
          **protocol["budget_proposal"], reason="numeric compute budget awaits explicit approval"))
    return protocol


def run(out):
    protocol, approval = read(out / "protocol.json"), read(out / "compute_approval.json")
    if not approval.get("approved") or approval.get("protocol_sha256") != file_sha(out / "protocol.json") or not approval.get("user_authorization"):
        raise PermissionError("explicit approved compute bound to sealed protocol required")
    if approval["cpu_threads"] != 2 or approval["gpu_count"] != 1 or not 0 < approval["wall_seconds"] <= 7200:
        raise PermissionError("budget mismatch")
    if protocol["experiment_id"] != ID or not protocol["full_run_ready"]:
        raise ValueError("protocol identity/readiness")
    if (out / "execution_started.json").exists():
        raise RuntimeError("no automatic second run")
    for field in ("source_sha256", "design_sha256", "protected_files"):
        for p, h in protocol[field].items():
            if file_sha(ROOT / p) != h:
                raise ValueError("source/design changed: " + p)
    for p, h in protocol["reference_files"].items():
        if file_sha(REF / p) != h:
            raise ValueError("reference changed: " + p)
    if file_sha(PLAN) != protocol["support_plan_sha256"] or file_sha(Path(protocol["smoke_path"])) != protocol["smoke_sha256"]:
        raise ValueError("support/smoke changed")
    if not torch.cuda.is_available():
        raise RuntimeError("approved GPU unavailable")
    torch.set_num_threads(2)
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    budget = Budget(protocol, approval)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("wall cap")))
    signal.setitimer(signal.ITIMER_REAL, approval["wall_seconds"])
    write(out / "execution_started.json", dict(protocol_sha256=file_sha(out / "protocol.json"),
          approval=approval, start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    try:
        plan = read(PLAN)
        tasks = []
        for cid in protocol["cohort_ids"]:
            bundle = load_bundle(plan, "H22_POINT", cid)
            train, val = validate_roles(bundle)
            original = reference.source_hc(bundle, budget.device)
            rt = reference.scores(train, original.predict([r.inputs for r in train]))
            rv = reference.scores(val, original.predict([r.inputs for r in val]))
            for arm in ARMS:
                tasks.append(fit_task(bundle, original, rt, rv, arm, out / "tasks" / cid / arm, budget))
        write(out / "all_candidates_sealed.json", dict(tasks=tasks, TEST_not_scored_before_this_file=True))
        verify_seal(out, protocol)
        assets, predictions = [], []
        for cid in protocol["cohort_ids"]:
            bundle = load_bundle(plan, "H22_POINT", cid)
            for task in [t for t in tasks if t["cohort_id"] == cid]:
                budget.check()
                a, p = evaluate_task(bundle, task, out, protocol, budget.device)
                assets.extend(a)
                predictions.extend(p)
        # Verify exact complete support/targets against cached matching reference,
        # after training and sealing (never use TEST numbers in selection).
        keys, first = {}, None
        with gzip.open(REF / "predictions.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                first = first or r["model"]
                if r["model"] == first:
                    k = (r["asset"], r["origin"], r["target_date"], int(r["row_index"]))
                    if k in keys:
                        raise ValueError("duplicate reference key")
                    keys[k] = float(r["true_log_rv"])
        summary, markets = [], []
        for arm in ARMS:
            own = [r for r in predictions if r["model"] == arm]
            keyed = {(r["asset"], r["origin"], r["target_date"], r["row_index"]): r["target"] for r in own}
            if len(own) != 31240 or len(keys) != 31240 or keyed.keys() != keys.keys() or any(abs(y - keys[k]) > 1e-12 for k, y in keyed.items()):
                raise ValueError("full TEST support mismatch")
            aa = [r for r in assets if r["model"] == arm]
            if len(aa) != 65:
                raise ValueError("asset support mismatch")
            summary.append(dict(model=arm, **{m: float(np.mean([r[m] for r in aa])) for m in METRICS}))
            for market in sorted({r["market"] for r in aa}):
                part = [r for r in aa if r["market"] == market]
                markets.append(dict(model=arm, market=market, assets=len(part), **{m: float(np.mean([r[m] for r in part])) for m in METRICS}))
        csv_write(out / "metrics_summary.csv", summary)
        csv_write(out / "metrics_asset.csv", assets)
        csv_write(out / "metrics_market.csv", markets)
        csv_write(out / "predictions.csv.gz", predictions)
        for p, h in protocol["protected_files"].items():
            if file_sha(ROOT / p) != h:
                raise ValueError("protected artifact changed during execution: " + p)
        write(out / "complete.json", dict(status="COMPLETE_PENDING_INDEPENDENT_REVIEW", neural_fits=budget.fits,
              neural_epochs=budget.epochs, optimizer_steps=budget.steps, seconds=time.monotonic() - budget.start,
              TEST_rows_per_model=31240, summaries=summary))
    except BaseException as exc:
        write(out / "execution_stopped.json", dict(status="STOPPED_NO_AUTOMATIC_RETRY", error=repr(exc),
              neural_fits=budget.fits, neural_epochs=budget.epochs, optimizer_steps=budget.steps,
              seconds=time.monotonic() - budget.start))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "run"))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--smoke", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        if args.smoke is None:
            raise ValueError("--smoke required")
        print(json.dumps(prepare(args.out, args.smoke), ensure_ascii=False))
    else:
        run(args.out)

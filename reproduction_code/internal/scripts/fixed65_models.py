"""Production adapters for the isolated full original TRAIN/VAL/TEST contract.

No import-time fitting, no CLI launcher, and no changes to old model/data code.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from internal.scripts.fixed65_fullsplit import HORIZONS, RowKey, Sample, file_sha, macro_metrics


@dataclass
class Asset:
    name: str
    market: str
    dataset: object
    keys: dict
    indices: dict


class Bundle:
    def __init__(self, assets, horizon, cohort):
        self.assets, self.horizon, self.cohort = assets, horizon, cohort

    def samples(self, role):
        return [Sample(a.keys[i], role, {"asset": name, "row_index": i},
                       float(a.dataset.raw_target_values[i]))
                for name, a in sorted(self.assets.items()) for i in a.indices.get(role, [])]

    def batch(self, name, indices):
        # Use the production window/target implementation, with original row indices.
        ds = copy.copy(self.assets[name].dataset)
        ds.sample_indices = np.asarray(indices, dtype=np.int64)
        items = [ds[i] for i in range(len(ds))]
        return np.stack([item[0] for item in items]).astype(np.float32)


def load_bundle(plan, horizon, cohort_id, *, asset_subset=None):
    """Read the registered source CSVs through Dataset_FinanceHorizon.

    Its unused default scaler sees original TRAIN only; scale=False ensures
    this scaler cannot enter model inputs. Active statistics are fitted below
    solely on the cohort's registered available TRAIN origins.
    """
    from internal.data_provider.finance_horizon_loader import Dataset_FinanceHorizon
    from internal.scripts.fixed65_fullsplit import read_support

    hp = plan["horizons"][horizon]
    cohort = next(c for c in hp["cohorts"] if c["cohort_id"] == cohort_id)
    assets = {}
    for source in hp["sources"]:
        name = source["asset"]
        if asset_subset is not None and name not in asset_subset:
            continue
        path = Path(source["path"])
        if file_sha(path) != source["sha256"]:
            raise ValueError(f"CSV source changed: {name}")
        support = read_support(path, horizon)
        ds = Dataset_FinanceHorizon(root_path=str(path.parent), data_path=path.name,
                flag="train", size=[96, 48, 1], features="MS", target="target",
                scale=False, timeenc=0, freq="d", side_input_contract="legacy4")
        if len(ds.data_x) != source["source_rows"]:
            raise ValueError("production dataset source length")
        keys = {k.row_index: k for role in support.usable.values() for k in role}
        indices = {role: cohort[role+"_indices"].get(name, []) for role in ("TRAIN", "VAL", "TEST")}
        for role, ix in indices.items():
            legal = {k.row_index for k in support.usable[role]}
            if not set(ix).issubset(legal):
                raise ValueError("planned indices differ from original CSV role")
        if not np.all(np.isfinite(ds.data_x)) or np.any(ds.data_x[:, 13] <= 0):
            raise ValueError("nonfinite Base15 or nonpositive realized_quarticity")
        assets[name] = Asset(name, source["market"], ds, keys, indices)
    return Bundle(assets, horizon, cohort)


def statistics(bundle, train):
    result = {}
    for name in sorted({r.key.asset for r in train}):
        ix = np.asarray([r.key.row_index for r in train if r.key.asset == name])
        ds = bundle.assets[name].dataset
        values, y = ds.data_x[ix], ds.raw_target_values[ix]
        q = .5*np.log(values[:, 13])-values[:, 14]
        std = values.std(0).astype(np.float32); std[std < 1e-8] = 1.
        ystd = float(y.std())
        if not np.isfinite(ystd) or ystd <= 0:
            raise ValueError("degenerate TRAIN targets")
        result[name] = {"feature_mean": values.mean(0).astype(np.float32).tolist(),
                        "feature_std": std.tolist(), "target_mean": float(y.mean()),
                        "target_std": ystd, "q0_mean": float(q.mean()),
                        "q0_std": max(float(q.std()), 1e-8)}
    return result


class DeepAdapter:
    def __init__(self, bundle, model, seed, device="cpu"):
        if model not in ("c0", "dle", "dlinear"):
            raise ValueError("unregistered deep adapter")
        self.bundle, self.model, self.seed = bundle, model, seed
        self.device = torch.device(device)
        self.net, self.optimizer, self.stats, self.epoch = None, None, None, 0

    def initialize(self, train):
        from internal.scripts.formal65_train import make_net
        self.net, self.config = make_net(self.model, self.seed)
        self.net.to(self.device)
        self.stats = statistics(self.bundle, train)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=.001, weight_decay=.0001)

    def _forward(self, name, indices):
        from internal.scripts.formal65_train import raw_forward
        state = self.stats[name]
        st = SimpleNamespace(**{k: np.asarray(v, np.float32) if isinstance(v, list) else v
                                for k, v in state.items()})
        raw = self.bundle.batch(name, indices)
        x = torch.from_numpy((raw-st.feature_mean)/st.feature_std).to(self.device)
        current = self.bundle.assets[name].dataset.data_x[np.asarray(indices)]
        q = ((.5*np.log(current[:, 13])-current[:, 14]-st.q0_mean)/st.q0_std).astype(np.float32)
        return raw_forward(self.model, self.net, x, torch.from_numpy(q[:, None]).to(self.device), st)

    def fit_epoch(self, train):
        self.net.train()
        names = sorted({r.key.asset for r in train})
        for ordinal, name in enumerate(names):
            rows = [r for r in train if r.key.asset == name]
            order = np.random.default_rng(self.seed+1009*self.epoch+ordinal).permutation(len(rows))
            for begin in range(0, len(rows), 64):
                part = [rows[int(i)] for i in order[begin:begin+64]]
                pred = self._forward(name, [r.key.row_index for r in part])
                target = torch.tensor([r.target for r in part], dtype=torch.float32,
                                      device=self.device)[:, None]
                loss = torch.nn.functional.mse_loss(pred, target)*len(part)/(len(names)*len(rows))
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite training loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., error_if_nonfinite=True)
                self.optimizer.step()
        self.epoch += 1

    def predict(self, inputs):
        self.net.eval()
        result = np.empty(len(inputs), dtype=np.float64)
        with torch.no_grad():
            for name in sorted({r["asset"] for r in inputs}):
                positions = [i for i, r in enumerate(inputs) if r["asset"] == name]
                for begin in range(0, len(positions), 128):
                    loc = positions[begin:begin+128]
                    result[loc] = self._forward(name, [inputs[i]["row_index"] for i in loc]).cpu().numpy().reshape(-1)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite deep predictions")
        return result.tolist()

    def export_state(self):
        # NumPy arrays avoid torch storage identifiers changing byte fingerprints.
        # JSON metadata also removes incidental Python string/object aliasing.
        meta = {"schema": 1, "model": self.model, "seed": self.seed,
                "config": self.config, "statistics": self.stats, "epoch": self.epoch}
        stream = io.BytesIO()
        torch.save({"metadata_json": json.dumps(meta, sort_keys=True, separators=(",", ":")),
                    "state": [(k, v.detach().cpu().numpy().copy()) for k, v in self.net.state_dict().items()]}, stream)
        return stream.getvalue()

    def restore_state(self, state):
        from internal.scripts.formal65_train import make_net
        payload = torch.load(io.BytesIO(state), map_location="cpu", weights_only=False)
        record = json.loads(payload["metadata_json"])
        if record["model"] != self.model or record["seed"] != self.seed:
            raise ValueError("checkpoint identity")
        if self.net is None:
            self.net, _ = make_net(self.model, self.seed)
            self.net.to(self.device)
        self.stats, self.config, self.epoch = record["statistics"], record["config"], record["epoch"]
        self.net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in payload["state"]})
        self.net.eval()


class HARAdapter:
    def __init__(self, bundle, model):
        if model not in ("log_har", "qlike_har"):
            raise ValueError("unregistered statistical baseline")
        self.bundle, self.model, self.fitted = bundle, model, {}

    def frame(self, name, with_target=False):
        import pandas as pd
        from internal.data_provider.data_loader import FINANCE_HORIZON_FEATURE_COLUMNS
        ds = self.bundle.assets[name].dataset
        frame = pd.DataFrame(ds.data_x, columns=FINANCE_HORIZON_FEATURE_COLUMNS)
        if with_target:
            frame["target"] = ds.raw_target_values
        return frame

    def fit(self, train):
        from internal.scripts.run_finance_baseline import BASELINE_REGISTRY
        for name in sorted({r.key.asset for r in train}):
            ix = np.asarray([r.key.row_index for r in train if r.key.asset == name])
            self.fitted[name] = BASELINE_REGISTRY[self.model]().fit(self.frame(name, True), ix, target_column="target")

    def predict(self, inputs):
        result = np.empty(len(inputs), dtype=np.float64)
        for name in sorted({r["asset"] for r in inputs}):
            loc = [i for i, r in enumerate(inputs) if r["asset"] == name]
            ix = np.asarray([inputs[i]["row_index"] for i in loc])
            result[loc] = self.fitted[name].predict(self.frame(name), ix)
        return result.tolist()

    def export_state(self):
        return pickle.dumps({"model": self.model, "models": self.fitted}, protocol=4)

    def restore_state(self, state):
        record = pickle.loads(state)
        if record["model"] != self.model:
            raise ValueError("statistical checkpoint identity")
        self.fitted = record["models"]


def record(bundle, samples, predictions, stats):
    names = sorted(bundle.assets)
    return {"asset": np.asarray([r.key.asset for r in samples]),
            "market": np.asarray([bundle.assets[r.key.asset].market for r in samples]),
            "asset_id": np.asarray([names.index(r.key.asset) for r in samples]),
            "origin": np.asarray([r.key.origin for r in samples]),
            "target_date": np.asarray([r.key.target_date for r in samples]),
            "row_index": np.asarray([r.key.row_index for r in samples]),
            "target": np.asarray([r.target for r in samples]),
            "prediction": np.asarray(predictions, dtype=np.float64),
            "target_std": np.asarray([stats[r.key.asset]["target_std"] for r in samples])}


from models.MSDE_Vol import fit_hc_calibration, fit_router_numeric_safe, hc_prediction


class HCAdapter:
    """Self-contained, inference-only whole HC pipeline; no center or refit."""
    def __init__(self, bundle, calibration, c0_state, dle_state, device="cpu"):
        self.bundle, self.calibration = bundle, calibration
        self.c0_state, self.dle_state = c0_state, dle_state
        seed = calibration["seed"]
        self.c0 = DeepAdapter(bundle, "c0", seed, device)
        self.dle = DeepAdapter(bundle, "dle", seed, device)
        self.c0.restore_state(c0_state); self.dle.restore_state(dle_state)
        if self.c0.stats != self.dle.stats:
            raise ValueError("HC core normalization mismatch")

    def predict(self, inputs):
        return hc_prediction(self.calibration, self.bundle.horizon,
            [self.bundle.assets[r["asset"]].market for r in inputs],
            self.c0.predict(inputs), self.dle.predict(inputs),
            [self.c0.stats[r["asset"]]["target_std"] for r in inputs]).tolist()

    def export_state(self):
        stream = io.BytesIO()
        torch.save({"schema": "fixed65_whole_HC_1", "calibration_json": json.dumps(self.calibration, sort_keys=True),
                    "c0_checkpoint": self.c0_state, "dle_checkpoint": self.dle_state}, stream)
        return stream.getvalue()

    @classmethod
    def from_state(cls, bundle, state, device="cpu"):
        obj = torch.load(io.BytesIO(state), map_location="cpu", weights_only=False)
        if obj["schema"] != "fixed65_whole_HC_1":
            raise ValueError("HC checkpoint schema")
        return cls(bundle, json.loads(obj["calibration_json"]), obj["c0_checkpoint"], obj["dle_checkpoint"], device)


def write_asset_results(directory, bundle, rows, prediction, *, model, seed, run_type,
                        state=None, history=None, protocol_sha="", source_checkpoints=None):
    """Reuse standard finance writer and registry, in an isolated version root."""
    from internal.scripts.run_finance_baseline import _write_results
    from internal.utils.finance_result_registry import register_finance_result
    from internal.utils.finance_metrics import log_rv_to_rv

    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.mkdir(parents=True)
    prediction = np.asarray(prediction, dtype=np.float64)
    if len(rows) != len(prediction):
        raise ValueError("prediction support length")
    registered = []
    for name in sorted({r.key.asset for r in rows}):
        loc = [i for i, r in enumerate(rows) if r.key.asset == name]
        part = [rows[i] for i in loc]
        a = bundle.assets[name]; result_dir = directory/name; result_dir.mkdir()
        config = {"run_id": directory.parent.name+"/"+directory.name+"/"+name,
                  "setting": directory.parent.name+"_"+directory.name+"_"+name,
                  "timestamp": datetime.now(timezone.utc).isoformat(), "status": "VALID_SUCCESS",
                  "data_version": "09", "run_type": run_type, "asset": name, "market": a.market,
                  "model": model, "horizon": HORIZONS[bundle.horizon], "pred_len": HORIZONS[bundle.horizon],
                  "seed": seed, "seq_len": 96, "label_len": 48, "enc_in": 15,
                  "d_model": "", "n_heads": "", "batch_size": 64, "learning_rate": .001,
                  "train_epochs": len(history or []), "patience": 6,
                  "results_path": str(directory.parent.resolve()), "run_command": "python -m internal.scripts.fixed65_run",
                  "protocol_sha256": protocol_sha, "source_checkpoints": source_checkpoints or {},
                  "target_definition": "log(RV[t+H]); direct single output", "refit_after_selection": False}
        if model in ("log_har", "qlike_har"):
            config.update(seq_len=22, label_len="", enc_in=1, batch_size="", learning_rate="",
                          train_epochs="", patience="", comparison_training_support_window=96)
        y = np.asarray([r.target for r in part]); dates = np.asarray([r.key.target_date for r in part])
        metadata = a.dataset.evaluation_metadata.iloc[[r.key.row_index for r in part]].reset_index(drop=True)
        _write_results(str(result_dir), config, dates, prediction[loc], y, log_rv_to_rv(y), metadata)
        (result_dir/"console.log").write_text("Isolated fixed full-split evaluation; "+run_type+"\n")
        if state is not None:
            (result_dir/"checkpoint.pth").write_bytes(state)
        if history is not None:
            with (result_dir/"training_history.csv").open("w", newline="") as f:
                staged = any("stage" in e for e in history)
                writer = csv.DictWriter(f, fieldnames=["epoch", "val_loss", "is_best_epoch"]+(["stage"] if staged else []))
                writer.writeheader()
                best = min(history, key=lambda x: x["log_mse"])["epoch"]
                writer.writerows({"epoch": e["epoch"], "val_loss": e["log_mse"],
                    "is_best_epoch": e.get("stage") == "SHIFT_SELECTED" if staged else e["epoch"] == best,
                    **({"stage": e["stage"]} if staged else {})} for e in history)
        summary, _ = register_finance_result(str(result_dir))
        registered.append({"asset": name, "directory": str(result_dir), "summary": summary})
    return registered

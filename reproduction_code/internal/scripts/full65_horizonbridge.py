#!/usr/bin/env python3
"""Refit and adjudicate HorizonBridge-HC on the 65-asset development split."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from internal.model.HDLC import DecompositionLinearBranch
from publication_benchmark.easy_batch import SequenceBatch
from internal.scripts import full65_refit as base


OUT = base.OUT
SEEDS = base.SEEDS
HORIZONS = tuple(base.HORIZONS)
STEPS = {"H1": 1, "H5": 5, "H22": 22}
METRICS = ("log_mse", "qlike", "log_mae", "log_rmse")
PRIMARY = ("log_mse", "qlike", "log_rmse")


class HorizonBridgeBlocked(RuntimeError):
    pass


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_npz(path: Path, **values: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    np.savez_compressed(temporary, **values)
    os.replace(temporary, path)


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    p = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or y.size == 0 or not np.isfinite(np.column_stack((y, p))).all():
        raise HorizonBridgeBlocked("invalid metric inputs")
    error = p - y
    mse = float(np.mean(error * error))
    return {
        "log_mse": mse,
        "qlike": float(np.mean(np.expm1(-error) + error)),
        "log_mae": float(np.mean(np.abs(error))),
        "log_rmse": math.sqrt(mse),
    }


def equal_asset_metrics(record: Mapping[str, np.ndarray], prediction: np.ndarray) -> dict[str, float]:
    rows = [metrics(record["target"][record["asset_id"] == asset_id], prediction[record["asset_id"] == asset_id]) for asset_id in np.unique(record["asset_id"])]
    result = {name: float(np.mean([row[name] for row in rows])) for name in ("log_mse", "qlike", "log_mae")}
    result["log_rmse"] = math.sqrt(result["log_mse"])
    return result


def _dle_arrays(context, split: str, part: int, model: DecompositionLinearBranch, statistics: Mapping[str, Any]) -> dict[str, np.ndarray]:
    output: dict[str, list[Any]] = {name: [] for name in ("asset", "market", "asset_id", "origin", "target_date", "target", "prediction", "target_std")}
    model.eval()
    for asset_id, asset in enumerate(sorted(context.data)):
        item = context.data[asset]
        indices = context.indices[asset][part]
        state = statistics[asset]
        scaled = ((item.values - state["feature_mean"]) / state["feature_std"]).astype(np.float32)
        history = np.stack([scaled[index - 21:index + 1] for index in indices])
        parts = []
        with torch.no_grad():
            for start in range(0, len(history), 256):
                standardized = model(torch.from_numpy(history[start:start + 256])).reshape(-1).numpy()
                parts.append(state["target_mean"] + state["target_std"] * standardized)
        prediction = np.concatenate(parts).astype(np.float64)
        count = len(indices)
        output["asset"].extend([asset] * count)
        output["market"].extend([item.market] * count)
        output["asset_id"].extend([asset_id] * count)
        output["origin"].extend(item.dates[indices].tolist())
        output["target_date"].extend(item.target_dates[indices].tolist())
        output["target"].extend(item.target[indices].tolist())
        output["prediction"].extend(prediction.tolist())
        output["target_std"].extend([state["target_std"]] * count)
    return {
        key: np.asarray(values, dtype=(np.int64 if key == "asset_id" else np.float64 if key in {"target", "prediction", "target_std"} else str))
        for key, values in output.items()
    }


def train_dle(horizon: str, seed: int) -> dict[str, Any]:
    torch.set_num_threads(2)
    directory = OUT / "horizonbridge" / "dle" / horizon / f"seed{seed}"
    complete = directory / "complete.json"
    checkpoint = directory / "checkpoint.pt"
    prediction_path = directory / "predictions.npz"
    if complete.is_file() and checkpoint.is_file() and prediction_path.is_file():
        value = json.loads(complete.read_text())
        if value.get("status") == "DLE_COMPLETE" and value.get("checkpoint_sha256") == sha(checkpoint) and value.get("predictions_sha256") == sha(prediction_path):
            return {"status": "DLE_REUSE_COMPLETE", "horizon": horizon, "seed": seed}
        raise HorizonBridgeBlocked("DLE completion identity conflict")
    _, context, _ = base.build_context(horizon)
    statistics = {}
    for asset, item in context.data.items():
        values = item.values[item.train]
        target = item.target[item.train]
        feature_std = values.std(axis=0); feature_std[feature_std < 1e-8] = 1.0
        target_std = float(target.std())
        if target_std <= 0 or not np.isfinite(target_std):
            raise HorizonBridgeBlocked(f"{horizon}/{asset}: invalid DLE target scale")
        statistics[asset] = {
            "feature_mean": values.mean(axis=0), "feature_std": feature_std,
            "target_mean": float(target.mean()), "target_std": target_std,
        }
    torch.manual_seed(seed); np.random.seed(seed)
    model = DecompositionLinearBranch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best_state, best_value, selected_epoch, stale = None, float("inf"), None, 0
    history = []
    assets = sorted(context.data)
    for epoch in range(30):
        model.train()
        for ordinal, asset in enumerate(assets):
            item = context.data[asset]; indices = context.indices[asset][0]; state = statistics[asset]
            scaled = ((item.values - state["feature_mean"]) / state["feature_std"]).astype(np.float32)
            order = np.random.default_rng(seed + epoch * 1009 + ordinal).permutation(indices)
            for start in range(0, len(order), 64):
                current = order[start:start + 64]
                x = torch.from_numpy(np.stack([scaled[index - 21:index + 1] for index in current]))
                raw = state["target_mean"] + state["target_std"] * model(x).reshape(-1)
                y = torch.from_numpy(item.target[current].astype(np.float32))
                loss = F.mse_loss(raw, y) * (len(current) / (len(assets) * len(indices)))
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        selected = _dle_arrays(context, "VAL_SELECT", 1, model, statistics)
        value = equal_asset_metrics(selected, selected["prediction"])["log_mse"]
        history.append({"epoch": epoch + 1, "val_select_log_mse": value})
        if value < best_value:
            best_value, selected_epoch, stale = value, epoch + 1, 0
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 6:
                break
    if best_state is None or selected_epoch is None:
        raise HorizonBridgeBlocked("DLE selection failed")
    model.load_state_dict(best_state, strict=True); model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
    torch.save({"horizon": horizon, "seed": seed, "selected_epoch": selected_epoch, "state_dict": best_state, "parameter_count": 46}, temporary)
    os.replace(temporary, checkpoint)
    archive: dict[str, Any] = {"metadata": np.asarray(json.dumps({"horizon": horizon, "seed": seed, "selected_epoch": selected_epoch, "support_sha256": context.support_sha, "training_history": history}, sort_keys=True))}
    for split, part in (("TRAIN", 0), ("SELECT", 1), ("EVAL", 2)):
        for key, value in _dle_arrays(context, split, part, model, statistics).items():
            archive[f"{split}_{key}"] = value
    atomic_npz(prediction_path, **archive)
    result = {
        "status": "DLE_COMPLETE", "horizon": horizon, "seed": seed,
        "asset_count": len(assets), "selected_epoch": selected_epoch,
        "val_select_log_mse": best_value, "support_sha256": context.support_sha,
        "checkpoint_sha256": sha(checkpoint), "predictions_sha256": sha(prediction_path),
        "test_accessed": False,
    }
    atomic_json(complete, result)
    return result


def load_dle(horizon: str, seed: int) -> dict[str, dict[str, np.ndarray]]:
    path = OUT / "horizonbridge" / "dle" / horizon / f"seed{seed}" / "predictions.npz"
    complete = json.loads(path.with_name("complete.json").read_text())
    if complete.get("status") != "DLE_COMPLETE" or complete.get("predictions_sha256") != sha(path):
        raise HorizonBridgeBlocked("DLE archive identity conflict")
    with np.load(path, allow_pickle=False) as values:
        return {split: {key: np.asarray(values[f"{split}_{key}"]) for key in ("asset", "market", "asset_id", "origin", "target_date", "target", "prediction", "target_std")} for split in ("TRAIN", "SELECT", "EVAL")}


def c0_predictions(horizon: str, seed: int) -> dict[str, dict[str, np.ndarray]]:
    engine, context, _ = base.build_context(horizon)
    engine.SEED = seed
    root = OUT / "development" / horizon / f"seed{seed}"
    checkpoint = root / "c0/checkpoint/fitted.pt"
    complete = root / "c0/complete.json"
    if not checkpoint.is_file() or not complete.is_file():
        raise HorizonBridgeBlocked(f"missing C0 completion: {horizon}/{seed}")
    adapter = engine._restore_shared(context, "c0", checkpoint)
    result = {}
    for split, part in (("TRAIN", 0), ("SELECT", 1), ("EVAL", 2)):
        batch = engine._seq_batch(context, "VAL_EVAL", part)
        _, prediction = adapter.predict(batch)
        assets = np.asarray([key.asset for key in batch.keys])
        asset_list = sorted(context.data)
        mapping = {asset: index for index, asset in enumerate(asset_list)}
        item_indices = np.concatenate([context.indices[asset][part] for asset in asset_list])
        target = np.concatenate([context.data[asset].target[context.indices[asset][part]] for asset in asset_list])
        origin = np.concatenate([context.data[asset].dates[context.indices[asset][part]] for asset in asset_list])
        target_date = np.concatenate([context.data[asset].target_dates[context.indices[asset][part]] for asset in asset_list])
        market = np.concatenate([np.repeat(context.data[asset].market, len(context.indices[asset][part])) for asset in asset_list])
        target_std = np.concatenate([np.repeat(adapter.statistics[asset].target_std, len(context.indices[asset][part])) for asset in asset_list])
        result[split] = {
            "asset": assets, "market": market,
            "asset_id": np.asarray([mapping[asset] for asset in assets], dtype=np.int64),
            "origin": origin.astype(str), "target_date": target_date.astype(str),
            "target": target.astype(np.float64), "prediction": np.asarray(prediction, dtype=np.float64),
            "target_std": target_std.astype(np.float64),
        }
    return result


def align(c0: Mapping[str, np.ndarray], dle: Mapping[str, np.ndarray]) -> None:
    for key in ("asset", "market", "asset_id", "origin", "target_date", "target"):
        if c0[key].shape != dle[key].shape or not np.array_equal(c0[key], dle[key]):
            raise HorizonBridgeBlocked(f"C0/DLE alignment failed: {key}")


def fit_router(records: Mapping[tuple[str, int], Mapping[str, Mapping[str, np.ndarray]]]):
    coefficients = {}
    for horizon in HORIZONS:
        cells = []
        for seed in SEEDS:
            row = records[horizon, seed]["SELECT"]
            for asset_id in np.unique(row["asset_id"]):
                use = row["asset_id"] == asset_id
                error = row["c0"][use] - row["target"][use]
                delta = row["dle"][use] - row["c0"][use]
                cells.append([np.mean(error * error), np.mean(error * delta), np.mean(delta * delta)])
        coefficients[horizon] = np.mean(cells, axis=0)
    a = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    def objective():
        terms = []
        for horizon in HORIZONS:
            gate = torch.sigmoid(b + torch.nn.functional.softplus(a) * math.log(STEPS[horizon]))
            c = coefficients[horizon]
            terms.append((c[0] + 2 * gate * c[1] + gate * gate * c[2]) / c[0])
        return torch.stack(terms).mean()
    initial = float(objective().detach())
    optimizer = torch.optim.LBFGS([a, b], max_iter=500, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15)
    def closure():
        optimizer.zero_grad(); value = objective(); value.backward(); return value
    optimizer.step(closure)
    gates = {horizon: float(torch.sigmoid(b + torch.nn.functional.softplus(a) * math.log(STEPS[horizon])).detach()) for horizon in HORIZONS}
    final = float(objective().detach())
    if final > initial + 1e-10 or not (0 < gates["H1"] < gates["H5"] < gates["H22"] < 1):
        raise HorizonBridgeBlocked("router validity failed")
    return gates, {"a": float(a.detach()), "b": float(b.detach()), "J_initial": initial, "J_final": final, "gates": gates, "coefficients": {key: value.tolist() for key, value in coefficients.items()}}


def market_block(market: str) -> str:
    return {"us_equity_volare": "US40", "china_index": "CHINA20", "binance_spot": "CRYPTO5"}[str(market)]


def fit_shift(train: Mapping[str, np.ndarray], select: Mapping[str, np.ndarray], gate: float, seed: int) -> dict[str, Any]:
    ids = train["asset_id"]
    unique, counts = np.unique(ids, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    weights = np.asarray([len(ids) / (len(unique) * count_map[int(value)]) for value in ids], dtype=np.float64)
    parameter = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    optimizer = torch.optim.AdamW([parameter], lr=0.001, weight_decay=0.0001)
    y = torch.from_numpy(train["target"]); p = torch.from_numpy(train["v1c"]); scale = torch.from_numpy(train["target_std"]); weight = torch.from_numpy(weights)
    baseline = equal_asset_metrics(select, select["v1c"])
    chosen = {"epoch": 0, "parameter": 0.0, "standardized_shift": 0.0, "metrics": baseline}
    for epoch in range(1, 21):
        order = np.random.default_rng(seed + 1009 * epoch).permutation(len(y))
        for start in range(0, len(order), 1024):
            ix = torch.from_numpy(order[start:start + 1024])
            delta = 0.1 * torch.tanh(parameter) * gate
            error = p[ix] + scale[ix] * delta - y[ix]
            loss = ((torch.expm1(-error) + error) * weight[ix]).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_([parameter], 1.0); optimizer.step()
        delta = float((0.1 * torch.tanh(parameter) * gate).detach())
        current = equal_asset_metrics(select, select["v1c"] + select["target_std"] * delta)
        if all(current[name] <= 1.02 * baseline[name] + 1e-12 for name in ("log_mse", "log_mae", "log_rmse")) and current["qlike"] < chosen["metrics"]["qlike"]:
            chosen = {"epoch": epoch, "parameter": float(parameter.detach()), "standardized_shift": delta, "metrics": current}
    return {"selected": chosen, "baseline": baseline, "train_rows": len(y), "select_rows": len(select["target"])}


def subset(record: Mapping[str, np.ndarray], use: np.ndarray) -> dict[str, np.ndarray]:
    return {key: np.asarray(value)[use] for key, value in record.items()}


def old_c0_sources() -> dict[tuple[str, int], Path]:
    values = {}
    for seed in SEEDS:
        h1 = "publication_benchmark_h1_pilot_run2" if seed == 2026 else f"publication_benchmark_h1_seed{seed}"
        values["H1", seed] = ROOT / f"research_state/paper_c/{h1}/model_metrics/c0.json"
        values["H5", seed] = ROOT / f"publication_benchmark_h5_direct/seed{seed}/c0/metrics.json"
        values["H22", seed] = ROOT / f"publication_benchmark_h22_direct/seed{seed}/c0/metrics.json"
    return values


def finalize() -> dict[str, Any]:
    if not (OUT / "protocol_frozen.json").is_file() or not (OUT / "preflight.json").is_file():
        raise HorizonBridgeBlocked("protocol/preflight missing")
    records = {}
    for horizon in HORIZONS:
        for seed in SEEDS:
            c0 = c0_predictions(horizon, seed)
            dle = load_dle(horizon, seed)
            records[horizon, seed] = {}
            for split in ("TRAIN", "SELECT", "EVAL"):
                align(c0[split], dle[split])
                records[horizon, seed][split] = {**c0[split], "c0": c0[split]["prediction"], "dle": dle[split]["prediction"]}
    gates, router = fit_router(records)
    shifts = {}
    for horizon in HORIZONS:
        for seed in SEEDS:
            for split in ("TRAIN", "SELECT", "EVAL"):
                row = records[horizon, seed][split]
                row["v1c"] = (1 - gates[horizon]) * row["c0"] + gates[horizon] * row["dle"]
                row["shift"] = row["v1c"].copy()
            blocks = np.asarray([market_block(value) for value in records[horizon, seed]["TRAIN"]["market"]])
            for block in ("US40", "CHINA20", "CRYPTO5"):
                train_use = blocks == block
                select_blocks = np.asarray([market_block(value) for value in records[horizon, seed]["SELECT"]["market"]])
                selection = fit_shift(subset(records[horizon, seed]["TRAIN"], train_use), subset(records[horizon, seed]["SELECT"], select_blocks == block), gates[horizon], seed)
                shifts[horizon, seed, block] = selection
                delta = selection["selected"]["standardized_shift"]
                for split in ("SELECT", "EVAL"):
                    use = np.asarray([market_block(value) == block for value in records[horizon, seed][split]["market"]])
                    row = records[horizon, seed][split]
                    row["shift"][use] += row["target_std"][use] * delta
    centers = {}
    for seed in SEEDS:
        row = records["H5", seed]["SELECT"]
        for asset in np.unique(row["asset"]):
            use = row["asset"] == asset
            residual = row["target"][use] - row["shift"][use]
            n = len(residual); mean = float(residual.mean())
            shrink = abs(mean) / (abs(mean) + float(np.mean(np.abs(residual))) / math.sqrt(n) + 1e-12)
            scale = float(row["target_std"][use][0])
            center = float(np.clip(mean * shrink, -0.2 * scale, 0.2 * scale)) if n >= 22 else 0.0
            centers[seed, str(asset)] = {"n": n, "mean_residual": mean, "shrink": shrink, "raw_center": center, "H5_train_std": scale}
    prediction_rows, hc_asset_rows = [], []
    for horizon in HORIZONS:
        for seed in SEEDS:
            row = records[horizon, seed]["EVAL"]
            correction = np.zeros(len(row["target"]), dtype=np.float64) if horizon == "H1" else np.asarray([0.5 * centers[seed, str(asset)]["raw_center"] for asset in row["asset"]])
            hc = row["shift"] + correction
            for asset in np.unique(row["asset"]):
                use = row["asset"] == asset
                item = {"model": "horizonbridge_hc", "horizon": base.HORIZONS[horizon]["dataset"], "seed": seed, "asset": str(asset), "market": str(row["market"][use][0]), "origin_count": int(use.sum()), **metrics(row["target"][use], hc[use])}
                hc_asset_rows.append(item)
            for index in range(len(hc)):
                prediction_rows.append({"model": "horizonbridge_hc", "horizon": base.HORIZONS[horizon]["dataset"], "seed": seed, "asset": str(row["asset"][index]), "market": str(row["market"][index]), "forecast_origin": str(row["origin"][index]), "target_date": str(row["target_date"][index]), "target": float(row["target"][index]), "prediction": float(hc[index]), "c0": float(row["c0"][index]), "dle": float(row["dle"][index]), "v1c": float(row["v1c"][index]), "shift": float(row["shift"][index]), "center_correction": float(correction[index])})
    result_dir = OUT / "adjudication"; result_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(result_dir / "horizonbridge_hc_predictions.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(prediction_rows[0])); writer.writeheader(); writer.writerows(prediction_rows)
    all_asset_rows = []
    for horizon in HORIZONS:
        for seed in SEEDS:
            root = OUT / "development" / horizon / f"seed{seed}"
            models = base.MODELS if seed == 2026 else tuple(base.STOCHASTIC)
            for model in models:
                path = root / model / "metrics.json"
                if not path.is_file(): raise HorizonBridgeBlocked(f"missing base metric: {horizon}/{seed}/{model}")
                content = json.loads(path.read_text())
                for row in content["asset_rows"]:
                    all_asset_rows.append({**row, "horizon": base.HORIZONS[horizon]["dataset"], "market": records[horizon, seed]["EVAL"]["market"][records[horizon, seed]["EVAL"]["asset"] == row["asset"]][0]})
    all_asset_rows.extend(hc_asset_rows)
    seed_summary = []
    identities = sorted({(row["model"], row["horizon"], row["seed"]) for row in all_asset_rows})
    for model, horizon, seed in identities:
        rows = [row for row in all_asset_rows if (row["model"], row["horizon"], row["seed"]) == (model, horizon, seed)]
        summary = {"model": model, "horizon": horizon, "seed": seed, "asset_count": len(rows)}
        for name in ("log_mse", "qlike", "log_mae"):
            summary[name] = float(np.mean([float(row[name]) for row in rows]))
        summary["log_rmse"] = math.sqrt(summary["log_mse"])
        seed_summary.append(summary)
    model_summary = []
    for model, horizon in sorted({(row["model"], row["horizon"]) for row in seed_summary}):
        rows = [row for row in seed_summary if (row["model"], row["horizon"]) == (model, horizon)]
        summary = {"model": model, "horizon": horizon, "seed_count": len(rows)}
        for name in ("log_mse", "qlike", "log_mae"):
            summary[name] = float(np.mean([row[name] for row in rows]))
        summary["log_rmse"] = math.sqrt(summary["log_mse"])
        model_summary.append(summary)
    rankings = []
    for horizon in ("H1", "H5_POINT", "H22_POINT"):
        for name in METRICS:
            rows = sorted((row for row in model_summary if row["horizon"] == horizon), key=lambda row: (row[name], row["model"]))
            rankings.extend({"horizon": horizon, "metric": name, "model": row["model"], "rank": rank, "value": row[name]} for rank, row in enumerate(rows, 1))
    hc_ranks = [row for row in rankings if row["model"] == "horizonbridge_hc" and row["metric"] in PRIMARY]
    overall_rank = float(np.mean([row["rank"] for row in hc_ranks]))
    horizon_gate = {}
    for horizon in ("H1", "H5_POINT", "H22_POINT"):
        values = [row["rank"] for row in hc_ranks if row["horizon"] == horizon]
        horizon_gate[horizon] = {"ranks": values, "pass": sum(value <= 3 for value in values) >= 2 and max(values) <= 6}
    core = {}
    for horizon in ("H1", "H5_POINT", "H22_POINT"):
        hc = next(row for row in model_summary if row["model"] == "horizonbridge_hc" and row["horizon"] == horizon)
        c0 = next(row for row in model_summary if row["model"] == "c0" and row["horizon"] == horizon)
        core[horizon] = {name: 100 * (hc[name] / c0[name] - 1) for name in ("log_mse", "qlike")}
        core[horizon]["pass"] = core[horizon]["log_mse"] <= 1.0 and core[horizon]["qlike"] <= 1.0
    legacy = {}
    for horizon in HORIZONS:
        cells = []
        for seed in SEEDS:
            source = old_c0_sources()[horizon, seed]
            old = json.loads(source.read_text())["asset_rows"]
            old_assets = {row["asset"] for row in old}
            new = [row for row in all_asset_rows if row["model"] == "c0" and row["horizon"] == base.HORIZONS[horizon]["dataset"] and row["seed"] == seed and row["asset"] in old_assets]
            for name in ("log_mse", "qlike"):
                old_value = float(np.mean([float(row[name]) for row in old]))
                new_value = float(np.mean([float(row[name]) for row in new]))
                cells.append({"seed": seed, "metric": name, "old": old_value, "new": new_value, "degradation_pct": 100 * (new_value / old_value - 1), "source": str(source.relative_to(ROOT)), "source_sha256": sha(source)})
        means = {name: float(np.mean([cell["degradation_pct"] for cell in cells if cell["metric"] == name])) for name in ("log_mse", "qlike")}
        legacy[base.HORIZONS[horizon]["dataset"]] = {"cells": cells, "mean_degradation_pct": means, "pass": float(np.mean(list(means.values()))) <= 2.0 and not (means["log_mse"] > 3.0 and means["qlike"] > 3.0)}
    group_rows = []
    for horizon in ("H1", "H5_POINT", "H22_POINT"):
        for block in ("US40", "CHINA20", "CRYPTO5"):
            rows = [row for row in hc_asset_rows if row["horizon"] == horizon and market_block(row["market"]) == block]
            group_rows.append({"horizon": horizon, "block": block, "assets": len({row["asset"] for row in rows}), **{name: float(np.mean([row[name] for row in rows])) for name in METRICS}})
    gates = {
        "coverage": len(hc_asset_rows) == 65 * 3 * 3 and all(row["asset_count"] == 65 for row in seed_summary),
        "overall_rank": {"value": overall_rank, "threshold": 3.0, "pass": overall_rank <= 3.0},
        "horizon_protection": {"details": horizon_gate, "pass": all(value["pass"] for value in horizon_gate.values())},
        "core_protection": {"details": core, "pass": all(value["pass"] for value in core.values())},
        "legacy_subset_protection": {"details": legacy, "pass": all(value["pass"] for value in legacy.values())},
    }
    promoted = bool(gates["coverage"] and all(value["pass"] for key, value in gates.items() if key != "coverage"))
    def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
        fields = tuple(dict.fromkeys(key for row in rows for key in row))
        with (result_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    write_csv("metrics_asset_seed.csv", all_asset_rows)
    write_csv("metrics_seed_summary.csv", seed_summary)
    write_csv("metrics_model_summary.csv", model_summary)
    write_csv("rankings.csv", rankings)
    write_csv("horizonbridge_hc_group_summary.csv", group_rows)
    atomic_json(result_dir / "router.json", router)
    atomic_json(result_dir / "shift.json", {f"{horizon}/{seed}/{block}": value for (horizon, seed, block), value in shifts.items()})
    atomic_json(result_dir / "center.json", {f"{seed}/{asset}": value for (seed, asset), value in centers.items()})
    decision = {"experiment_id": "PAPER-C-65-ASSET-FULL-REFIT-0", "status": "PROMOTED_TO_FROZEN_TEST" if promoted else "TRAIN_VAL_GATE_FAILED_KEEP_47_ASSET_RESULT", "promoted": promoted, "gates": gates, "test_accessed": False}
    atomic_json(result_dir / "promotion_decision.json", decision)
    inventory = {str(path.relative_to(result_dir)): sha(path) for path in sorted(result_dir.iterdir()) if path.is_file() and path.name != "sha256_manifest.json"}
    atomic_json(result_dir / "sha256_manifest.json", inventory)
    return decision


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train-dle")
    train.add_argument("--horizon", choices=HORIZONS, required=True)
    train.add_argument("--seed", choices=SEEDS, type=int, required=True)
    sub.add_parser("finalize")
    args = parser.parse_args(argv)
    value = train_dle(args.horizon, args.seed) if args.command == "train-dle" else finalize()
    print(json.dumps(value, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

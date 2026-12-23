#!/usr/bin/env python3
"""Isolated 65-asset TRAIN/VAL runner for Paper C.

The module reuses the frozen benchmark model implementations while replacing
only the old 47-asset support authorities.  It never converts TEST features or
targets to numeric values.  Commands are resumable at model/horizon/seed level.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "research_state/paper_c/65_asset_full_refit_0"
DATA_ROOT = ROOT / "finance/09_final_horizon_datasets"
ASSET_COUNT = 65
SEEDS = (2026, 2027, 2028)
HORIZONS = {
    "H1": {"dataset": "H1", "step": 1, "target": "log(RV[t+1])"},
    "H5": {"dataset": "H5_POINT", "step": 5, "target": "log(RV[t+5])"},
    "H22": {"dataset": "H22_POINT", "step": 22, "target": "log(RV[t+22])"},
}
MODELS = ("log_har", "harq", "qlike_har", "garch", "xgboost", "lstm", "dlinear", "timebridge", "c0", "itransformer", "patchtst")
DETERMINISTIC = {"log_har", "harq", "qlike_har", "garch"}
STOCHASTIC = {"xgboost", "lstm", "dlinear", "timebridge", "c0", "itransformer", "patchtst"}
BASE15 = (
    "daily_return", "high_low_log_range", "log_volume", "log_activity",
    "activity_available", "taker_buy_ratio", "orderflow_available",
    "log_har_rv_w", "log_har_rv_m", "upside_rv", "downside_rv",
    "bipower_variation", "jump_variation", "realized_quarticity",
    "current_log_rv",
)
REQUIRED = {
    "date", "target_start_date", "target_end_date", "symbol", "market",
    "horizon", "split", "context_only", "use_for_train",
    "use_for_validation", "use_for_test", "target", "target_rv", *BASE15,
}


class Full65Blocked(RuntimeError):
    pass


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_obj(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)


def asset_paths(horizon: str) -> dict[str, Path]:
    cfg = HORIZONS[horizon]
    dataset = cfg["dataset"]
    suffix = f"_{dataset}"
    paths: dict[str, Path] = {}
    for path in sorted((DATA_ROOT / dataset).glob(f"**/*{suffix}.csv")):
        asset = path.stem.removesuffix(suffix)
        if not asset or asset in paths:
            raise Full65Blocked(f"{horizon}: duplicate or empty asset identity: {asset}")
        paths[asset] = path
    if len(paths) != ASSET_COUNT:
        raise Full65Blocked(f"{horizon}: expected {ASSET_COUNT} assets, found {len(paths)}")
    return paths


def _read_prefix(horizon: str, asset: str, path: Path):
    """Read the complete development prefix and stop at the first TEST row.

    The boundary row is inspected only through split flags.  Its feature and
    target strings are never converted, retained, scored, or returned.
    """
    from internal.scripts.benchmark_refit import DevelopmentRows

    cfg = HORIZONS[horizon]
    rows: list[dict[str, str]] = []
    test_boundary_seen = False
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not REQUIRED.issubset(reader.fieldnames):
            raise Full65Blocked(f"{horizon}/{asset}: schema mismatch")
        for row in reader:
            if row["use_for_test"] == "1" or row["split"].strip().lower() == "test":
                test_boundary_seen = True
                break
            rows.append(row)
    if not rows or not test_boundary_seen:
        raise Full65Blocked(f"{horizon}/{asset}: missing development prefix or TEST boundary")
    if any(row["symbol"] != asset or row["horizon"] != str(cfg["step"]) for row in rows):
        raise Full65Blocked(f"{horizon}/{asset}: identity mismatch")
    if any(row["target_start_date"] != row["target_end_date"] for row in rows):
        raise Full65Blocked(f"{horizon}/{asset}: non-point target")
    dates = np.asarray([row["date"] for row in rows])
    starts = np.asarray([row["target_start_date"] for row in rows])
    ends = np.asarray([row["target_end_date"] for row in rows])
    if dates.tolist() != sorted(dates.tolist()) or len(set(dates.tolist())) != len(dates):
        raise Full65Blocked(f"{horizon}/{asset}: observation chronology")
    if any(target <= origin for origin, target in zip(dates, starts)):
        raise Full65Blocked(f"{horizon}/{asset}: non-causal target date")
    values = np.asarray([[float(row[name]) for name in BASE15] for row in rows], dtype=np.float64)
    target = np.asarray([float(row["target"]) for row in rows], dtype=np.float64)
    target_rv = np.asarray([float(row["target_rv"]) for row in rows], dtype=np.float64)
    if not np.isfinite(np.column_stack((values, target, target_rv))).all():
        raise Full65Blocked(f"{horizon}/{asset}: non-finite development value")
    if (values[:, 13] <= 0).any() or (target_rv <= 0).any() or not np.allclose(np.exp(target), target_rv, rtol=1e-10, atol=1e-12):
        raise Full65Blocked(f"{horizon}/{asset}: RV/log-RV identity")
    train_declared = np.asarray([
        row["use_for_train"] == "1" and row["context_only"] == "0" and row["split"].strip().lower() == "train"
        for row in rows
    ])
    validation = np.asarray([
        row["use_for_validation"] == "1" and row["context_only"] == "0" and row["split"].strip().lower() in ("val", "validation")
        for row in rows
    ])
    if not train_declared.any() or not validation.any() or np.any(train_declared & validation):
        raise Full65Blocked(f"{horizon}/{asset}: invalid TRAIN/validation flags")
    val_pos = np.flatnonzero(validation)
    first_validation_origin = dates[val_pos[0]]
    train = train_declared & (ends < first_validation_origin)
    train_pos = np.flatnonzero(train)
    maturity_removed = int(train_declared.sum() - train.sum())
    if not train_pos.size:
        raise Full65Blocked(f"{horizon}/{asset}: no strictly mature TRAIN label")
    if train_pos[-1] >= val_pos[0]:
        raise Full65Blocked(f"{horizon}/{asset}: split chronology")
    if max(ends[train_pos]) >= first_validation_origin:
        raise Full65Blocked(f"{horizon}/{asset}: TRAIN label maturity violation")
    audit = {
        "path": str(path.relative_to(ROOT)),
        "file_sha256": _sha(path),
        "prefix_rows": len(rows),
        "train_rows_declared": int(train_declared.sum()),
        "train_rows_strictly_mature": int(train.sum()),
        "train_rows_removed_for_maturity": maturity_removed,
        "validation_rows": int(validation.sum()),
        "first_origin": str(dates[0]),
        "last_development_origin": str(dates[-1]),
        "first_validation_origin": str(first_validation_origin),
        "last_validation_origin": str(dates[val_pos[-1]]),
        "market": rows[0]["market"],
        "test_boundary_seen": True,
        "test_feature_converted": False,
        "test_target_converted": False,
    }
    item = DevelopmentRows(asset, rows[0]["market"], dates, starts, ends, values, target, target_rv, train, validation, audit)
    return item, audit


def _generic_equal_asset_weight_audit(asset_train_counts: Mapping[str, int], batch_size: int = 64) -> dict[str, Any]:
    count = len(asset_train_counts)
    if count <= 0 or any(int(value) <= 0 for value in asset_train_counts.values()):
        raise Full65Blocked("C0 equal-asset audit requires positive asset counts")
    weights = {
        asset: sum(min(batch_size, n - start) / (count * n) for start in range(0, n, batch_size))
        for asset, value in sorted(asset_train_counts.items()) for n in (int(value),)
    }
    target = 1.0 / count
    total = sum(weights.values())
    error = max([abs(value - target) for value in weights.values()] + [abs(total - 1.0)])
    if error > 1e-12:
        raise Full65Blocked(f"C0 equal-asset objective identity failed: {error}")
    return {
        "formula": f"mean_batch_loss * batch_n / ({count} * asset_train_n)",
        "asset_count": count,
        "per_asset_target_weight": target,
        "total_effective_weight": total,
        "max_weight_error": error,
        "pass": True,
    }


def _install_bounded_transformer_fit() -> None:
    """Keep the frozen optimizer contract while batching VAL_SELECT inference.

    The original adapters materialize all validation activations at once.  At
    65 assets this exceeds a 48 GB A40 although the training batches remain
    only 64.  Batching validation changes no examples, weights, loss, or epoch
    selection; it only avoids retaining every activation simultaneously.
    """
    import torch
    from publication_benchmark.framework import ITransformerAdapter, PatchTSTAdapter
    from publication_benchmark.framework import BenchmarkContractError
    from publication_benchmark.framework import (
        TARGET_CHANNEL, TransformerBatch, asset_indices,
        equal_asset_weight_audit, inverse_channel, raw_target_loss,
        transform_external,
    )

    def fit(adapter, train_rows, validation_rows, max_epochs: int = 30):
        if train_rows.split != "TRAIN" or validation_rows.split != "VAL_SELECT" or train_rows.target_log_rv is None or validation_rows.target_log_rv is None:
            raise BenchmarkContractError("transformer fit requires TRAIN and VAL_SELECT")
        if not adapter.statistics or set(asset_indices(train_rows)) != set(adapter.statistics):
            raise BenchmarkContractError("transformer requires canonical per-asset TRAIN statistics")
        audit = equal_asset_weight_audit(train_rows)
        if not audit["pass"]:
            raise BenchmarkContractError("equal-asset weight identity failed")
        torch.manual_seed(adapter.seed)
        optimizer = torch.optim.AdamW(adapter.model.parameters(), lr=0.001, weight_decay=0.0001)
        groups = asset_indices(train_rows)
        train_x = torch.as_tensor(transform_external(train_rows, adapter.statistics), dtype=torch.float32)
        select_x = torch.as_tensor(transform_external(validation_rows, adapter.statistics), dtype=torch.float32)
        best_state, best_value = None, float("inf")
        gradient_finite = True
        is_patch = isinstance(adapter, PatchTSTAdapter)
        for epoch in range(max_epochs):
            adapter.model.train()
            for ordinal, asset in enumerate(sorted(groups)):
                order = np.random.default_rng(adapter.seed + epoch * 1009 + ordinal).permutation(groups[asset])
                for start in range(0, len(order), 64):
                    current = order[start:start + 64]
                    xx = train_x[current].to(adapter.device)
                    output = adapter.model(xx) if is_patch else adapter.model(xx, None, None, None)
                    if isinstance(output, tuple):
                        output = output[0]
                    sub = TransformerBatch(
                        tuple(train_rows.keys[i] for i in current),
                        train_rows.x_history[current], "TRAIN",
                        np.asarray(train_rows.target_log_rv)[current],
                    )
                    loss = raw_target_loss(output[:, 0, TARGET_CHANNEL], sub, adapter.statistics)
                    loss = loss * (len(current) / (len(groups) * len(groups[asset])))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gradient_finite = gradient_finite and all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in adapter.model.parameters())
                    torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1.0)
                    optimizer.step()
            adapter.model.eval()
            raw_parts = []
            with torch.no_grad():
                for start in range(0, len(validation_rows.keys), 256):
                    stop = min(start + 256, len(validation_rows.keys))
                    xx = select_x[start:stop].to(adapter.device)
                    output = adapter.model(xx) if is_patch else adapter.model(xx, None, None, None)
                    if isinstance(output, tuple):
                        output = output[0]
                    raw = inverse_channel(
                        output[:, 0, TARGET_CHANNEL],
                        validation_rows.keys[start:stop], adapter.statistics,
                    )
                    raw_parts.append(raw.detach().cpu().reshape(-1))
            prediction = torch.cat(raw_parts)
            target = torch.as_tensor(np.asarray(validation_rows.target_log_rv), dtype=torch.float32)
            per_asset = [torch.mean((prediction[positions] - target[positions]) ** 2) for positions in asset_indices(validation_rows).values()]
            value = float(torch.stack(per_asset).mean())
            if value < best_value:
                best_value = value
                adapter.selected_epoch = epoch + 1
                best_state = {key: state.detach().cpu().clone() for key, state in adapter.model.state_dict().items()}
        if best_state is None:
            raise BenchmarkContractError("transformer fit produced no state")
        adapter.model.load_state_dict(best_state, strict=True)
        adapter.model.to(adapter.device).eval()
        adapter.last_fit_audit = {
            "gradient_finite": gradient_finite,
            "selected_epoch": adapter.selected_epoch,
            "parameter_finite": all(bool(torch.isfinite(parameter).all()) for parameter in adapter.model.parameters()),
            "validation_batch_size": 256,
            "validation_batching_only": True,
        }
        return adapter

    ITransformerAdapter.fit = fit
    PatchTSTAdapter.fit = fit


def build_context(horizon: str, smoke: bool = False):
    """Configure the frozen direct-H engine for the new support."""
    from internal.scripts import benchmark_refit as engine

    _install_bounded_transformer_fit()

    cfg = HORIZONS[horizon]
    paths = asset_paths(horizon)
    data, reads = {}, {}
    for asset, path in sorted(paths.items()):
        data[asset], reads[asset] = _read_prefix(horizon, asset, path)
    if smoke:
        preferred = ("AAPL", "CSI300", "CSI1000", "BTCUSDT")
        chosen = [asset for asset in preferred if asset in data]
        if len(chosen) < 4:
            chosen = sorted(data)[:4]
        paths = {asset: paths[asset] for asset in chosen}
        data = {asset: data[asset] for asset in chosen}
        reads = {asset: reads[asset] for asset in chosen}
    pilot_data = {}
    for asset, item in data.items():
        first_validation = int(np.flatnonzero(item.validation)[0])
        train_for_scaler = np.arange(len(item.values), dtype=np.int64) < first_validation
        pilot_data[asset] = engine.AssetData(
            item.asset, item.market, str(paths[asset]), item.dates,
            item.target_dates, item.values, item.target, item.target_rv,
            train_for_scaler, item.train, item.validation,
        )
    indices, support = {}, {}
    for asset, item in sorted(data.items()):
        positions = np.arange(len(item.target), dtype=np.int64)
        train = np.flatnonzero(item.train & (positions >= 21))
        validation = np.flatnonzero(item.validation & (positions >= 21))
        midpoint = len(validation) // 2
        if len(train) == 0 or midpoint == 0 or midpoint == len(validation):
            raise Full65Blocked(f"{horizon}/{asset}: insufficient TRAIN/VAL_SELECT/VAL_EVAL support")
        select, evaluate = validation[:midpoint], validation[midpoint:]
        if smoke:
            train, select, evaluate = train[-64:], select[:32], evaluate[:16]
        keys = [{"asset": asset, "forecast_date": str(item.target_dates[i]), "horizon": cfg["dataset"]} for i in evaluate]
        indices[asset] = (train, select, evaluate)
        support[asset] = {
            "asset": asset,
            "origin_count": len(keys),
            "first_target_date": keys[0]["forecast_date"],
            "last_target_date": keys[-1]["forecast_date"],
            "forecast_keys": keys,
            "support_sha256": _sha_obj(keys),
        }
    support_sha = _sha_obj(support)
    engine.HORIZON = cfg["dataset"]
    engine.DATASET = cfg["dataset"]
    engine.TARGET = cfg["target"]
    engine.ASSET_COUNT = len(data)
    engine.VAL_SELECT_COUNT = sum(len(value[1]) for value in indices.values())
    engine.VAL_EVAL_COUNT = sum(len(value[2]) for value in indices.values())
    engine.SUPPORT_SHA = support_sha
    engine.equal_asset_weight_audit = _generic_equal_asset_weight_audit
    context = engine.H5Context(paths, data, pilot_data, indices, support, support_sha)
    return engine, context, reads


def preflight() -> dict[str, Any]:
    horizon_rows, asset_sets = {}, {}
    for horizon in HORIZONS:
        engine, context, reads = build_context(horizon)
        asset_sets[horizon] = set(context.data)
        history = engine._history_origin_counts(context)
        markets: dict[str, int] = {}
        for item in context.data.values():
            markets[item.market] = markets.get(item.market, 0) + 1
        horizon_rows[horizon] = {
            "dataset": HORIZONS[horizon]["dataset"],
            "asset_count": len(context.data),
            "markets": markets,
            "train_origins": sum(len(value[0]) for value in context.indices.values()),
            "val_select_origins": sum(len(value[1]) for value in context.indices.values()),
            "val_eval_origins": sum(len(value[2]) for value in context.indices.values()),
            "support_sha256": context.support_sha,
            "history_eligibility": history,
            "assets": reads,
        }
    reference = asset_sets["H1"]
    if any(values != reference for values in asset_sets.values()):
        raise Full65Blocked("asset universe differs across horizons")
    if len(reference) != ASSET_COUNT:
        raise Full65Blocked("65-asset identity failed")
    result = {
        "experiment_id": "PAPER-C-65-ASSET-FULL-REFIT-0",
        "status": "PREFLIGHT_PASS",
        "asset_count": ASSET_COUNT,
        "horizons": horizon_rows,
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "training_topology": "horizon-private; seed-private for stochastic models; deterministic models once at seed2026",
        "test_policy": {
            "test_boundary_used_only_to_stop_reading": True,
            "test_feature_converted": False,
            "test_target_converted": False,
            "test_metric_computed": False,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _atomic_json(OUT / "preflight.json", result)
    compact = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "asset_count": ASSET_COUNT,
        "horizons": {
            horizon: {key: value for key, value in record.items() if key != "assets"}
            for horizon, record in horizon_rows.items()
        },
        "assets": sorted(reference),
        "preflight_sha256": _sha(OUT / "preflight.json"),
    }
    _atomic_json(OUT / "support_manifest.json", compact)
    return compact


def run_model(horizon: str, seed: int, model: str, smoke: bool = False) -> dict[str, Any]:
    if seed not in SEEDS or model not in MODELS:
        raise Full65Blocked("unknown seed or model")
    if model in DETERMINISTIC and seed != 2026:
        raise Full65Blocked("deterministic models run only once at seed2026")
    if not (OUT / "protocol_frozen.json").is_file() or not (OUT / "preflight.json").is_file():
        raise Full65Blocked("protocol and preflight must be frozen before fitting")
    engine, context, _ = build_context(horizon, smoke=smoke)
    engine.SEED = int(seed)
    root = OUT / ("smoke" if smoke else "development") / horizon / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "started.json"
    if not marker.exists():
        _atomic_json(marker, {
            "experiment_id": "PAPER-C-65-ASSET-FULL-REFIT-0",
            "horizon": horizon,
            "dataset": HORIZONS[horizon]["dataset"],
            "seed": seed,
            "model": model,
            "support_sha256": context.support_sha,
            "smoke": smoke,
            "test_metric_computed": False,
        })
    result = engine._run_model(context, root, model)
    _atomic_json(root / model / "full65_identity.json", {
        "horizon": horizon,
        "dataset": HORIZONS[horizon]["dataset"],
        "seed": seed,
        "model": model,
        "asset_count": len(context.data),
        "support_sha256": context.support_sha,
        "smoke": smoke,
        "status": result.get("status"),
        "test_accessed": False,
    })
    return result


def freeze_protocol(source: Path) -> dict[str, Any]:
    value = json.loads(source.read_text(encoding="utf-8"))
    if value.get("package_id") != "PAPER-C-65-ASSET-FULL-REFIT-0" or value.get("status") != "TRAIN_VAL_PROTOCOL_FROZEN":
        raise Full65Blocked("full-refit protocol identity/status mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "protocol_frozen.json"
    if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != value:
        raise Full65Blocked("refuse to change a frozen protocol")
    if not destination.exists():
        _atomic_json(destination, value)
    return {"status": "PROTOCOL_FROZEN", "path": str(destination.relative_to(ROOT)), "sha256": _sha(destination)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="65-asset isolated TRAIN/VAL full-refit runner")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    freeze = sub.add_parser("freeze-protocol")
    freeze.add_argument("--source", type=Path, required=True)
    run = sub.add_parser("run-model")
    run.add_argument("--horizon", choices=tuple(HORIZONS), required=True)
    run.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "preflight":
        value = preflight()
    elif args.command == "freeze-protocol":
        value = freeze_protocol(args.source)
    else:
        value = run_model(args.horizon, args.seed, args.model, args.smoke)
    print(json.dumps(value, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

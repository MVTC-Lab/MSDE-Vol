"""Isolated full-split support planning and checkpoint-flow integration.

The CLI reads CSV metadata only. It cannot fit a financial model. Concrete
model/data adapters must reuse the project's registered production interfaces.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence


SPLITS = {"TRAIN": "use_for_train", "VAL": "use_for_validation", "TEST": "use_for_test"}
PRIMARY = ("log_mse", "qlike", "log_mae", "log_rmse")
HORIZONS = {"H1": 1, "H5_POINT": 5, "H22_POINT": 22}
MARKETS = {"us_equity_volare": "US40", "china_index": "China20", "binance_spot": "Crypto5"}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def day(value: str) -> str:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()


@dataclass(frozen=True)
class RowKey:
    asset: str
    origin: str
    target_date: str
    row_index: int


@dataclass(frozen=True)
class AssetSupport:
    asset: str
    market: str
    horizon: str
    path: str
    source_sha256: str
    source_rows: int
    declared: Mapping[str, tuple[RowKey, ...]]
    usable: Mapping[str, tuple[RowKey, ...]]


def read_support(path: Path, horizon: str, window: int = 96) -> AssetSupport:
    """Interpret original flags, never converting feature or target numbers."""
    if horizon not in HORIZONS or window < 1:
        raise ValueError("invalid horizon/window")
    required = {"symbol", "market", "horizon", "date", "target_start_date", "target_end_date",
                "split", "context_only", *SPLITS.values()}
    declared = {s: [] for s in SPLITS}
    usable = {s: [] for s in SPLITS}
    identity = None
    previous = None
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"metadata schema: {path}")
        for i, row in enumerate(reader):
            count += 1
            current = (row["symbol"], row["market"], int(row["horizon"]))
            identity = identity or current
            if current != identity or current[2] != HORIZONS[horizon]:
                raise ValueError(f"identity: {path}:{i}")
            origin, target = day(row["date"]), day(row["target_end_date"])
            if previous is not None and origin <= previous:
                raise ValueError(f"non-increasing origins: {path}:{i}")
            previous = origin
            if day(row["target_start_date"]) != target or target <= origin:
                raise ValueError(f"non-POINT target: {path}:{i}")
            flag_values = [row[c] for c in SPLITS.values()]
            if any(v not in ("0", "1") for v in [*flag_values, row["context_only"]]):
                raise ValueError(f"non-binary flags: {path}:{i}")
            active = [s for s, c in SPLITS.items() if row[c] == "1"]
            if len(active) > 1:
                raise ValueError(f"overlapping roles: {path}:{i}")
            if row["context_only"] == "1" or row["split"].lower() == "embargo":
                continue
            if not active:
                continue
            role = active[0]
            expected = {"TRAIN": ("train",), "VAL": ("val", "validation"), "TEST": ("test",)}[role]
            if row["split"].strip().lower() not in expected:
                raise ValueError(f"role mismatch: {path}:{i}")
            key = RowKey(current[0], origin, target, i)
            declared[role].append(key)
            if i >= window - 1:
                usable[role].append(key)
    if identity is None or any(not usable[s] for s in SPLITS):
        raise ValueError(f"empty full partition: {path}")
    if any(usable[a][-1].origin >= usable[b][0].origin for a, b in [("TRAIN", "VAL"), ("VAL", "TEST")]):
        raise ValueError(f"split chronology: {path}")
    # Issue is after observing current-day inputs, including current_log_rv.
    # A target dated on that observation date is already observed at daily precision.
    if max(k.target_date for k in usable["TRAIN"]) > usable["VAL"][0].origin:
        raise ValueError(f"TRAIN targets unavailable at own VAL start: {path}")
    if max(k.target_date for k in usable["VAL"]) > usable["TEST"][0].origin:
        raise ValueError(f"VAL targets unavailable at own TEST start: {path}")
    if usable["TEST"] != declared["TEST"]:
        raise ValueError(f"window would remove original TEST keys: {path}")
    return AssetSupport(identity[0], identity[1], horizon, str(path), file_sha(path), count,
                        {s: tuple(v) for s, v in declared.items()},
                        {s: tuple(v) for s, v in usable.items()})


def plan_horizon(supports: Sequence[AssetSupport], expected_assets: int = 65) -> dict:
    """Derive calendar cohorts without changing original split membership."""
    if len(supports) != expected_assets or len({x.asset for x in supports}) != expected_assets:
        raise ValueError("asset count/identity")
    if len({x.horizon for x in supports}) != 1:
        raise ValueError("mixed horizons")
    calendars = defaultdict(list)
    for x in supports:
        calendars[x.usable["VAL"][0].origin, x.usable["TEST"][0].origin].append(x)
    cohorts = []
    covered_train = defaultdict(set)
    covered_val, covered_test = set(), set()
    for (val_start, test_start), owners in sorted(calendars.items()):
        train_pool = {x.asset: [k.row_index for k in x.usable["TRAIN"] if k.target_date <= val_start]
                      for x in supports}
        train_pool = {a: rows for a, rows in train_pool.items() if rows}
        validation = {x.asset: [k.row_index for k in x.usable["VAL"]] for x in owners}
        test = {x.asset: [k.row_index for k in x.usable["TEST"]] for x in owners}
        for x in owners:
            if train_pool.get(x.asset) != [k.row_index for k in x.usable["TRAIN"]]:
                raise ValueError("owner full TRAIN not covered")
            covered_val.update((x.asset, k.row_index) for k in x.usable["VAL"])
            covered_test.update((x.asset, k.row_index) for k in x.usable["TEST"])
        for a, rows in train_pool.items():
            covered_train[a].update(rows)
        cohorts.append({"cohort_id": digest([val_start, test_start])[:12],
                        "training_available_through": val_start,
                        "first_test_origin": test_start, "evaluation_assets": sorted(validation),
                        "TRAIN_indices": train_pool, "VAL_indices": validation, "TEST_indices": test,
                        "counts": {"TRAIN": sum(map(len, train_pool.values())),
                                   "VAL": sum(map(len, validation.values())),
                                   "TEST": sum(map(len, test.values()))}})
    for x in supports:
        if covered_train[x.asset] != {k.row_index for k in x.usable["TRAIN"]}:
            raise ValueError("full TRAIN union coverage")
    if len(covered_val) != sum(len(x.usable["VAL"]) for x in supports):
        raise ValueError("full VAL coverage")
    if len(covered_test) != sum(len(x.declared["TEST"]) for x in supports):
        raise ValueError("original TEST coverage")
    return {"horizon": supports[0].horizon,
            "market_counts": dict(Counter(MARKETS.get(x.market, x.market) for x in supports)),
            "unique_full_counts": {s: sum(len(x.usable[s]) for x in supports) for s in SPLITS},
            "declared_counts": {s: sum(len(x.declared[s]) for x in supports) for s in SPLITS},
            "cohorts": cohorts,
            "sources": [{"asset": x.asset, "market": x.market, "path": x.path,
                         "sha256": x.source_sha256, "source_rows": x.source_rows,
                         "counts": {s: len(x.usable[s]) for s in SPLITS},
                         "excluded_for_history": {s: len(x.declared[s])-len(x.usable[s]) for s in SPLITS},
                         "key_hashes": {s: digest([[k.origin, k.target_date] for k in x.usable[s]]) for s in SPLITS}}
                        for x in sorted(supports, key=lambda x: x.asset)]}


@dataclass(frozen=True)
class Sample:
    key: RowKey
    role: str
    inputs: Mapping[str, Any]
    target: float


class EpochAdapter(Protocol):
    """State bytes must include deterministic preprocessing and whole-pipeline state."""
    def initialize(self, train: Sequence[Sample]) -> None: ...
    def fit_epoch(self, train: Sequence[Sample]) -> None: ...
    def predict(self, inputs: Sequence[Mapping[str, Any]]) -> Sequence[float]: ...
    def export_state(self) -> bytes: ...
    def restore_state(self, state: bytes) -> None: ...


def macro_metrics(rows: Sequence[Sample], predictions: Sequence[float], metrics: Callable) -> dict:
    predictions = list(predictions)
    if len(rows) != len(predictions) or any(not math.isfinite(float(p)) for p in predictions):
        raise ValueError("missing/nonfinite predictions")
    assets = sorted({r.key.asset for r in rows})
    cells = {a: metrics([float(p) for r, p in zip(rows, predictions) if r.key.asset == a],
                        [r.target for r in rows if r.key.asset == a]) for a in assets}
    if any(any(not math.isfinite(float(v[m])) for m in PRIMARY) for v in cells.values()):
        raise ValueError("nonfinite metrics")
    return {"overall": {m: sum(float(v[m]) for v in cells.values()) / len(cells) for m in PRIMARY},
            "assets": cells}


def _check_rows(rows: Sequence[Sample], role: str) -> None:
    if not rows or len({r.key for r in rows}) != len(rows):
        raise ValueError(f"empty/duplicate {role}")
    forbidden = {"target", "target_rv", "target_start_date", "target_end_date", "target_date"}
    for r in rows:
        if r.role != role or r.key.target_date <= r.key.origin or not math.isfinite(r.target):
            raise ValueError(f"invalid {role} row")
        if forbidden.intersection(r.inputs):
            raise ValueError("target metadata in model inputs")


def run_checkpoint_flow(adapter: EpochAdapter, train: Sequence[Sample], validation: Sequence[Sample],
                        test_loader: Callable[[], Sequence[Sample]], metrics: Callable,
                        *, first_test_origin: str, expected_test_keys: Sequence[RowKey],
                        max_epochs: int, patience: int, checkpoint_path: Path | None = None) -> dict:
    """Full TRAIN per epoch, whole VAL selection, restore once, full TEST once.

    No financial adapter is registered or executed by this module. Metrics must
    use the existing canonical_metrics(prediction, target) production authority.
    """
    if max_epochs < 1 or patience < 1:
        raise ValueError("invalid update budget")
    expected_test_keys = tuple(expected_test_keys)
    if not expected_test_keys or len(set(expected_test_keys)) != len(expected_test_keys):
        raise ValueError("empty/duplicate planned TEST keys")
    if checkpoint_path is not None and checkpoint_path.exists():
        raise FileExistsError("refuse to replace an existing checkpoint")
    _check_rows(train, "TRAIN"); _check_rows(validation, "VAL")
    if {r.key for r in train}.intersection(r.key for r in validation):
        raise ValueError("TRAIN/VAL overlap")
    if max(r.key.target_date for r in train) > min(r.key.origin for r in validation):
        raise ValueError("training data unavailable at VAL start")
    if max(r.key.target_date for r in validation) > first_test_origin:
        raise ValueError("validation data unavailable at TEST start")
    adapter.initialize(train)
    history, best_state, best_metrics = [], None, None
    best_score, best_epoch, stale = float("inf"), 0, 0
    for epoch in range(1, max_epochs + 1):
        adapter.fit_epoch(train)
        before_validation = adapter.export_state()
        scores = macro_metrics(validation, adapter.predict([r.inputs for r in validation]), metrics)
        if adapter.export_state() != before_validation:
            raise ValueError("validation prediction changed model state")
        score = scores["overall"]["log_mse"]
        history.append({"epoch": epoch, **scores["overall"]})
        if score < best_score:
            best_state = adapter.export_state()
            if not isinstance(best_state, bytes):
                raise TypeError("checkpoint must be immutable bytes")
            best_score, best_epoch, best_metrics, stale = score, epoch, scores, 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise ValueError("no valid checkpoint")
    adapter.restore_state(best_state)
    if adapter.export_state() != best_state:
        raise ValueError("checkpoint restore mismatch")
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("xb") as f:
            f.write(best_state)
    test = test_loader()
    _check_rows(test, "TEST")
    if tuple(r.key for r in test) != expected_test_keys:
        raise ValueError("TEST keys differ from complete planned support")
    if min(r.key.origin for r in test) != first_test_origin:
        raise ValueError("unexpected TEST start")
    if {r.key for r in test}.intersection(r.key for r in [*train, *validation]):
        raise ValueError("TEST overlap")
    predictions = list(adapter.predict([r.inputs for r in test]))
    test_metrics = macro_metrics(test, predictions, metrics)
    if adapter.export_state() != best_state:
        raise ValueError("prediction changed selected checkpoint state")
    return {"selected_epoch": best_epoch, "trained_epochs": len(history), "history": history,
            "VAL": best_metrics, "TEST": test_metrics,
            "counts": {"TRAIN": len(train), "VAL": len(validation), "TEST": len(test)},
            "checkpoint_sha256": hashlib.sha256(best_state).hexdigest(),
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "predictions": [{"asset": r.key.asset, "origin": r.key.origin,
                             "target_date": r.key.target_date, "row_index": r.key.row_index,
                             "target": r.target, "prediction": float(p)} for r, p in zip(test, predictions)],
            "refit_after_selection": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("refuse to replace an existing support plan")
    result = {"status": "METADATA_SUPPORT_AND_GENERIC_FLOW_ONLY", "window": 96,
              "financial_fits": 0, "financial_predictions": 0,
              "numeric_feature_or_target_conversion": False,
              "availability": "daily issue after observing current-day inputs; target_date <= issue_date",
              "HC_adapter_ready": False, "financial_execution_ready": False, "horizons": {}}
    for h in HORIZONS:
        paths = sorted((args.data_root / h).rglob(f"*_{h}.csv"))
        supports = [read_support(p, h) for p in paths]
        result["horizons"][h] = plan_horizon(supports)
    if any(v["market_counts"] != {"US40": 40, "China20": 20, "Crypto5": 5}
           for v in result["horizons"].values()):
        raise ValueError("unexpected market composition")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({h: {"counts": v["unique_full_counts"], "calendar_cohorts": len(v["cohorts"])}
                      for h, v in result["horizons"].items()}))


if __name__ == "__main__":
    main()

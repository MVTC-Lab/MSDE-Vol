import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime, timezone
import json
import os
import shlex
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from baselines import LogHAR, Persistence, QLIKEHAR
from internal.data_provider.data_loader import FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS
from internal.utils.finance_metrics import (
    FINANCE_METRIC_ORDER,
    build_metrics_record,
    build_prediction_report,
    finance_metric,
    finance_result_summary,
    log_rv_to_rv,
)
from internal.utils.finance_result_registry import register_finance_result


BASELINE_REGISTRY = {
    "persistence": Persistence,
    "log_har": LogHAR,
    "qlike_har": QLIKEHAR,
}


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _load_reference(reference_result_dir):
    dates = pd.read_csv(os.path.join(reference_result_dir, "target_dates.csv"))["target_date"].astype(str).to_numpy()
    true_log_rv = np.load(os.path.join(reference_result_dir, "true_log_rv.npy")).reshape(-1)
    true_rv = np.load(os.path.join(reference_result_dir, "true_rv.npy")).reshape(-1)
    return dates, true_log_rv, true_rv

def _binary_mask(raw, column):
    values = pd.to_numeric(raw[column], errors="coerce")
    if values.isna().any() or not values.isin((0, 1)).all():
        raise ValueError(f"{column} must contain only finite 0/1 values")
    return values.eq(1).to_numpy()


def _prepare_dv09_data(raw, args, model):
    model_columns = tuple(model.required_columns)
    if args.target in model_columns or "target_rv" in model_columns:
        raise ValueError("baseline model inputs cannot include target or target_rv")
    required = {
        "date",
        "target_start_date",
        "target_rv",
        "split",
        "use_for_train",
        "use_for_validation",
        "use_for_test",
        "context_only",
        args.target,
        *model_columns,
        *FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS,
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"missing DV09 columns: {missing}")

    observed_dates = pd.to_datetime(raw["date"], errors="raise")
    if not observed_dates.is_monotonic_increasing or observed_dates.duplicated().any():
        raise ValueError("observed dates must be strictly increasing with no duplicates")

    train_candidates = _binary_mask(raw, "use_for_train")
    validation_candidates = _binary_mask(raw, "use_for_validation")
    test_candidates = _binary_mask(raw, "use_for_test")
    context_only = _binary_mask(raw, "context_only")
    candidate_count = (
        train_candidates.astype(np.int8)
        + validation_candidates.astype(np.int8)
        + test_candidates.astype(np.int8)
    )
    if (candidate_count > 1).any():
        raise ValueError("DV09 use_for_* flags must be mutually exclusive")

    split = raw["split"].astype(str).str.strip().str.lower()
    embargo = split.eq("embargo").to_numpy()
    eligible = ~(context_only | embargo)
    train_mask = train_candidates & eligible
    validation_mask = validation_candidates & eligible
    test_mask = test_candidates & eligible
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("DV09 train, validation, and test target sets must all be non-empty")

    eligible_candidates = (candidate_count == 1) & eligible
    expected_splits = (
        (train_mask & split.eq("train").to_numpy())
        | (validation_mask & split.isin(("val", "validation")).to_numpy())
        | (test_mask & split.eq("test").to_numpy())
    )
    if not expected_splits[eligible_candidates].all():
        raise ValueError("DV09 use_for_* flags do not agree with split")

    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    test_indices = np.flatnonzero(test_mask)
    scored_indices = np.concatenate([train_indices, validation_indices, test_indices])

    core_columns = [*model_columns, args.target, "target_rv"]
    core_values = raw.iloc[scored_indices][core_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(core_values).all():
        raise ValueError("DV09 baseline inputs or targets contain NaN or infinity")

    scored_true_log = raw.iloc[scored_indices][args.target].to_numpy(dtype=np.float64)
    scored_true_rv = raw.iloc[scored_indices]["target_rv"].to_numpy(dtype=np.float64)
    if (scored_true_rv <= 0).any():
        raise ValueError("DV09 target_rv must be strictly positive")
    restored_true_rv = log_rv_to_rv(scored_true_log)
    if not np.allclose(scored_true_rv, restored_true_rv, rtol=1e-10, atol=1e-12):
        raise ValueError("DV09 target_rv does not match exp(target)")

    target_dates = pd.to_datetime(
        raw.iloc[test_indices]["target_start_date"], errors="raise"
    )
    if not target_dates.is_monotonic_increasing or target_dates.duplicated().any():
        raise ValueError("test target_start_date must be strictly increasing with no duplicates")
    dates = target_dates.dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    true_log_rv = raw.iloc[test_indices][args.target].to_numpy(dtype=np.float64)
    csv_true_rv = raw.iloc[test_indices]["target_rv"].to_numpy(dtype=np.float64)
    true_rv = log_rv_to_rv(true_log_rv)

    evaluation_metadata = raw.iloc[test_indices][
        FINANCE_HORIZON_EVALUATION_METADATA_COLUMNS
    ].reset_index(drop=True)
    split_summary = {
        "protocol": "DV09_CSV_use_for_flags",
        "train_candidate_count": int(train_candidates.sum()),
        "validation_candidate_count": int(validation_candidates.sum()),
        "test_candidate_count": int(test_candidates.sum()),
        "train_count": int(train_indices.size),
        "validation_count": int(validation_indices.size),
        "test_count": int(test_indices.size),
        "embargo_filtered_count": int((embargo & (candidate_count == 1)).sum()),
        "context_only_filtered_count": int(
            (context_only & ~embargo & (candidate_count == 1)).sum()
        ),
    }
    return {
        "dates": dates,
        "true_log_rv": true_log_rv,
        "true_rv": true_rv,
        "csv_target_rv_max_abs_diff": float(np.max(np.abs(csv_true_rv - true_rv))),
        "evaluation_metadata": evaluation_metadata,
        "split_summary": split_summary,
        "train_indices": train_indices,
        "validation_indices": validation_indices,
        "test_indices": test_indices,
    }



def _write_results(result_directory, config, dates, pred_log_rv, true_log_rv, true_rv,
                   evaluation_metadata=None):
    pred_log_rv = np.asarray(pred_log_rv, dtype=np.float64).reshape(-1, 1, 1)
    true_log_rv = np.asarray(true_log_rv, dtype=np.float64).reshape(-1, 1, 1)
    pred_rv = log_rv_to_rv(pred_log_rv)
    true_rv = np.asarray(true_rv, dtype=np.float64).reshape(-1, 1, 1)
    np.testing.assert_array_equal(true_rv, log_rv_to_rv(true_log_rv))

    metadata = {
        "asset": config["asset"],
        "market": config["market"],
        "model": config["model"],
        "horizon": config["pred_len"],
        "seed": config["seed"],
    }
    metrics = finance_metric(pred_log_rv, true_log_rv, target_is_log=True)
    quality = finance_result_summary(pred_log_rv, true_log_rv, pred_rv, true_rv)
    enriched_metrics = {**metrics, **quality}
    report = build_prediction_report(
        dates.reshape(-1, 1),
        pred_log_rv,
        true_log_rv,
        target_is_log=True,
        metadata=metadata,
        split="test",
        evaluation_metadata=evaluation_metadata,
    )
    np.testing.assert_array_equal(report["true_rv"].to_numpy(), true_rv.reshape(-1))

    with open(os.path.join(result_directory, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(result_directory, "metrics.json"), "w") as f:
        json.dump(enriched_metrics, f, indent=2)

    metrics_record = build_metrics_record(metadata, metrics, quality["sample_count"], os.path.abspath(result_directory))
    with open(os.path.join(result_directory, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_record))
        writer.writeheader()
        writer.writerow(metrics_record)
    report.to_csv(os.path.join(result_directory, "predictions.csv"), index=False)

    np.save(os.path.join(result_directory, "pred_log_rv.npy"), pred_log_rv)
    np.save(os.path.join(result_directory, "pred.npy"), pred_log_rv)
    np.save(os.path.join(result_directory, "true_log_rv.npy"), true_log_rv)
    np.save(os.path.join(result_directory, "true.npy"), true_log_rv)
    np.save(os.path.join(result_directory, "pred_rv.npy"), pred_rv)
    np.save(os.path.join(result_directory, "true_rv.npy"), true_rv)

    with open(os.path.join(result_directory, "target_dates.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", "horizon", "target_date"])
        for sample_index, target_date in enumerate(dates):
            writer.writerow([sample_index, 1, target_date])
    with open(os.path.join(result_directory, "run_command.txt"), "w") as f:
        f.write(config["run_command"] + "\n")

def _run_dv09_baseline(args):
    raw = pd.read_csv(args.data_path)
    model = BASELINE_REGISTRY[args.baseline]()
    prepared = _prepare_dv09_data(raw, args, model)

    model.fit(raw, prepared["train_indices"], target_column=args.target)
    pred_log_rv = np.asarray(
        model.predict(raw, prepared["test_indices"]), dtype=np.float64
    ).reshape(-1)
    if pred_log_rv.size != prepared["test_indices"].size:
        raise ValueError("baseline prediction count does not match the DV09 test count")
    if not np.isfinite(pred_log_rv).all():
        raise ValueError("baseline predictions contain NaN or infinity")

    diagnostics = model.diagnostics()
    model_name = model.model_name
    setting_model = model_name.replace("-", "")
    setting = (
        f"{args.asset}_{setting_model}_H{args.horizon}_"
        f"DV{args.data_version}_SD{args.seed}_BASELINE"
    )
    result_directory = os.path.abspath(os.path.join(args.results_path, setting))
    os.makedirs(result_directory, exist_ok=False)
    run_command = shlex.join([sys.executable, *sys.argv])
    config = {
        "run_id": setting,
        "status": "VALID_SUCCESS",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data_version": str(args.data_version),
        "run_type": "BASELINE",
        "asset": args.asset,
        "market": args.market,
        "model": model_name,
        "baseline": args.baseline,
        "deterministic": bool(model.deterministic),
        "horizon": args.horizon,
        "seed": args.seed,
        "data_path": os.path.abspath(args.data_path),
        "target": args.target,
        "target_rv_column": "target_rv",
        "target_definition": "next-period natural logarithm of realized variance, log(RV)",
        "prediction_input_columns": list(model.required_columns),
        "prediction_target_column": args.target,
        "prediction_date_column": "target_start_date",
        "csv_target_rv_max_abs_diff": prepared["csv_target_rv_max_abs_diff"],
        "split": prepared["split_summary"],
        "seq_len": model.lookback,
        "label_len": "",
        "pred_len": args.horizon,
        "enc_in": len(model.required_columns),
        "d_model": "",
        "n_heads": "",
        "batch_size": "",
        "learning_rate": "",
        "train_epochs": "",
        "patience": "",
        "best_epoch": "",
        "best_val_loss": "",
        "results_path": os.path.abspath(args.results_path),
        "setting": setting,
        "run_command": run_command,
        "saved_array_scale": {
            "pred.npy": "natural log of realized variance, log(RV)",
            "true.npy": "natural log of realized variance, log(RV)",
            "pred_log_rv.npy": "natural log of realized variance, log(RV)",
            "true_log_rv.npy": "natural log of realized variance, log(RV)",
            "pred_rv.npy": "realized variance, RV",
            "true_rv.npy": "realized variance, RV",
        },
        **diagnostics,
    }

    console_path = os.path.join(result_directory, "console.log")
    with open(console_path, "w") as console_log:
        with redirect_stdout(TeeStream(sys.stdout, console_log)), redirect_stderr(
            TeeStream(sys.stderr, console_log)
        ):
            split = prepared["split_summary"]
            print(
                f"model={model_name} deterministic={model.deterministic} "
                f"data_version={args.data_version}"
            )
            print(
                f"split train_count={split['train_count']} "
                f"validation_count={split['validation_count']} "
                f"test_count={split['test_count']} "
                f"embargo_filtered_count={split['embargo_filtered_count']} "
                f"context_only_filtered_count={split['context_only_filtered_count']}"
            )
            print(
                f"alignment=true_log_rv={args.target} "
                "true_rv=exp(target) date=target_start_date"
            )
            if diagnostics:
                print(json.dumps(diagnostics, indent=2))
            _write_results(
                result_directory,
                config,
                prepared["dates"],
                pred_log_rv,
                prepared["true_log_rv"],
                prepared["true_rv"],
                evaluation_metadata=prepared["evaluation_metadata"],
            )
            summary_path, _ = register_finance_result(result_directory)
            print(f"registered finance summary: {summary_path}")
            print(f"result_directory={result_directory}")
    return result_directory



def run(args):
    if args.horizon != 1:
        raise ValueError("The first baseline version supports horizon=1 only")
    data_version = str(getattr(args, "data_version", "legacy_pre09"))
    if data_version == "09":
        return _run_dv09_baseline(args)
    if data_version != "legacy_pre09":
        raise ValueError(f"unsupported data version: {data_version}")
    if not getattr(args, "reference_result_dir", None):
        raise ValueError("legacy_pre09 runs require --reference-result-dir")
    raw = pd.read_csv(args.data_path)
    required = {"date", args.target}
    if not required.issubset(raw.columns):
        raise ValueError(f"missing required columns: {sorted(required - set(raw.columns))}")
    dates = pd.to_datetime(raw["date"], errors="raise")
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError("dates must be strictly increasing with no duplicates")
    log_rv = raw[args.target].to_numpy(dtype=np.float64)
    if not np.isfinite(log_rv).all():
        raise ValueError("target contains NaN or infinity")

    total = len(raw)
    num_train = int(total * 0.7)
    num_test = int(total * 0.2)
    num_val = total - num_train - num_test
    test_start = total - num_test
    test_indices = np.arange(test_start, total, dtype=np.int64)
    if num_train <= LogHAR.minimum_history or num_val <= 0 or num_test <= 0:
        raise ValueError("dataset is too short for the approved 70/10/20 baseline protocol")

    reference_dates, reference_true_log, reference_true_rv = _load_reference(args.reference_result_dir)
    derived_dates = dates.iloc[test_indices].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    if not np.array_equal(derived_dates, reference_dates):
        raise ValueError("derived test dates do not exactly match TimeBridge target_dates.csv")
    if not np.allclose(log_rv[test_indices], reference_true_log, rtol=0.0, atol=1e-6):
        raise ValueError("raw test target does not match TimeBridge true_log_rv")

    if args.baseline == "persistence":
        model = Persistence()
        pred_log_rv = model.predict(log_rv, test_indices)
        diagnostics = {
            "train_sample_count": 0,
            "max_train_target_index": "",
        }
        lookback = 1
    else:
        model = BASELINE_REGISTRY[args.baseline]()
        train_indices = np.arange(LogHAR.minimum_history, num_train, dtype=np.int64)
        model.fit(log_rv, train_indices)
        if model.train_sample_count != num_train - LogHAR.minimum_history:
            raise ValueError("Log-HAR training sample count is invalid")
        if model.max_train_target_index != num_train - 1:
            raise ValueError("Log-HAR training boundary is invalid")
        pred_log_rv = model.predict(log_rv, test_indices)
        diagnostics = model.diagnostics()
        lookback = 22

    model_name = model.model_name
    setting = f"{args.asset}_{model_name.replace('-', '')}_H1_SD{args.seed}"
    result_directory = os.path.abspath(os.path.join(args.results_path, setting))
    os.makedirs(result_directory, exist_ok=False)
    run_command = shlex.join([sys.executable, *sys.argv])
    config = {
        "run_id": setting,
        "status": "VALID_SUCCESS",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "asset": args.asset,
        "market": args.market,
        "model": model_name,
        "baseline": args.baseline,
        "deterministic": True,
        "horizon": 1,
        "seed": args.seed,
        "data_path": os.path.abspath(args.data_path),
        "target": args.target,
        "target_definition": "same-day natural logarithm of realized variance, log(RV)",
        "split": {
            "train": [0, num_train - 1],
            "validation": [num_train, test_start - 1],
            "test": [test_start, total - 1],
        },
        "reference_result_dir": os.path.abspath(args.reference_result_dir),
        "seq_len": lookback,
        "label_len": "",
        "pred_len": 1,
        "enc_in": 1,
        "d_model": "",
        "n_heads": "",
        "batch_size": "",
        "learning_rate": "",
        "train_epochs": "",
        "patience": "",
        "best_epoch": "",
        "best_val_loss": "",
        "results_path": os.path.abspath(args.results_path),
        "setting": setting,
        "run_command": run_command,
        **diagnostics,
    }

    console_path = os.path.join(result_directory, "console.log")
    with open(console_path, "w") as console_log:
        with redirect_stdout(TeeStream(sys.stdout, console_log)), redirect_stderr(TeeStream(sys.stderr, console_log)):
            print(f"model={model_name} deterministic=True")
            print(
                f"split train=0:{num_train - 1} "
                f"validation={num_train}:{test_start - 1} "
                f"test={test_start}:{total - 1}"
            )
            if args.baseline in ("log_har", "qlike_har"):
                print(json.dumps(diagnostics, indent=2))
            _write_results(
                result_directory,
                config,
                reference_dates,
                pred_log_rv,
                reference_true_log,
                reference_true_rv,
            )
            summary_path, _ = register_finance_result(result_directory)
            print(f"registered finance summary: {summary_path}")
            print(f"result_directory={result_directory}")
    return result_directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a deterministic financial baseline")
    parser.add_argument("--baseline", required=True, choices=tuple(BASELINE_REGISTRY))
    parser.add_argument("--asset", required=True)
    parser.add_argument("--market", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--target", default="target")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-version", default="legacy_pre09", choices=("legacy_pre09", "09"))
    parser.add_argument("--reference-result-dir")
    parser.add_argument("--results-path", default="results")
    run(parser.parse_args())

import csv
from datetime import datetime, timezone
import json
import os
import re
import tempfile

import numpy as np
import pandas as pd


SUMMARY_FIELDS = [
    "run_id",
    "status",
    "timestamp",
    "data_version",
    "run_type",
    "asset",
    "market",
    "model",
    "horizon",
    "seed",
    "seq_len",
    "label_len",
    "pred_len",
    "enc_in",
    "d_model",
    "n_heads",
    "batch_size",
    "learning_rate",
    "train_epochs",
    "patience",
    "best_epoch",
    "best_val_loss",
    "log_rv_mse",
    "log_rv_rmse",
    "log_rv_mae",
    "rv_mse",
    "rv_rmse",
    "rv_mae",
    "qlike_rv",
    "sample_count",
    "setting",
    "result_directory",
]


def infer_run_type(config):
    explicit = str(config.get("run_type", "")).strip().upper()
    if explicit in {"SMOKE", "FORMAL", "BASELINE"}:
        return explicit

    model = str(config.get("model", "")).strip().upper().replace("_", "-")
    if config.get("baseline") or model in {"PERSISTENCE", "LOG-HAR", "LOGHAR"}:
        return "BASELINE"

    descriptor = f'{config.get("model_id", "")} {config.get("des", "")}'.upper()
    if "SMOKE" in descriptor:
        return "SMOKE"
    if "FORMAL" in descriptor:
        return "FORMAL"
    return ""

TRAINING_HISTORY_FIELDS = ["epoch", "train_loss", "val_loss", "learning_rate", "is_best_epoch"]


def validate_finance_result_directory(result_directory):
    result_directory = os.path.abspath(result_directory)
    with open(os.path.join(result_directory, "metrics.json")) as f:
        metrics = json.load(f)

    report = pd.read_csv(os.path.join(result_directory, "predictions.csv"))
    pred_log = np.load(os.path.join(result_directory, "pred_log_rv.npy")).reshape(-1)
    true_log = np.load(os.path.join(result_directory, "true_log_rv.npy")).reshape(-1)
    pred_rv = np.load(os.path.join(result_directory, "pred_rv.npy")).reshape(-1)
    true_rv = np.load(os.path.join(result_directory, "true_rv.npy")).reshape(-1)
    dates = pd.to_datetime(report["date"])

    checks = {
        "sample_count": metrics["sample_count"] == len(report) == pred_log.size,
        "dates": dates.is_monotonic_increasing and not dates.duplicated().any(),
        "finite": all(np.isfinite(values).all() for values in (pred_log, true_log, pred_rv, true_rv)),
        "positive_rv": (pred_rv > 0).all() and (true_rv > 0).all(),
        "pred_exp": np.allclose(pred_rv, np.exp(pred_log), rtol=1e-12, atol=0.0),
        "true_exp": np.allclose(true_rv, np.exp(true_log), rtol=1e-12, atol=0.0),
        "qlike": np.isclose(report["qlike_loss"].mean(), metrics["qlike_rv"], rtol=1e-12, atol=1e-15),
        "log_rmse": np.isclose(metrics["log_rv_rmse"], np.sqrt(metrics["log_rv_mse"]), rtol=1e-12),
        "rv_rmse": np.isclose(metrics["rv_rmse"], np.sqrt(metrics["rv_mse"]), rtol=1e-12),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"finance result validation failed: {', '.join(failed)}")
    return checks


def _training_summary(result_directory):
    history_path = os.path.join(result_directory, "training_history.csv")
    if os.path.exists(history_path) and os.path.getsize(history_path) > 0:
        history = pd.read_csv(history_path)
        if not history.empty:
            best_column = next(
                (name for name in ("is_best_epoch", "is_best") if name in history.columns),
                None,
            )
            best_rows = history.iloc[0:0]
            if best_column is not None:
                is_best = history[best_column].astype(str).str.lower().isin(("true", "1"))
                best_rows = history[is_best]
            best = best_rows.iloc[-1] if not best_rows.empty else history.loc[history["val_loss"].idxmin()]
            return int(best["epoch"]), float(best["val_loss"])

    console_path = os.path.join(result_directory, "console.log")
    if not os.path.exists(console_path):
        return "", ""
    current_epoch = None
    current_val_loss = None
    best_epoch = ""
    best_val_loss = ""
    epoch_pattern = re.compile(
        r"Epoch: (\d+), Steps: \d+ \| Train Loss: [0-9.eE+-]+ Vali Loss: ([0-9.eE+-]+)"
    )
    with open(console_path) as f:
        for line in f:
            match = epoch_pattern.search(line)
            if match:
                current_epoch = int(match.group(1))
                current_val_loss = float(match.group(2))
            elif "Validation loss decreased" in line and current_epoch is not None:
                best_epoch = current_epoch
                best_val_loss = current_val_loss
    return best_epoch, best_val_loss


def build_summary_row(result_directory, status="VALID_SUCCESS"):
    result_directory = os.path.abspath(result_directory)
    with open(os.path.join(result_directory, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(result_directory, "metrics.json")) as f:
        metrics = json.load(f)

    setting = config["setting"]
    best_epoch, best_val_loss = _training_summary(result_directory)
    console_path = os.path.join(result_directory, "console.log")
    timestamp = config.get("timestamp")
    if not timestamp:
        source_path = console_path if os.path.exists(console_path) else os.path.join(result_directory, "metrics.json")
        timestamp = datetime.fromtimestamp(os.path.getmtime(source_path), timezone.utc).isoformat()

    return {
        "run_id": config.get("run_id", setting),
        "status": status,
        "timestamp": timestamp,
        "data_version": str(config.get("data_version", "")),
        "run_type": infer_run_type(config),
        "asset": config["asset"],
        "market": config["market"],
        "model": config["model"],
        "horizon": config["pred_len"],
        "seed": config["seed"],
        "seq_len": config["seq_len"],
        "label_len": config["label_len"],
        "pred_len": config["pred_len"],
        "enc_in": config["enc_in"],
        "d_model": config["d_model"],
        "n_heads": config["n_heads"],
        "batch_size": config["batch_size"],
        "learning_rate": config["learning_rate"],
        "train_epochs": config["train_epochs"],
        "patience": config["patience"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "log_rv_mse": metrics["log_rv_mse"],
        "log_rv_rmse": metrics["log_rv_rmse"],
        "log_rv_mae": metrics["log_rv_mae"],
        "rv_mse": metrics["rv_mse"],
        "rv_rmse": metrics["rv_rmse"],
        "rv_mae": metrics["rv_mae"],
        "qlike_rv": metrics["qlike_rv"],
        "sample_count": metrics["sample_count"],
        "setting": setting,
        "result_directory": result_directory,
    }


def upsert_summary_row(summary_path, row):
    summary_path = os.path.abspath(summary_path)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    rows = []
    if os.path.exists(summary_path) and os.path.getsize(summary_path) > 0:
        with open(summary_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                rows = [
                    {name: existing.get(name, "") for name in SUMMARY_FIELDS}
                    for existing in reader
                ]

    replacement_index = next(
        (
            index for index, existing in enumerate(rows)
            if existing.get("run_id") == str(row["run_id"])
            or existing.get("setting") == str(row["setting"])
        ),
        None,
    )
    normalized = {name: row.get(name, "") for name in SUMMARY_FIELDS}
    if replacement_index is None:
        rows.append(normalized)
    else:
        rows[replacement_index] = normalized

    fd, temp_path = tempfile.mkstemp(prefix="summary_metrics_", suffix=".csv", dir=os.path.dirname(summary_path))
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, summary_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def register_finance_result(result_directory, status="VALID_SUCCESS"):
    validate_finance_result_directory(result_directory)
    row = build_summary_row(result_directory, status=status)
    config_path = os.path.join(result_directory, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    summary_path = os.path.join(config["results_path"], "finance", "summary_metrics.csv")
    upsert_summary_row(summary_path, row)
    return summary_path, row

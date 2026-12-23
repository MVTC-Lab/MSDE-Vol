import numpy as np
import pandas as pd

FINANCE_METRIC_ORDER = [
    "log_rv_mse",
    "log_rv_rmse",
    "log_rv_mae",
    "rv_mse",
    "rv_rmse",
    "rv_mae",
    "qlike_rv",
]

EXPERIMENT_METADATA_COLUMNS = [
    "asset",
    "market",
    "model",
    "horizon",
    "seed",
]


def _as_float_array(values):
    return np.asarray(values, dtype=np.float64)


def mse(pred, true):
    pred = _as_float_array(pred)
    true = _as_float_array(true)
    return float(np.mean((pred - true) ** 2))


def rmse(pred, true):
    return float(np.sqrt(mse(pred, true)))


def mae(pred, true):
    pred = _as_float_array(pred)
    true = _as_float_array(true)
    return float(np.mean(np.abs(pred - true)))


def qlike_loss(pred_var, true_var, eps=1e-12):
    pred_var = np.clip(_as_float_array(pred_var), eps, None)
    true_var = np.clip(_as_float_array(true_var), eps, None)
    ratio = true_var / pred_var
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def qlike_loss_pointwise(pred_var, true_var, eps=1e-12):
    pred_var = np.clip(_as_float_array(pred_var), eps, None)
    true_var = np.clip(_as_float_array(true_var), eps, None)
    ratio = true_var / pred_var
    return ratio - np.log(ratio) - 1.0


def log_rv_to_rv(values):
    values = _as_float_array(values)
    return np.exp(np.clip(values, -50.0, 50.0))


def finance_result_summary(pred_log_rv, true_log_rv, pred_rv, true_rv):
    pred_log_rv = _as_float_array(pred_log_rv)
    true_log_rv = _as_float_array(true_log_rv)
    pred_rv = _as_float_array(pred_rv)
    true_rv = _as_float_array(true_rv)
    finite_pred_rv = pred_rv[np.isfinite(pred_rv)]
    finite_true_rv = true_rv[np.isfinite(true_rv)]
    return {
        "sample_count": int(pred_log_rv.size),
        "nonfinite_true_count": int((~np.isfinite(true_log_rv)).sum()),
        "nonfinite_pred_count": int((~np.isfinite(pred_log_rv)).sum()),
        "min_true_rv": float(finite_true_rv.min()) if finite_true_rv.size else None,
        "max_true_rv": float(finite_true_rv.max()) if finite_true_rv.size else None,
        "min_pred_rv": float(finite_pred_rv.min()) if finite_pred_rv.size else None,
        "max_pred_rv": float(finite_pred_rv.max()) if finite_pred_rv.size else None,
    }


def build_metrics_record(metadata, metrics, sample_count, result_directory):
    return {
        **{name: metadata[name] for name in EXPERIMENT_METADATA_COLUMNS},
        **{name: metrics[name] for name in FINANCE_METRIC_ORDER},
        "sample_count": int(sample_count),
        "result_directory": result_directory,
    }


def finance_metric(pred, true, target_is_log=True, eps=1e-12):
    pred = _as_float_array(pred)
    true = _as_float_array(true)

    metrics = {
        "log_rv_mse": mse(pred, true),
        "log_rv_rmse": rmse(pred, true),
        "log_rv_mae": mae(pred, true),
    }

    if target_is_log:
        pred_level = log_rv_to_rv(pred)
        true_level = log_rv_to_rv(true)
    else:
        pred_level = np.clip(pred, eps, None)
        true_level = np.clip(true, eps, None)

    metrics.update({
        "rv_mse": mse(pred_level, true_level),
        "rv_rmse": rmse(pred_level, true_level),
        "rv_mae": mae(pred_level, true_level),
        "qlike_rv": qlike_loss(pred_level, true_level, eps=eps),
    })
    return metrics


def build_prediction_report(dates, pred_log, true_log, target_is_log=True, eps=1e-12,
                            metadata=None, split="test", evaluation_metadata=None):
    flat_dates = np.asarray(dates).reshape(-1)
    flat_pred_log = _as_float_array(pred_log).reshape(-1)
    flat_true_log = _as_float_array(true_log).reshape(-1)
    lengths = {flat_dates.size, flat_pred_log.size, flat_true_log.size}
    if len(lengths) != 1:
        raise ValueError('prediction dates, predictions, and truths must have equal lengths')
    if not np.isfinite(flat_pred_log).all() or not np.isfinite(flat_true_log).all():
        raise ValueError('core prediction fields contain NaN or infinity')

    error_log_rv = flat_pred_log - flat_true_log

    if target_is_log:
        flat_pred_rv = log_rv_to_rv(flat_pred_log)
        flat_true_rv = log_rv_to_rv(flat_true_log)
    else:
        flat_pred_rv = np.clip(flat_pred_log, eps, None)
        flat_true_rv = np.clip(flat_true_log, eps, None)

    metadata = metadata or {name: "" for name in EXPERIMENT_METADATA_COLUMNS}
    report = pd.DataFrame({
        "asset": metadata["asset"],
        "market": metadata["market"],
        "model": metadata["model"],
        "horizon": metadata["horizon"],
        "seed": metadata["seed"],
        "split": split,
        "date": flat_dates,
        "sample_index": np.arange(flat_dates.size, dtype=np.int64),
        "true_log_rv": flat_true_log,
        "pred_log_rv": flat_pred_log,
        "true_rv": flat_true_rv,
        "pred_rv": flat_pred_rv,
        "error_log_rv": error_log_rv,
        "abs_error_log_rv": np.abs(error_log_rv),
        "squared_error_log_rv": error_log_rv ** 2,
        "error_rv": flat_pred_rv - flat_true_rv,
        "squared_error_rv": (flat_pred_rv - flat_true_rv) ** 2,
        "absolute_error_rv": np.abs(flat_pred_rv - flat_true_rv),
        "qlike_loss": qlike_loss_pointwise(flat_pred_rv, flat_true_rv, eps=eps),
    })
    if evaluation_metadata is not None:
        evaluation_metadata = pd.DataFrame(evaluation_metadata).reset_index(drop=True)
        if len(evaluation_metadata) != len(report):
            raise ValueError('evaluation metadata must match the prediction count')
        if 'quality_available' in evaluation_metadata.columns:
            quality_available = pd.to_numeric(
                evaluation_metadata['quality_available'], errors='coerce'
            )
            if quality_available.isna().any() or not quality_available.isin((0, 1)).all():
                raise ValueError('quality_available must contain only finite 0/1 values')
            for column in ('completeness_ratio', 'low_quality_flag_95'):
                if column in evaluation_metadata.columns:
                    invalid_missing = evaluation_metadata[column].isna() & quality_available.ne(0)
                    if invalid_missing.any():
                        raise ValueError(f'{column} may be missing only when quality_available=0')
        duplicate_columns = sorted(set(report.columns) & set(evaluation_metadata.columns))
        if duplicate_columns:
            raise ValueError(f'evaluation metadata columns already exist: {duplicate_columns}')
        report = pd.concat([report, evaluation_metadata], axis=1)
    return report


def format_finance_metrics(metrics):
    return "\n".join(
        f"{name}: {metrics[name]:.6f}"
        for name in FINANCE_METRIC_ORDER
        if name in metrics
    )


def print_finance_metrics(metrics):
    print("Finance metrics (primary comparison):")
    print(format_finance_metrics(metrics))

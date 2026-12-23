"""Paired circular date-block tests from the current replay, for Tables S5 and S6."""

from collections import defaultdict
import numpy as np
from .statistical_core import block_bootstrap, main_block_length, holm
from .paper_tables import MARKETS, HORIZONS

SIZE = dict(zip(MARKETS, (40, 20, 5)))
LOSSES = ("log_mse", "qlike")


class DailyPanel:
    def __init__(self):
        self.losses = defaultdict(list)
        self.dates = {}

    def record(self, h, market, model, origins, prediction, target):
        from internal.utils.finance_metrics import qlike_loss_pointwise, log_rv_to_rv

        key = (h, market)
        if not np.array_equal(self.dates.setdefault(key, origins), origins):
            raise ValueError("Paired losses require identical dates")
        q = qlike_loss_pointwise(log_rv_to_rv(prediction), log_rv_to_rv(target))
        self.losses[h, market, model].append(np.column_stack(((prediction - target) ** 2, q)))

    def summarize(self, models, deterministic):
        daily = {}
        for h in HORIZONS:
            for m in MARKETS:
                for name in models:
                    rows = self.losses[h, m, name]
                    if len(rows) != SIZE[m] * (1 if name in deterministic else 3):
                        raise ValueError("Unbalanced daily comparisons")
                    daily[h, m, name] = np.mean(rows, axis=0)
        return paired_tables(daily, self.dates, [m for m in models if m != "msde_vol"])


def paired_tables(daily, dates, baselines):
    """Bootstrap paired daily losses and adjust the 180 and 6 tests separately."""
    if len(set(baselines)) != 10:
        raise ValueError("All ten external models are required")
    tasks = [(name, metric) for name in baselines for metric in LOSSES]
    markets, overall, periods = [], [], []
    for h in HORIZONS:
        differences = np.zeros(len(tasks))
        draws = np.zeros((9999, len(tasks)))
        for market in MARKETS:
            ours = daily[h, market, "msde_vol"]
            t = dates[h, market]
            if len(ours) != len(t) or not np.all(t[1:] > t[:-1]):
                raise ValueError("Expected one ordered observation per market date")
            d = np.column_stack([daily[h, market, name] - ours for name in baselines])
            # The registered random streams follow lexical horizon and market order.
            stream = 3 * sorted(HORIZONS).index(h) + sorted(MARKETS).index(market)
            seed = 20261122 + 10 * stream
            length = main_block_length(len(t), int(h.split("_")[0][1:]))
            boot = block_bootstrap(d, length, repetitions=len(draws), seed=seed)
            differences += SIZE[market] / 65 * boot["mean_difference"]
            draws += SIZE[market] / 65 * boot["bootstrap_means"]
            for j, (name, metric) in enumerate(tasks):
                markets.append(
                    dict(
                        horizon=h,
                        market=market,
                        reference=name,
                        metric=metric,
                        length=length,
                        seed=seed,
                        difference=boot["mean_difference"][j],
                        ci_lower=boot["ci_lower"][j],
                        ci_upper=boot["ci_upper"][j],
                        p_value=boot["p_value"][j],
                    )
                )
            for j, ix in enumerate(np.array_split(np.arange(len(t)), 3), 1):
                ref = daily[h, market, "log_har"][ix].mean(axis=0)
                pct = 100 * (1 - ours[ix].mean(axis=0) / ref)
                periods.append(
                    dict(
                        horizon=h,
                        market=market,
                        period=j,
                        start=t[ix[0]],
                        end=t[ix[-1]],
                        log_mse_pct=pct[0],
                        qlike_pct=pct[1],
                    )
                )
        for metric in LOSSES:
            j = min((i for i, (_, k) in enumerate(tasks) if k == metric), key=lambda i: differences[i])
            delta = differences[j]
            v = draws[:, j]
            p = (1 + np.count_nonzero(abs(v - delta) >= max(0.0, abs(delta) - 1e-14))) / (len(v) + 1)
            lo, hi = np.quantile(v, [0.025, 0.975])
            overall.append(
                dict(
                    horizon=h,
                    metric=metric,
                    reference=tasks[j][0],
                    difference=delta,
                    ci_lower=lo,
                    ci_upper=hi,
                    p_value=p,
                )
            )
    for group in [markets, overall]:
        for r, value in zip(group, holm([r["p_value"] for r in group])):
            r["holm"] = value
    summary = []
    for m in MARKETS:
        for h in HORIZONS:
            row = dict(market=m, horizon=h)
            for k in LOSSES:
                better = [
                    r
                    for r in markets
                    if (r["market"], r["horizon"], r["metric"]) == (m, h, k) and r["difference"] > 0
                ]
                row[k + "_lower"] = len(better)
                row[k + "_supported"] = sum(r["holm"] < 0.05 for r in better)
            summary.append(row)
    return {
        "tableS05_market_summary.csv": summary,
        "tableS06_aggregate_pairs.csv": overall,
        "market_pairs.csv": markets,
        "test_thirds.csv": periods,
    }

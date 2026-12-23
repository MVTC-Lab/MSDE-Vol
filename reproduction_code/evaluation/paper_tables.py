"""Manuscript rank summary and descriptive TEST illustrations."""

from collections import defaultdict
from statistics import fmean

HORIZONS = ("H1", "H5_POINT", "H22_POINT")
MARKETS = ("us_equity_volare", "china_index", "binance_spot")


def ranks(table, metrics):
    groups = defaultdict(dict)
    for row in table:
        groups[row["model_id"]][row["horizon"]] = [row[m + "_rank"] for m in metrics]
    if len(groups) != 11 or any(set(d) != set(HORIZONS) for d in groups.values()):
        return {}
    rows = []
    for model, d in groups.items():
        values = sum((d[h] for h in HORIZONS), [])
        labels = {h: "/".join(map(str, d[h])) for h in HORIZONS}
        rows.append(
            dict(
                model=model,
                **labels,
                mean_rank=fmean(values),
                first=values.count(1),
                top_three=sum(i <= 3 for i in values),
            )
        )
    return {"table04_model_ranks.csv": sorted(rows, key=lambda x: x["mean_rank"])}


def cases(records, metrics):
    """Select one descriptive example per market using all six TEST comparisons."""
    scores = defaultdict(list)
    for r in records:
        if r["model"] in ("log_har", "msde_vol", "MSDE-Vol"):
            model = "log_har" if r["model"] == "log_har" else "msde_vol"
            scores[(r["market"], r["asset"], r["horizon"], model)].append(r)
    if len(scores) != 390:
        return {}
    by_asset = defaultdict(dict)
    for market, a, h, model in scores:
        if model != "msde_vol":
            continue
        ours = scores[market, a, h, model]
        ref = scores[market, a, h, "log_har"]
        if sorted(int(r["seed"]) for r in ours) != [2026, 2027, 2028] or len(ref) != 1:
            raise ValueError("Incomplete asset case support")
        by_asset[market, a][h] = {
            m: 100 * (1 - fmean(float(r[m]) for r in ours) / float(ref[0][m])) for m in metrics
        }
    selected = []
    for market in MARKETS:

        def worst(asset):
            return min(
                by_asset[market, asset][h][m] for h in HORIZONS for m in ("log_mse", "qlike")
            )

        a = max(sorted(a for m, a in by_asset if m == market), key=worst)
        for h in HORIZONS:
            gains = {k + "_pct": v for k, v in by_asset[market, a][h].items()}
            selected.append(dict(market=market, asset=a, horizon=h, **gains))
    n = sum(min(g.values()) > 0 for asset in by_asset.values() for g in asset.values())
    joint = [
        market
        for (market, _), gains in by_asset.items()
        if all(gains[h][metric] > 0 for h in HORIZONS for metric in ("log_mse", "qlike"))
    ]
    coverage = dict(reference="log_har", pairs=len(by_asset) * 3, all_four_lower=n)
    coverage["joint_all_horizons"] = len(joint)
    for market in MARKETS:
        coverage["joint_all_horizons_" + market] = joint.count(market)
    return {
        "tableS09_asset_reductions.csv": selected,
        "asset_coverage.csv": [coverage],
    }


def descriptive(plan):
    """S8 uses the H1 source histories once per asset, including the observed context."""
    import pandas as pd

    groups = defaultdict(list)
    for source in plan["horizons"]["H1"]["sources"]:
        data = pd.read_csv(
            source["path"], usecols=["date", "current_log_rv"], float_precision="round_trip"
        )
        x = data["current_log_rv"]
        if x.isna().any() or not data.date.is_monotonic_increasing or not data.date.is_unique:
            raise ValueError("Invalid daily history")
        groups[source["market"]].append(
            dict(
                start=data.date.iloc[0],
                end=data.date.iloc[-1],
                mean=x.mean(),
                sd=x.std(ddof=1),
                p05=x.quantile(0.05),
                median=x.median(),
                p95=x.quantile(0.95),
                skew=x.skew(),
                kurtosis=x.kurt() + 3,
            )
        )
    rows = []
    for market in MARKETS:
        entries = groups[market]
        (dates,) = {(r["start"], r["end"]) for r in entries}
        stats = {m: fmean(r[m] for r in entries) for m in entries[0] if m not in ("start", "end")}
        rows.append(dict(market=market, assets=len(entries), start=dates[0], end=dates[1], **stats))
    return rows

"""Asset-macro then seed-macro aggregation; never average predictions."""

from pathlib import Path
from collections import defaultdict
import argparse, csv, math

METRICS = ("log_mse", "log_rmse", "log_mae", "qlike")


def aggregate(rows):
    if not rows or len({r["split"] for r in rows}) != 1:
        raise ValueError("Expected one non-empty evaluation split")
    identities = {(r["model"], r["horizon"], r["asset"], int(r["seed"])) for r in rows}
    if len(identities) != len(rows):
        raise ValueError("Duplicate score keys")
    per_seed = defaultdict(list)
    for r in rows:
        paper_id = "MSDE-Vol" if r["model"] == "msde_vol" else r["model"]
        for scope in ("ALL65", r["market"]):
            per_seed[(r["horizon"], r["split"], scope, paper_id, int(r["seed"]))].append(r)
    for key, v in per_seed.items():
        if any(not math.isfinite(float(r[m])) for m in METRICS for r in v):
            raise ValueError("Nonfinite loss")
    seeds = {
        k: {
            m: math.fsum(float(r[m]) for r in sorted(v, key=lambda r: r["asset"])) / len(v)
            for m in METRICS
        }
        for k, v in per_seed.items()
    }
    groups = defaultdict(list)
    for k, v in seeds.items():
        groups[k[:-1]].append(v)
    result = []
    for (h, split, scope, model), v in sorted(groups.items()):
        row = dict(
            horizon=h,
            split=split,
            scope=scope,
            model_id=model,
            seed_count=len(v),
            deterministic_shared=model in ("garch", "log_har", "qlike_har", "harq"),
        )
        for m in METRICS:
            mu = math.fsum(x[m] for x in v) / len(v)
            row[m + "_mean"] = mu
            row[m + "_std"] = (
                math.sqrt(math.fsum((x[m] - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
            )
        result.append(row)
    for row in result:
        peers = [
            r
            for r in result
            if (r["horizon"], r["split"], r["scope"]) == (row["horizon"], row["split"], row["scope"])
        ]
        for m in METRICS:
            row[m + "_rank"] = 1 + sum(x[m + "_mean"] < row[m + "_mean"] for x in peers)
    tables = {
        "paper_main_table.csv": [r for r in result if r["scope"] == "ALL65"],
        "paper_market_table.csv": [r for r in result if r["scope"] != "ALL65"],
    }

    for k, v in per_seed.items():
        if len(v) != {"ALL65": 65, "us_equity_volare": 40, "china_index": 20, "binance_spot": 5}[k[2]]:
            raise ValueError("Incomplete asset panel")
    if rows[0]["split"] == "TEST":
        if __package__:
            from .paper_tables import ranks, cases
        else:
            from paper_tables import ranks, cases
        tables.update(ranks(tables["paper_main_table.csv"], METRICS))
        tables.update(cases(rows, METRICS))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="metrics_assets.csv from a replay")
    parser.add_argument("--output", type=Path, required=True, help="New table directory")
    args = parser.parse_args()
    with args.metrics.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("No asset scores found")
    tables = aggregate(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        with (args.output / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, list(table[0]))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()

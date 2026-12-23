"""Matched expert and readout comparisons for Table 6 and Supplementary Table S4."""

from collections import defaultdict
from statistics import fmean
import numpy as np
from publication_benchmark.framework import canonical_metrics
from evaluation.paper_tables import HORIZONS, MARKETS
from evaluation.rebuild_tables import METRICS
from paper_release import query_metadata

CRYPTO = "binance_spot"
PANELS = [(m, h) for m in MARKETS for h in HORIZONS]
N_ASSETS = dict(zip(MARKETS, (40, 20, 5)))
SEEDS = (2026, 2027, 2028)


def evaluate(model, queries, targets, *, diagnostics=None, target_dates=None):
    """Use the same full role, expert outputs, and asset ordering as the forecast."""
    h = model.horizon
    if queries != query_metadata(h, model.role, root=model.root):
        raise ValueError("Controls require the complete registered role in canonical order")
    output = np.empty(len(queries), dtype=float)
    records = []
    by_market = defaultdict(list)
    for i, q in enumerate(queries):
        by_market[model.index["asset_markets"][q["asset"]]].append(i)
    for market, positions in by_market.items():
        subset = [queries[i] for i in positions]
        if market == CRYPTO:
            full, part = model.crypto.predict(subset, role=model.role, return_experts=True)
            ne, hc, bo = part["c0"], part["hc"], part["bounded"]
            matched, context = part["context_packet"]["base"], part["K"]
            wn = wb = model.experts.weights[0]
            if h == "H1":
                wn, wb = model.index["crypto_h1_control_weights"][str(model.seed)]
        else:
            branch = model.equities[market]
            full, ne, hc, bo, matched = branch.predict(subset, return_experts=True)
            wn = wb = branch.weights[0]
        predictions = {
            "NE": ne,
            "HC": hc,
            "NE + BO": wn * bo + (1 - wn) * ne,
            "HC + BO": wb * bo + (1 - wb) * hc,
            "Full MSDE-Vol": np.asarray(full),
            "Matched": matched,
        }
        if market == CRYPTO:
            predictions["K"] = context
        elif not np.allclose(predictions["HC + BO"], matched, rtol=0, atol=1e-12):
            raise ValueError("Mismatched HC-BO reference")
        output[positions] = full
        if diagnostics is not None:
            if model.role != "TEST" or target_dates is None:
                raise ValueError("The readout analysis requires dated TEST observations")
            diagnostics.append(
                aligned_panel(market, h, model.seed, subset, target_dates, targets, matched, full)
            )
        by_asset = defaultdict(list)
        for j, q in enumerate(subset):
            by_asset[q["asset"]].append(j)
        for asset, loc in by_asset.items():
            truth = np.array([targets[asset, subset[j]["row_index"]] for j in loc])
            for name, value in predictions.items():
                records.append(
                    dict(
                        horizon=h,
                        split=model.role,
                        market=market,
                        seed=model.seed,
                        asset=asset,
                        arm=name,
                        **canonical_metrics(value[loc], truth),
                    )
                )
    return output, records


def summarize(records):
    """All seeds have identical support. Form percentage reductions after averaging losses."""
    groups = defaultdict(list)
    for row in records:
        for market in (row["market"], "ALL65"):
            if market == "ALL65" and row["arm"] == "K":
                continue
            groups[row["horizon"], row["split"], market, row["arm"]].append(row)
    losses = {}
    for key, rows in groups.items():
        n = {"ALL65": 65, "us_equity_volare": 40, "china_index": 20, CRYPTO: 5}[key[2]]
        if len(rows) != 3 * n or len({(r["asset"], r["seed"]) for r in rows}) != 3 * n:
            raise ValueError("Incomplete or duplicated control panel")
        losses[key] = {m: fmean(float(r[m]) for r in rows) for m in METRICS}

    experts, readouts, endpoints = [], [], []
    for (h, split, scope, arm), score in losses.items():
        key = dict(horizon=h, split=split, scope=scope)
        if scope == "ALL65":
            if arm in ("NE", "Matched"):
                continue
            reference = losses[h, split, scope, "NE"]
            experts.append(dict(**key, arm=arm, **reductions(score, reference)))
        elif arm in ("Matched", "K", "Full MSDE-Vol"):
            name = ("k0" if scope == CRYPTO else "HC + BO") if arm == "Matched" else arm
            endpoints.append(dict(**key, arm=name, **score))
            if arm == "Full MSDE-Vol":
                reference = losses[h, split, scope, "Matched"]
                readouts.append(
                    dict(
                        **key,
                        reference=("k0" if scope == CRYPTO else "HC + BO"),
                        **reductions(score, reference),
                    )
                )
    return {
        "table06a_expert_reductions.csv": experts,
        "table06b_readout_reductions.csv": readouts,
        "tableS04_matched_losses.csv": endpoints,
    }


def reductions(score, reference):
    return {m + "_pct": 100 * (1 - score[m] / reference[m]) for m in METRICS}


def aligned_panel(market, horizon, seed, queries, target_dates, targets, matched, full):
    """Join completed forecasts by asset and actual target date, never by row position."""
    import pandas as pd

    keys = [(q["asset"], q["row_index"]) for q in queries]
    frame = pd.DataFrame(
        dict(
            asset=[a for a, _ in keys],
            date=[target_dates[k] for k in keys],
            y=[targets[k] for k in keys],
            base=np.asarray(matched, dtype=float),
            final=np.asarray(full, dtype=float),
        )
    )
    if frame.empty or frame.isna().any().any():
        raise ValueError("Missing observation in the matched panel")
    panel = frame.pivot(index="date", columns="asset", values=["y", "base", "final"])
    if panel["y"].shape[1] != N_ASSETS[market] or not np.isfinite(panel.to_numpy()).all():
        raise ValueError("Expected a balanced asset panel on common target dates")
    return market, horizon, seed, panel


def decompose(y, base, final):
    """All arrays have shape (seed, date, asset). Each asset and seed has equal weight."""
    if not (y.shape == base.shape == final.shape and y.ndim == 3 and y.size):
        raise ValueError("Invalid readout panel dimensions")
    for x in (y, base, final):
        if not np.isfinite(x).all() or x.min() <= np.log(1e-12) or x.max() >= 50:
            raise ValueError("Section S6 requires finite log-RV values inside the unclipped range")
    r = y - base
    d = final - base
    out = dict(
        assets=y.shape[2], dates=y.shape[1], seeds=y.shape[0], upward_pct=100 * np.mean(d > 0)
    )
    improved = {}
    # Equations S7-S8. Both groups use the unconditional mean base loss.
    for metric, loss, gain in (
        ("log_mse", r**2, 2 * r * d - d**2),
        ("qlike", np.expm1(r) - r, -np.exp(r) * np.expm1(-d) - d),
    ):
        denominator = loss.mean()
        if denominator <= 0:
            raise ValueError("Undefined percentage reduction for zero base loss")
        for name, group in (("under", r > 0), ("over", r <= 0)):
            out[f"{metric}_{name}_pp"] = 100 * np.mean(gain * group) / denominator
        out[f"{metric}_net_pct"] = 100 * gain.mean() / denominator
        improved[metric] = gain.mean(axis=(0, 1)) > 0
        out[f"{metric}_lower_assets"] = int(improved[metric].sum())
        if metric == "qlike":
            out["qlike_lower_pct"] = 100 * np.mean(gain > 0)
    out["both_lower_assets"] = int((improved["log_mse"] & improved["qlike"]).sum())

    # Section 4.5 decomposes log-MSE along a different dimension.
    def components(errors):
        level = errors.mean(axis=2, keepdims=True)
        return np.array([(level**2).mean(), ((errors - level) ** 2).mean()])

    parts = 100 * (components(r) - components(y - final)) / (r**2).mean()
    out["log_mse_mean_pp"], out["log_mse_deviation_pp"] = parts
    return out


def check_total(x, y):
    if not np.isclose(x, y, rtol=0, atol=1e-9):
        raise ValueError(f"Inconsistent loss reduction ({x} vs {y})")


def check_readout_reductions(panels, table6b):
    """Reconcile each contribution pair with the independently computed Table 6(b)."""
    grouped = {(m, h, s): df for m, h, s, df in panels}
    expected = {(m, h, s) for m, h in PANELS for s in SEEDS}
    refs = {(r["scope"], r["horizon"]): r for r in table6b}
    if len(panels) != len(expected) or set(grouped) != expected:
        raise ValueError("Expected one panel per market, horizon and seed")
    if len(table6b) != len(PANELS) or set(refs) != set(PANELS):
        raise ValueError("Missing or repeated Table 6(b) entries")
    rows = []
    for m, h in PANELS:
        ref = refs[m, h]
        if ref["split"] != "TEST" or ref["reference"] != (
            "k0" if m == "binance_spot" else "HC + BO"
        ):
            raise ValueError("Expected the complete TEST readout reference")
        frames = [grouped[m, h, s] for s in SEEDS]
        if any(not df["y"].equals(frames[0]["y"]) for df in frames[1:]):
            raise ValueError("TEST keys or targets differ between seeds")
        y, base, final = [
            np.stack([df[c].to_numpy() for df in frames]) for c in ("y", "base", "final")
        ]
        row = dict(market=m, horizon=h, reference=ref["reference"], **decompose(y, base, final))
        for metric in ("log_mse", "qlike"):
            net = row[metric + "_net_pct"]
            check_total(net, float(ref[metric + "_pct"]))
            check_total(net, row[metric + "_under_pp"] + row[metric + "_over_pp"])
        check_total(row["log_mse_net_pct"], row["log_mse_mean_pp"] + row["log_mse_deviation_pp"])
        rows.append(row)
    return rows

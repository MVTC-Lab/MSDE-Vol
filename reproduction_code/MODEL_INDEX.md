# MSDE-Vol source guide

Start with [MSDE_Vol.py](models/MSDE_Vol.py). `load_model` restores one horizon and seed. `PaperMSDEVol.predict` routes each query to the appropriate market readout and returns the forecasts in input order. The public import `from paper_release import load_model` remains available.

## Main model

For equities, set a breakpoint in `EquityReadout.base` to inspect NE, HC and BO
alongside the base forecast. For cryptocurrency, use `FrozenCryptoExperts.extract` to
inspect the experts and `crypto_state_predict` to follow the final adjustment.

| Component | Source | Role |
| --- | --- | --- |
| NE | [MSDE_Vol.py line 40](models/MSDE_Vol.py#L40) | GRU temporal forecast. The checkpoint identifier is c0. |
| DLE | [MSDE_Vol.py line 62](models/MSDE_Vol.py#L62) | Trend and residual forecasts from the shared temporal decomposition. |
| HC | [MSDE_Vol.py line 190](models/MSDE_Vol.py#L190) | Horizon-specific gating and market calibration. |
| BO | [MSDE_Vol.py line 333](models/MSDE_Vol.py#L333) | Bounded statistical forecasts from volatility history. |
| US equities | [MSDE_Vol.py line 707](models/MSDE_Vol.py#L707) | Risk composition and relative log-variance reversion. |
| Chinese indices | [MSDE_Vol.py line 1024](models/MSDE_Vol.py#L1024) | Intraday allocation features and US level features. |
| Cryptocurrency | [MSDE_Vol.py line 1951](models/MSDE_Vol.py#L1951) | Contextual expert fusion with the bounded statistical state. |
| Forecast entry | [MSDE_Vol.py line 2140](models/MSDE_Vol.py#L2140) | Restore a horizon and seed, then dispatch the given queries. |

## Ten comparison models

[paper_models.py](baselines/paper_models.py) registers all ten methods and loads their selected states. Use the identifiers below with [train_baseline.py](training/train_baseline.py) or [reproduce.py](evaluation/reproduce.py).

| Model | Identifier | Source |
| --- | --- | --- |
| GARCH | `garch` | [garch.py](baselines/garch.py) |
| Log-HAR | `log_har` | [log_har.py](baselines/log_har.py) |
| QLIKE-HAR | `qlike_har` | [qlike_har.py](baselines/qlike_har.py) |
| HARQ | `harq` | [harq.py](baselines/harq.py) |
| DLinear | `dlinear` | [dlinear.py](baselines/dlinear.py) |
| LSTM | `lstm` | [lstm.py](baselines/lstm.py) |
| TimeBridge | `timebridge` | [timebridge.py](baselines/timebridge.py) |
| PatchTST | `patchtst` | [Builder](baselines/patchtst.py) / [Network](publication_benchmark/third_party/patchtst_official/models/PatchTST.py) |
| iTransformer | `itransformer` | [Builder](baselines/itransformer.py) / [Network](publication_benchmark/third_party/itransformer_official/model/iTransformer.py) |
| XGBoost | `xgboost` | [xgboost.py](baselines/xgboost.py) / `NativeXGBAdapter` |

[framework.py](publication_benchmark/framework.py) holds the forecast keys and metrics, TimeBridge inputs, Transformer batch and checkpoint utilities, and the PatchTST and iTransformer adapters. The original network implementations and licenses are in [third_party](publication_benchmark/third_party). Keep [easy_batch.py](publication_benchmark/easy_batch.py) alongside the framework so that serialized baseline states can resolve their original class names. The shared 65-asset refitting routines are in [benchmark_refit.py](internal/scripts/benchmark_refit.py).

## Replaying the paper

Run commands from `reproduction_code/` in the [Python 3.10 environment](requirements.txt). To inspect the main model without market data, run

```bash
python -B -c "from paper_release import load_model; print(load_model('H1', 2026).diagnostics())"
```

- [artifacts/model](artifacts/model) contains the fitted MSDE-Vol states and calibration files. For example, [us_equity/H5](artifacts/model/us_equity/H5) contains the five-day US states. Each market's `shared/` directory holds files reused across horizons. [release.json](configs/release.json) links the files to their horizons, seeds and readout parameters.
- Restore the [registered inputs](data/README.md) separately. Check their presence with `python -B tools/bind_data.py`.
- For the ten baselines, place the separate selected states in `../submit_weights_v10/` or set `MSDE_BASELINE_WEIGHTS` to their directory. Use only trusted checkpoints. Both validation commands below need these states.

```bash
python -B validation/verify_package.py
python -B validation/smoke.py
```

With all inputs and states available, this example runs validation forecasts for one horizon. Choose a fresh output path for each run.

```bash
python -B evaluation/reproduce.py --role VAL --horizons H1 --output ../validation_h1
```

The three horizon identifiers are `H1`, `H5_POINT` and `H22_POINT`. [Evaluation options](evaluation/reproduce.py) include a separate explicit TEST switch. Historical comparisons informed configuration choices, so the paper reports a retrospective evaluation.

[train_core.py](training/train_core.py) covers the NE and DLE training stage. [train_baseline.py](training/train_baseline.py) fits a selected baseline. Both commands print a plan unless `--execute` is supplied. Paper replay uses the selected states. End-to-end refitting of all MSDE-Vol stages is outside the scope of these training commands.

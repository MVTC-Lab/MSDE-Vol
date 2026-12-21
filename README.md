# MSDE-Vol
Official implementation of MSDE-Vol, a framework for multi-horizon realized volatility forecasting that combines complementary expert fusion with market-specific conditional refinement to address cross-market heterogeneity.

# MSDE-Vol

**Complementary Expert Fusion for Multi-Horizon Realized Volatility Forecasting**

Zhe Kong and Feng Yan · Xinjiang University

MSDE-Vol predicts **log realized variance for a single day** 1, 5, or 22 observations ahead (H1, H5, and H22). It combines temporal and statistical experts, then adjusts each forecast using observed market conditions.

Across 65 assets, MSDE-Vol achieves the lowest aggregate log-MSE, log-RMSE, and log-MAE among 11 models at **all three horizons**.

[Motivation](#motivation) · [Architecture](#architecture) · [Key contributions](#key-contributions) · [Results](#results) · [Reproduction](#data-and-reproducibility)

## Motivation

**Should two days with the same realized variance lead to the same forecast?**

A single price jump can produce the same daily realized variance as many smaller moves. Even reversing the order of intraday returns leaves their sum of squares unchanged, yet it can move the largest fluctuations from the open to the close. A daily total alone cannot tell these histories apart.

The forecasting challenge is to identify which differences matter for a future day and how their relevance changes with the horizon.

[![A brief spike and a sustained rise produce different fast and slow state responses. Observed conditions can move the adjusted forecast above or below its base.](figures/motivation.png)](figures/motivation.png)

*Figure 1. The fast state reacts to a short shock, while the slow state builds during a sustained rise. The right panel illustrates how observed conditions can raise or lower a base forecast.*

## Architecture

MSDE-Vol uses 96 historical observations to form a base forecast, then refines it using market conditions observed at the forecast origin.

[![MSDE-Vol architecture with temporal and statistical experts on the left, the forecasting sequence in the center, and three market-specific readouts on the right.](figures/architecture.png)](figures/architecture.png)

*Figure 2. Panels (a) and (b) form the temporal and statistical experts. Panels (c)–(e) show how each market uses their outputs.* [View the full-size diagram](figures/architecture.png)

## Key contributions

**Shared experts.** The impact of a volatility shock can change with the forecast horizon. A single gate calibrated across H1, H5, and H22 adjusts the balance between recurrent and linear forecasts at each horizon. A statistical expert tracks volatility at two speeds to help distinguish brief spikes from persistent changes.

**Market adjustments.** We keep the base forecast for each asset and date so we can measure what the adjustment adds at each horizon.

| Market | What the adjustment captures |
|:-------|:-----------------------------|
| US equities | Whether a stock’s jump risk is isolated or shared by its peers, and how its volatility compares with the market. |
| Chinese indices | When variance accumulates during the trading session, including whether it concentrates near the close. |
| Cryptocurrencies | How much to adjust a forecast when two temporal predictions disagree, given the current fast and slow volatility states. |

## Results

MSDE-Vol ranks **first in 9 of 12** comparisons and in the top three in all 12, with a mean rank of **1.42**. The table shows aggregate TEST losses and ranks among 11 models (Tables 3 and 4).

| Metric | H1 | H5 | H22 |
|:--------|:----:|:----:|:----:|
| log-MSE | **0.2774** (1st) | **0.4349** (1st) | **0.5287** (1st) |
| log-RMSE | **0.5238** (1st) | **0.6547** (1st) | **0.7179** (1st) |
| log-MAE | **0.3947** (1st) | **0.4876** (1st) | **0.5458** (1st) |
| QLIKE | 0.2047 (2nd) | 0.3578 (3rd) | 0.4271 (3rd) |

## Data and reproducibility

The study covers 40 US equities from VOLARE, 20 Chinese indices sampled at five-minute intervals, and five USDT spot pairs sampled every five minutes on Binance. Data access is subject to each provider’s terms.

The [corresponding author](#contact-and-licensing) can provide the code and experimental configurations on reasonable request. The code package includes the fitted MSDE-Vol model and the original split indices. Financial data, CLOCK7 intraday inputs, and external baseline weights are separate.

<details>
<summary><strong>Setup, data preparation, and evaluation commands</strong></summary>

### 1. Check the model

Run the commands from the root of the original code package in a fresh Python 3.10 environment. The evaluation uses the CPU by default. This first check loads the model without financial data or baseline weights.

```bash
python -m pip install -r requirements.txt
python -B -c "from paper_release import load_model; print(load_model('H1', 2026).diagnostics())"
```

### 2. Prepare the inputs

Follow the paths and checksums in `configs/data_manifest.json`. Place the 195 daily CSV files under `data/` and the 60 CLOCK7 feature files under `artifacts/clock_features/`. Keep the original chronological splits in `configs/support_plan.json.gz`.

```bash
python -B tools/bind_data.py
```

Check that `data_files_missing` is `0`. Use a new output directory for each evaluation.

### 3. Evaluate MSDE-Vol at all three horizons

This command uses the fitted states in `artifacts/model/` and evaluates the matched controls. It requires the prepared inputs only, with no external baseline weights.

```bash
python -B evaluation/reproduce.py --models msde_vol --role TEST --allow-test --controls --output ../msde_v15
```

### 4. Reproduce the 11-model comparison

Place the 768 baseline files listed in `configs/baselines.json` under `../submit_weights_v10/` or set `MSDE_BASELINE_WEIGHTS` to their directory. Both validation commands require these files. Run the checks on the unmodified code package so its file checksums match.

```bash
python -B validation/verify_package.py
python -B validation/smoke.py
python -B evaluation/reproduce.py --models all --role TEST --allow-test --controls --statistics --output ../replay_v15
```

### 5. Verify the results

Compare the MSDE-Vol rows in `paper_main_table.csv` with the [results](#results) above to four decimal places. The reported losses average asset-level scores across 65 assets and three seeds (2026, 2027, and 2028). For the full comparison, check `table04_model_ranks.csv`. Ranks use unrounded aggregate losses.

The commands reproduce forecasts from frozen model states. Separate training scripts cover individual temporal components and baselines. The evaluation is retrospective because exploratory TEST comparisons informed some configuration choices.

</details>

## Contact and licensing

For code and experimental configurations, contact the corresponding author, [Feng Yan](mailto:yf@xju.edu.cn). Third-party components retain their original licenses.

# Market Regime Detection on NIFTY 50

[![CI](https://github.com/shayanponnannamalchira/regime-detection-nifty_pattern_recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/shayanponnannamalchira/regime-detection-nifty_pattern_recognition/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Can machine learning recognise calm and turbulent markets, and is that worth anything to a trader?**

I trained a hidden Markov model, a Gaussian mixture, K-means and an LSTM autoencoder on 19 years of NIFTY 50 data
(4,719 days, 47 stocks) and tested them walk-forward from 2012 to 2026 with Indian trading costs.

**Answer:** the regimes are real and match known crises, but they carry little information that a standard
volatility model does not already have, and no strategy built on them reliably beats buy-and-hold.

![HMM regimes out-of-sample](results/real/figures/price_HMM_oos.png)

## Results

| Question | Answer | Evidence (out-of-sample) |
|---|---|---|
| Do the regimes match real crises? | **Yes** | The HMM labels 77% of days in the COVID crash as turbulent, 77% in the 2022 sell-off, and 0% in calm 2017 |
| Do they say anything about future risk? | **Yes** | Next-month volatility averages 21% after a turbulent HMM label and 12.5% after a calm one |
| Do they improve a standard volatility forecast? | **HMM no, K-means maybe** | Added to a HAR regression, the HMM never helps in 5 random seeds. K-means lowers the loss by 4%, not significant (p = 0.07) |
| Do they beat buy-and-hold? | **No** | 0 of 8 strategies has a 95% interval above zero. Corrected for picking the best of 8, p = 0.54 |
| Was the best strategy real? | **No** | The LSTM autoencoder's Sharpe of 0.61 (buy-and-hold: 0.48) averages 0.45 over 5 seeds |

### Volatility forecasting

If regimes hold information that volatility does not, adding them to a good volatility model should improve it.
Each model forecasts the variance of the next 21 days and is refit every quarter on past data only.

| model | uses regimes | QLIKE loss (lower is better) | vs HAR, Diebold-Mariano p |
|---|---|---|---|
| **GJR-GARCH** | | **0.241** | 0.22 |
| HAR + K-means | yes | 0.263 | 0.07 |
| HAR | | 0.274 | |
| HAR + HMM | yes | 0.280 | 0.02 (worse) |
| EWMA (RiskMetrics) | | 0.299 | 0.10 |
| Trailing 21-day | | 0.319 | 0.03 (worse) |
| HMM alone | yes | 0.374 | <0.001 (worse) |

The HMM rows use the default seed. With four other seeds HAR + HMM is still behind HAR, but not significantly
(p = 0.28 to 0.35), so the fair reading is "no gain". Without 2020, GJR-GARCH and HAR are level.

![Volatility forecasts](results/real/figures/vol_forecast.png)

### Trading

| strategy | CAGR | Sharpe | Max drawdown | Sharpe minus buy-and-hold [95% CI] |
|---|---|---|---|---|
| Buy and hold | 11.6% | 0.48 | -38.4% | |
| One-line volatility filter | 10.4% | 0.44 | -22.9% | -0.04 [-0.25, +0.21] |
| HMM, cash when turbulent | 10.9% | 0.49 | -25.4% | +0.01 [-0.25, +0.28] |
| LSTM autoencoder, cash when turbulent | 12.5% | 0.61 (seed luck) | -22.5% | +0.13 [-0.18, +0.49] |
| Position sized by GJR-GARCH forecast | 11.2% | 0.51 | -24.3% | +0.03 [-0.07, +0.15] |

The smaller drawdowns come almost entirely from March 2020, and the one-line filter got the same protection.
Rolling a futures position every month would cost every strategy more than one point of return a year. Buy-and-hold's
Sharpe falls from 0.48 to 0.41 and the HMM's from 0.49 to 0.41, so the comparison does not change.

All strategies, cost scenarios, seeds and values of K: [detailed results](docs/RESULTS.md).

## How it avoids fooling itself

* **No lookahead.** Models are refit every 63 days on past data only. HMM labels come from the forward filter, because
  the usual Viterbi path reads future days. Trades happen one day after the signal.
* **Tested, not just claimed.** Tests corrupt all data after a given day and check that every earlier label and forecast
  is unchanged. Training targets that overlap the test period are excluded.
* **Simple baselines.** Every method is compared with a one-line volatility rule.
* **Honest statistics.** Block bootstrap for Sharpe differences, White's reality check for multiple testing, and
  Newey-West errors for overlapping forecasts.
* **Decision log.** Everything decided after seeing results is listed in [METHODOLOGY.md](METHODOLOGY.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

pytest -q -n auto                       # 42 tests
python vol_forecast.py                  # volatility comparison, offline, from committed data
python run_pipeline.py --source real    # full study, downloads data, about 15 min
python nowcast.py --refresh             # today's regime
```

On Windows, `powershell -ExecutionPolicy Bypass -File setup.ps1` does the whole setup.
More scripts: `robustness.py` (random seeds and number of regimes) and `vol_target.py` (position sizing).

## Code

```
src/regimes/
  data.py, features.py       download and clean data, five causal features
  models.py, hmm_numpy.py    the models behind one interface, and the causal HMM filter
  walkforward.py             quarterly refits and labelling
  volatility.py              GJR-GARCH, HAR, EWMA, QLIKE and Diebold-Mariano, written from scratch
  backtest.py, sizing.py     Indian costs, execution lag, bootstrap, reality check
  evaluation.py, informativeness.py, nowcast.py, plots.py, synthetic.py
tests/                       lookahead, leakage, accounting and model-recovery tests
docs/report/                 builds the PDF report from the committed results
results/real/                every table and figure quoted above
```

Read more: [plain-language report (PDF)](docs/Project_Report.pdf) ·
[methodology and weaknesses](METHODOLOGY.md) · [notebook](notebooks/results_walkthrough.ipynb)

## Limitations

* Only about two real crises fall in the test period, so conclusions about crises rest on little evidence.
* The stock list is today's, which favours survivors. Stocks are used only for correlation and volume, and only the
  index is traded.
* Only daily closes are used. Intraday data would sharpen the volatility comparison.
* The index excludes dividends, which slightly understates buy-and-hold.

*Research project, not investment advice.*

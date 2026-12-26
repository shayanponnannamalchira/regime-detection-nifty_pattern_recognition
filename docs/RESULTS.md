# Detailed results

Full tables behind the [README](../README.md). All out-of-sample unless marked descriptive.

## Findings and evidence (out-of-sample, 2012-01 → 2026-12)

| # | Finding | Evidence |
|---|---|---|
| 1 | **The regimes are real and interpretable.** The HMM's three states have annualised vol ≈ 10% / 15% / 33% and average cross-stock correlation 0.17 / 0.27 / 0.37 ("diversification disappears" in the turbulent state). | `hmm_feature_profile.csv` |
| 2 | **They line up with known stress, out-of-sample.** The HMM labels 77% of COVID-2020 days and 77% of the 2022 Fed/war sell-off as turbulent, and **0%** of calm 2017 (control). Every method scores 0% on the control. | `events_oos.csv` |
| 3 | **They forecast risk.** After a *turbulent* label, realised vol over the next 21 days averages 21-26% for HMM, GMM and K-means (16% for the LSTM-AE) vs 12-13% after *calm*. For the HMM, the chance of a >5% drawdown within a month is 22.5% vs 14.5%. | `regime_forward_outcomes.csv` |
| 4 | **But mostly by re-discovering volatility clustering.** Controlling for today's realised vol, only K-means' label adds significant information about next-month vol (F-test p = 0.001, R² 0.29 → 0.35). HMM, GMM and AE do not (p = 0.16-0.39). Out-of-sample this gain is small and recent returns explain it ([README](../README.md#does-it-hold-in-other-countries)). | `incremental_vol_test.csv` |
| 5 | **They do not beat buy-and-hold on risk-adjusted return.** **0 of 8** ML strategies has a Sharpe-difference CI above zero. The best one (LSTM-AE, Sharpe 0.61 vs 0.48, CI [-0.18, +0.49]) **turns out to be seed luck**: across 5 seeds it averages 0.45. HMM and GMM are reproducible at 0.49-0.54. | `bootstrap_sharpe_diff.csv`, [robustness](#robustness-to-random-seed-and-k) |
| 6 | **The drawdown reduction is one event.** All four `risk_off_top` strategies cut max drawdown from -38% to -22..-26% at about the same CAGR, **but all of it comes from March 2020.** Outside 2020 there is no consistent benefit: their worst drawdowns were -22% to -26% in 2012-19 (buy-and-hold -22.5%) and -14% to -21% in 2021-26 (buy-and-hold -17.2%). The one-line vol filter got the same 2020 protection (-15.5%). | see [Drawdown by period](#drawdown-by-period) |
| 7 | **Returns after turbulent labels tend to be higher, but the evidence is weak.** The gap over other days is positive for HMM, GMM and K-means and slightly negative for the autoencoder. Only GMM's is significant (t = 4.3; HMM 1.3, K-means 1.6), and it rests on 14 separate turbulent spells. Leaving during turbulence can therefore miss the rebound. | `turbulent_returns.csv` |

## What the regimes look like

| HMM (descriptive) | calm (0) | transitional (1) | turbulent (2) |
|---|---|---|---|
| annualised realised vol | 10.0% | 15.2% | 32.8% |
| avg pairwise stock correlation | 0.17 | 0.27 | 0.37 |
| volume vs normal (log) | +0.14 | +0.11 | +0.23 |
| 21-day return | +1.9% | +0.9% | -2.6% |
| share of out-of-sample days | 50% | 43% | 7% |
| mean spell length (out-of-sample) | 61 days | 37 days | 24 days |

The HMM switches **5.7 times a year** out-of-sample vs 10-14 for the per-day classifiers (GMM, K-means, AE, VolQ): the transition matrix makes it the most stable method by far.

![What happens after each label](../results/real/figures/forward_outcomes.png)

## Headline backtest

Out-of-sample 2012-01-20 → 2026-12-11. Futures-style Indian costs (STT 0.05% on sells, stamp duty, exchange and SEBI fees, 2 bp slippage), signal at close *t*, trade at close *t+1*. Cash earns 5%.

| strategy | CAGR | Sharpe | Max DD | time in market | trades/yr | Sharpe − B&H [95% CI] |
|---|---|---|---|---|---|---|
| **Buy & hold** | 11.6% | 0.48 | -38.4% | 100% | 0.1 | |
| 200-day trend filter | 7.2% | 0.26 | -22.0% | 76% | 8.8 | -0.22 [-0.62, +0.19] |
| Vol filter (one-liner) | 10.4% | 0.44 | -22.9% | 95% | 1.5 | -0.04 [-0.25, +0.21] |
| VolQ regime baseline | 8.8% | 0.36 | -22.3% | 87% | 3.4 | -0.12 [-0.40, +0.17] |
| HMM · risk-off in turbulent | 10.9% | 0.49 | -25.4% | 93% | 1.5 | +0.01 [-0.25, +0.28] |
| GMM · risk-off in turbulent | 11.1% | 0.49 | -22.2% | 96% | 1.9 | +0.01 [-0.20, +0.25] |
| K-means · risk-off in turbulent | 10.6% | 0.46 | -25.8% | 95% | 6.8 | -0.02 [-0.29, +0.28] |
| LSTM-AE · risk-off in turbulent | 12.5% | 0.61* | -22.5% | 84% | 3.7 | +0.13 [-0.18, +0.49] |

\* seed 42; mean over 5 seeds is 0.45 (see robustness below).

![Equity curves](../results/real/figures/equity_curves.png)

Results are stable across cost assumptions (gross, futures, 5 bp slippage, cash-delivery STT) and execution lag (same close vs next close): see the robustness table in [`results/real/summary.md`](../results/real/summary.md). The data-driven `train_mean` rule (hold a regime only if its training-window return was positive) is worse than the pre-specified rule for every method, which is the overfitting you'd expect from a more flexible mapping.

### Drawdown by period

| max drawdown | Buy & hold | HMM | GMM | K-means | AE | Vol filter |
|---|---|---|---|---|---|---|
| 2012-2019 | -22.5% | -25.4% | -22.2% | -25.8% | -22.5% | -22.9% |
| 2020 | **-38.4%** | -15.5% | -15.5% | -10.5% | -9.4% | -15.5% |
| 2021-2026 | -17.2% | -16.8% | -20.5% | -20.0% | -14.2% | -21.0% |

### Robustness to random seed and K

`python robustness.py` reruns the entire walk-forward with 5 random seeds, and with K = 2, 3, 4 (`risk_off_top`, futures costs, lag 2; buy-and-hold Sharpe 0.48, max DD -38.4%).

| method | Sharpe across 5 seeds (mean, range) | max DD across seeds | verdict |
|---|---|---|---|
| HMM | 0.52 (0.49 – 0.54) | -25.4% (every seed) | stable |
| GMM | 0.50 (0.49 – 0.52) | -22.2% (every seed) | stable |
| K-means | 0.47 (0.45 – 0.49) | -25.8 … -27.5% | stable |
| **LSTM-AE** | **0.45 (0.27 – 0.62)** | **-22.1 … -40.9%** | **seed luck** |

**The autoencoder's headline Sharpe of 0.61 is not reproducible.** With other seeds it ranges 0.27 to 0.62, and on average it is *below* buy-and-hold. The default seed (42) happened to be its best draw. The HMM and GMM results do not depend on the seed. This is why the "best of 8" in the auto-verdict is treated as selection-biased.

| K | HMM | GMM | K-means | VolQ |
|---|---|---|---|---|
| 2 | 0.39 / -25% | 0.52 / -28% | 0.45 / -26% | 0.09 / -22% |
| 3 (pre-registered) | 0.49 / -25% | 0.49 / -22% | 0.46 / -26% | 0.36 / -22% |
| 4 | 0.45 / -25% | 0.49 / -23% | 0.55 / -25% | 0.44 / -23% |

(Sharpe / max drawdown.) The conclusions don't hinge on K: every variant lands near buy-and-hold's Sharpe with a much smaller (2020-driven) drawdown.

## Volatility targeting from regimes

Findings 3 and 5 suggest using regimes to size the position, not to time the market. `python vol_target.py` tests that
walk-forward: each day the HMM's filtered probabilities, pushed one step through its transition matrix, give a
volatility forecast (per-state volatility from the training block only). Exposure is training-window vol divided by
that forecast, capped at 1 (no leverage), with a 10-point no-trade band. The baseline runs the same rule on trailing
21-day realised vol, with no regimes. It runs offline from the committed `features.csv` and `index_close.csv`, which
reproduce the committed HMM labels exactly.

| strategy | CAGR | vol | Sharpe | Max DD | avg exposure | Sharpe − B&H [95% CI] |
|---|---|---|---|---|---|---|
| Buy & hold | 11.6% | 16.1% | 0.48 | -38.4% | 100% | |
| Vol target, trailing 21-day vol | 10.9% | 14.6% | 0.47 | -30.0% | 97% | -0.01 [-0.09, +0.06] |
| Vol target, HMM (seed 42) | 11.1% | 14.0% | 0.50 | -28.1% | 94% | +0.02 [-0.09, +0.13] |

Across 5 seeds the HMM version's Sharpe is 0.50-0.51 and its max drawdown -28.1% to -28.6%, so this one is stable,
unlike the autoencoder above.

This table uses the HMM's one-day-ahead forecast. The [fuller comparison](../README.md#volatility-forecasting) gives the
HMM a proper 21-day forecast and reaches the same conclusion.

**The regime forecast is the worse volatility forecast.** Against realised vol over the next 21 days, trailing vol has
correlation 0.49 and log RMSE 0.36; the HMM has 0.32 and 0.46, and overstates vol by about 26% on average. Its
slightly better Sharpe comes from holding a bit less exposure, not from forecasting better, and the interval
includes zero. This agrees with finding 4: on NIFTY 50 the regimes mostly re-describe volatility clustering.
The no-trade band has a side effect visible in the chart: exposure can sit a few points below 1 for years (2016-19)
because no later forecast moves it by more than 10 points.

![Volatility targeting](../results/real/figures/vol_target.png)

## Sanity check on synthetic data

On data from a planted 3-state Markov chain (known truth), out-of-sample:

| method | ARI vs truth | crisis recall | crisis precision |
|---|---|---|---|
| HMM | 0.20 | 0.92 | 0.34 |
| GMM | 0.26 | 0.90 | 0.46 |
| K-means | 0.33 | 0.61 | 0.48 |
| LSTM-AE | 0.13 | 0.66 | 0.39 |
| VolQ | 0.22 | 0.98 | 0.32 |

The crisis state is found reliably; calm vs choppy overlap under 21-day rolling features, which caps ARI. The vol baseline is as good as anything, foreshadowing the real-data result. This validates the code, not markets: see [`results/synthetic/summary.md`](../results/synthetic/summary.md).

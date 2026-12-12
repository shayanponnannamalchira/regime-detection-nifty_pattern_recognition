# Results summary (real)

Generated 2026-12-12 15:52 by `run_pipeline.py`. Walk-forward: expanding window, first 1000 days
for the initial fit, refit every 63 days, K = 3. Out-of-sample window starts 2012-01-20.

## Frank verdict (auto-generated from the numbers below)

* Buy-and-hold (out-of-sample window, futures-style costs, exec lag 2): Sharpe 0.48, CAGR 11.9%, max drawdown -38.4%.
* Best of the 8 ML regime strategies by Sharpe: **AE|risk_off_top** - Sharpe 0.61, CAGR 12.8%, max drawdown -22.5%.
* Sharpe difference vs buy-and-hold for that strategy: +0.13 (95% block-bootstrap CI [-0.18, +0.49]) -> **the CI includes zero: no statistically distinguishable edge in Sharpe.**
* 0 of 8 ML strategies have a bootstrap CI entirely above zero. With 8 strategies tested, expect about 0.2 to clear that bar by luck alone, so the best one is selection-biased.
* Drawdown: buy-and-hold -38.4%; regime strategies range -43.2% to -22.2%.
* Non-ML references: Trend200 Sharpe 0.26, VolFilter Sharpe 0.44, VolQ|risk_off_top Sharpe 0.36.
* Does the best ML strategy (AE|risk_off_top, Sharpe 0.61) beat the best simple non-ML rule (VolFilter, Sharpe 0.44)? **On the point estimate, yes - but** this compares the best of 8 ML strategies with the best of 3 simple rules (selection bias favours the larger pool), and the ML strategy's own CI vs buy-and-hold includes zero. Treat it as suggestive, not proven.
* Risk view: 4 of 4 pre-specified `risk_off_top` strategies cut max drawdown by more than 5 points while giving up less than 1.5 points of CAGR (HMM -25.4%, GMM -22.2%, KMeans -25.8%, AE -22.5% vs -38.4%).

## Regime today (nowcast)

**As of 2026-12-11** (NIFTY 50 close 25,922, 21-day realised vol 15.7%):

| method | regime today | days in regime |
|---|---|---|
| HMM | 1 (transitional) | 19 |
| GMM | 1 (transitional) | 28 |
| KMeans | 0 (calm) | 2 |
| AE | 0 (calm) | 22 |
| VolQ | 1 (transitional) | 4 |

HMM filtered probabilities today: calm 0%, transitional 100%, turbulent 0%. Implied by the transition matrix 21 trading days ahead: calm 14%, transitional 77%, turbulent 10%. Expected duration of the current HMM regime: 64 days.

Consensus: **transitional** (60% of methods agree).

## Do the regimes predict the future? (out-of-sample labels, next 21 trading days)

| method | regime | days | fwd_21d_ret_ann | fwd_21d_vol | P(fwd_dd<-5%) |
|---|---|---|---|---|---|
| HMM | 0 | 1817 | 0.044 | 0.125 | 0.145 |
| HMM | 1 | 1551 | 0.154 | 0.152 | 0.128 |
| HMM | 2 | 267 | 0.292 | 0.209 | 0.225 |
| GMM | 0 | 2070 | 0.065 | 0.124 | 0.130 |
| GMM | 1 | 1427 | 0.131 | 0.158 | 0.162 |
| GMM | 2 | 138 | 0.550 | 0.258 | 0.159 |
| KMeans | 0 | 2908 | 0.076 | 0.133 | 0.139 |
| KMeans | 1 | 548 | 0.212 | 0.153 | 0.144 |
| KMeans | 2 | 179 | 0.328 | 0.263 | 0.218 |
| AE | 0 | 1754 | 0.045 | 0.130 | 0.136 |
| AE | 1 | 1301 | 0.205 | 0.150 | 0.145 |
| AE | 2 | 580 | 0.087 | 0.165 | 0.166 |
| VolQ | 0 | 2249 | 0.103 | 0.123 | 0.108 |
| VolQ | 1 | 904 | 0.009 | 0.164 | 0.233 |
| VolQ | 2 | 482 | 0.328 | 0.196 | 0.145 |

Does the regime label predict next-month volatility **beyond** today's realised vol? (OLS on non-overlapping
21-day samples; F-test on the regime dummies; averaged over 5 sampling offsets)

| method | n_per_sample | R2_vol_only | R2_vol_plus_regime | R2_gain | F_pvalue_median |
|---|---|---|---|---|---|
| HMM | 173 | 0.290 | 0.306 | 0.016 | 0.160 |
| GMM | 173 | 0.290 | 0.301 | 0.010 | 0.333 |
| KMeans | 173 | 0.290 | 0.349 | 0.059 | 0.001 |
| AE | 173 | 0.290 | 0.298 | 0.007 | 0.386 |
| VolQ | 173 | 0.290 | 0.305 | 0.015 | 0.360 |

`VolQ` is built from current vol alone, so it should add ~nothing here: it is the control.

## Headline backtest - futures-style Indian costs (STT 0.05% sell), 2 bp slippage/side, exec lag 2

| strategy | CAGR | AnnVol | Sharpe | Sortino | MaxDD | Calmar | TimeInMkt | Turnover/yr | CostDrag_bps/yr |
|---|---|---|---|---|---|---|---|---|---|
| BuyHold | 0.119 | 0.161 | 0.480 | 0.664 | -0.384 | 0.311 | 1.000 | 0.069 | 0.166 |
| Trend200 | 0.074 | 0.115 | 0.256 | 0.359 | -0.220 | 0.339 | 0.757 | 9.034 | 43.290 |
| VolFilter | 0.107 | 0.141 | 0.445 | 0.626 | -0.229 | 0.466 | 0.954 | 1.586 | 7.464 |
| HMM|risk_off_top | 0.112 | 0.137 | 0.487 | 0.686 | -0.254 | 0.440 | 0.927 | 1.586 | 7.464 |
| HMM|train_mean | 0.092 | 0.147 | 0.341 | 0.466 | -0.432 | 0.213 | 0.854 | 1.862 | 8.791 |
| GMM|risk_off_top | 0.114 | 0.141 | 0.492 | 0.695 | -0.222 | 0.516 | 0.962 | 2.000 | 9.454 |
| GMM|train_mean | 0.105 | 0.153 | 0.409 | 0.564 | -0.384 | 0.272 | 0.907 | 0.759 | 3.483 |
| KMeans|risk_off_top | 0.109 | 0.140 | 0.459 | 0.644 | -0.258 | 0.421 | 0.951 | 6.966 | 33.339 |
| KMeans|train_mean | 0.099 | 0.146 | 0.386 | 0.530 | -0.384 | 0.258 | 0.807 | 1.448 | 6.801 |
| AE|risk_off_top | 0.128 | 0.133 | 0.608 | 0.862 | -0.225 | 0.569 | 0.841 | 3.793 | 18.079 |
| AE|train_mean | 0.078 | 0.150 | 0.249 | 0.340 | -0.384 | 0.202 | 0.869 | 2.276 | 10.781 |
| VolQ|risk_off_top | 0.091 | 0.129 | 0.359 | 0.502 | -0.223 | 0.406 | 0.866 | 3.517 | 16.752 |
| VolQ|train_mean | 0.087 | 0.145 | 0.313 | 0.428 | -0.339 | 0.257 | 0.825 | 7.793 | 37.319 |

## Sharpe difference vs buy-and-hold (block bootstrap, 2000 reps)

| strategy | obs_diff | ci_lo | ci_hi | p_better |
|---|---|---|---|---|
| Trend200 | -0.223 | -0.624 | 0.192 | 0.134 |
| VolFilter | -0.035 | -0.251 | 0.205 | 0.354 |
| HMM|risk_off_top | 0.007 | -0.247 | 0.275 | 0.482 |
| HMM|train_mean | -0.139 | -0.345 | 0.064 | 0.094 |
| GMM|risk_off_top | 0.012 | -0.195 | 0.247 | 0.493 |
| GMM|train_mean | -0.071 | -0.237 | 0.090 | 0.198 |
| KMeans|risk_off_top | -0.021 | -0.290 | 0.279 | 0.387 |
| KMeans|train_mean | -0.094 | -0.327 | 0.161 | 0.226 |
| AE|risk_off_top | 0.129 | -0.175 | 0.491 | 0.728 |
| AE|train_mean | -0.231 | -0.449 | -0.038 | 0.010 |
| VolQ|risk_off_top | -0.121 | -0.401 | 0.174 | 0.198 |
| VolQ|train_mean | -0.167 | -0.415 | 0.055 | 0.070 |

## Robustness: Sharpe by cost profile and execution lag

| strategy | cash_delivery / lag1 | cash_delivery / lag2 | futures / lag1 | futures / lag2 | futures_slip5 / lag1 | futures_slip5 / lag2 | gross / lag1 | gross / lag2 |
|---|---|---|---|---|---|---|---|---|
| AE|risk_off_top | 0.610 | 0.580 | 0.630 | 0.610 | 0.620 | 0.600 | 0.640 | 0.620 |
| AE|train_mean | 0.200 | 0.240 | 0.210 | 0.250 | 0.210 | 0.240 | 0.220 | 0.260 |
| BuyHold | 0.480 | 0.480 | 0.480 | 0.480 | 0.480 | 0.480 | 0.480 | 0.480 |
| GMM|risk_off_top | 0.480 | 0.480 | 0.490 | 0.490 | 0.480 | 0.490 | 0.490 | 0.500 |
| GMM|train_mean | 0.410 | 0.400 | 0.410 | 0.410 | 0.410 | 0.410 | 0.410 | 0.410 |
| HMM|risk_off_top | 0.490 | 0.480 | 0.500 | 0.490 | 0.500 | 0.480 | 0.510 | 0.490 |
| HMM|train_mean | 0.330 | 0.330 | 0.340 | 0.340 | 0.330 | 0.340 | 0.340 | 0.350 |
| KMeans|risk_off_top | 0.370 | 0.420 | 0.420 | 0.460 | 0.400 | 0.440 | 0.440 | 0.480 |
| KMeans|train_mean | 0.330 | 0.380 | 0.340 | 0.390 | 0.340 | 0.380 | 0.350 | 0.390 |
| Trend200 | 0.140 | 0.190 | 0.210 | 0.260 | 0.190 | 0.230 | 0.250 | 0.290 |
| VolFilter | 0.410 | 0.440 | 0.420 | 0.440 | 0.420 | 0.440 | 0.430 | 0.450 |
| VolQ|risk_off_top | 0.260 | 0.340 | 0.290 | 0.360 | 0.280 | 0.350 | 0.300 | 0.370 |
| VolQ|train_mean | 0.260 | 0.270 | 0.300 | 0.310 | 0.290 | 0.300 | 0.330 | 0.340 |

## Out-of-sample regime stability (walk-forward labels)

|  | share_of_days | n_spells | mean_duration_days | median_duration_days |
|---|---|---|---|---|
| HMM R0 | 0.497 | 30 | 60.567 | 32.500 |
| HMM R1 | 0.430 | 42 | 37.405 | 23.500 |
| HMM R2 | 0.073 | 11 | 24.364 | 14.000 |
| GMM R0 | 0.566 | 88 | 23.523 | 5.500 |
| GMM R1 | 0.396 | 102 | 14.196 | 4.500 |
| GMM R2 | 0.038 | 14 | 9.857 | 3.000 |
| KMeans R0 | 0.797 | 71 | 41.042 | 4.000 |
| KMeans R1 | 0.154 | 76 | 7.408 | 4.000 |
| KMeans R2 | 0.049 | 50 | 3.580 | 2.000 |
| AE R0 | 0.484 | 59 | 30.017 | 14.000 |
| AE R1 | 0.357 | 65 | 20.077 | 13.000 |
| AE R2 | 0.159 | 27 | 21.481 | 15.000 |
| VolQ R0 | 0.615 | 70 | 32.129 | 5.000 |
| VolQ R1 | 0.251 | 94 | 9.777 | 5.500 |
| VolQ R2 | 0.133 | 25 | 19.520 | 20.000 |

Regime switches per year (out-of-sample): HMM 5.7, GMM 14.0, KMeans 13.5, AE 10.3, VolQ 13.0

## Agreement between methods - adjusted Rand index (out-of-sample)

|  | HMM | GMM | KMeans | AE | VolQ |
|---|---|---|---|---|---|
| HMM | 1.000 | 0.590 | 0.240 | 0.170 | 0.340 |
| GMM | 0.590 | 1.000 | 0.300 | 0.180 | 0.490 |
| KMeans | 0.240 | 0.300 | 1.000 | 0.160 | 0.400 |
| AE | 0.170 | 0.180 | 0.160 | 1.000 | 0.160 |
| VolQ | 0.340 | 0.490 | 0.400 | 0.160 | 1.000 |

## Event alignment: % of days in the most turbulent regime

Out-of-sample (NaN = event lies inside the initial training window, so no out-of-sample labels exist):

|  | GFC 2008 | COVID 2020 | Fed/War 2022 | Calm 2017 |
|---|---|---|---|---|
| HMM |  | 0.770 | 0.770 | 0.000 |
| GMM |  | 0.770 | 0.260 | 0.000 |
| KMeans |  | 0.660 | 0.320 | 0.000 |
| AE |  | 0.950 | 0.850 | 0.000 |
| VolQ |  | 0.890 | 0.720 | 0.000 |

Descriptive full-sample fit (in-sample, includes 2008):

|  | GFC 2008 | COVID 2020 | Fed/War 2022 | Calm 2017 |
|---|---|---|---|---|
| HMM | 1.000 | 0.910 | 0.770 | 0.000 |
| GMM | 1.000 | 0.770 | 0.190 | 0.000 |
| KMeans | 0.670 | 0.700 | 0.370 | 0.000 |
| AE | 0.610 | 0.200 | 0.920 | 0.090 |
| VolQ | 1.000 | 0.910 | 0.890 | 0.000 |
| Spectral | 1.000 | 1.000 | 0.970 | 0.000 |

## Model selection (full sample; descriptive)

| K | BIC_HMM | BIC_GMM | sil_KMeans | sil_GMM | sil_HMM |
|---|---|---|---|---|---|
| 2 | 55556.501 | 59510.329 | 0.292 | 0.378 | 0.255 |
| 3 | 50705.985 | 57597.908 | 0.254 | 0.170 | 0.134 |
| 4 | 47542.939 | 56870.102 | 0.191 | 0.178 | 0.106 |
| 5 | 45590.388 | 56250.891 | 0.197 | 0.173 | 0.068 |
| 6 | 43934.528 | 55818.594 | 0.184 | 0.155 | 0.092 |

## Feature means per HMM regime (descriptive fit)

|  | ret_5d | ret_21d | log_rv_21 | vol_shift | avg_corr |
|---|---|---|---|---|---|
| 0 | 0.004 | 0.019 | -2.298 | 0.141 | 0.166 |
| 1 | 0.002 | 0.009 | -1.886 | 0.105 | 0.265 |
| 2 | -0.003 | -0.026 | -1.114 | 0.232 | 0.369 |

## Run metadata

See `run_meta.json`. HMM backend: hmmlearn; AE backend: torch.

## Data quality

* index_first_date: 2007-09-17
* index_last_date: 2026-12-11
* index_trading_days: 4719
* calendar_gaps_over_5_days: 1
* largest_up_day: +17.74% on 2009-05-18
* largest_down_day: -12.98% on 2020-03-23
* constituents_requested: 54
* constituents_kept: 47
* stock_price_missing_share: 0.00027953993137745556
* stock_volume_missing_share: 0.0034987578507887983
* known_genuine_jumps: {'2009-05-18': 'General-election result: NIFTY +17.7%, trading halted twice on upper circuit'}

## Robustness to random seed (written by robustness.py)

Sharpe of `risk_off_top` by seed (futures costs, lag 2; buy-and-hold 0.48):

| seed | AE | GMM | HMM | KMeans |
|---|---|---|---|---|
| 1 | 0.62 | 0.50 | 0.52 | 0.49 |
| 2 | 0.27 | 0.50 | 0.52 | 0.45 |
| 3 | 0.35 | 0.50 | 0.54 | 0.46 |
| 4 | 0.39 | 0.52 | 0.54 | 0.47 |
| 42 | 0.61 | 0.49 | 0.49 | 0.46 |

The AE's headline Sharpe (seed 42) is its best draw; across seeds it averages below buy-and-hold. HMM/GMM are seed-stable.

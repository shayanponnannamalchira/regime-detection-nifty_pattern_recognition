# Results summary (synthetic)

**SYNTHETIC DATA - these numbers validate the code, not markets.**

Generated 2026-12-12 15:58 by `run_pipeline.py`. Walk-forward: expanding window, first 1000 days
for the initial fit, refit every 126 days, K = 3. Out-of-sample window starts 2011-10-13.

## Frank verdict (auto-generated from the numbers below)

* Buy-and-hold (out-of-sample window, futures-style costs, exec lag 2): Sharpe 0.01, CAGR 3.6%, max drawdown -41.3%.
* Best of the 8 ML regime strategies by Sharpe: **AE|risk_off_top** - Sharpe 0.50, CAGR 11.4%, max drawdown -23.9%.
* Sharpe difference vs buy-and-hold for that strategy: +0.49 (95% block-bootstrap CI [+0.02, +1.06]) -> the CI excludes zero on the positive side.
* 1 of 8 ML strategies have a bootstrap CI entirely above zero (AE|risk_off_top). With 8 strategies tested, expect about 0.2 to clear that bar by luck alone, so the best one is selection-biased.
* Drawdown: buy-and-hold -41.3%; regime strategies range -34.7% to -22.6%.
* Non-ML references: Trend200 Sharpe -0.04, VolFilter Sharpe 0.30, VolQ|risk_off_top Sharpe 0.61.
* Does the best ML strategy (AE|risk_off_top, Sharpe 0.50) beat the best simple non-ML rule (VolQ|risk_off_top, Sharpe 0.61)? **No.** A regime model only earns its complexity if it beats these simple rules.
* Risk view: 4 of 4 pre-specified `risk_off_top` strategies cut max drawdown by more than 5 points while giving up less than 1.5 points of CAGR (HMM -22.6%, GMM -23.7%, KMeans -25.8%, AE -23.9% vs -41.3%).

## Regime today (nowcast)

**As of 2019-12-20** (NIFTY 50 close 9,746, 21-day realised vol 18.4%):

| method | regime today | days in regime |
|---|---|---|
| HMM | 2 (turbulent) | 20 |
| GMM | 1 (transitional) | 4 |
| KMeans | 2 (turbulent) | 20 |
| AE | 1 (transitional) | 49 |
| VolQ | 2 (turbulent) | 15 |

HMM filtered probabilities today: calm 0%, transitional 1%, turbulent 99%. Implied by the transition matrix 21 trading days ahead: calm 7%, transitional 36%, turbulent 57%. Expected duration of the current HMM regime: 33 days.

Consensus: **turbulent** (60% of methods agree).

## Do the regimes predict the future? (out-of-sample labels, next 21 trading days)

| method | regime | days | fwd_21d_ret_ann | fwd_21d_vol | P(fwd_dd<-5%) |
|---|---|---|---|---|---|
| HMM | 0 | 891 | 0.093 | 0.123 | 0.109 |
| HMM | 1 | 587 | 0.061 | 0.151 | 0.189 |
| HMM | 2 | 638 | -0.053 | 0.197 | 0.296 |
| GMM | 0 | 1009 | 0.080 | 0.124 | 0.111 |
| GMM | 1 | 646 | 0.151 | 0.155 | 0.164 |
| GMM | 2 | 461 | -0.205 | 0.215 | 0.388 |
| KMeans | 0 | 1282 | 0.083 | 0.130 | 0.126 |
| KMeans | 1 | 525 | -0.052 | 0.177 | 0.276 |
| KMeans | 2 | 309 | 0.016 | 0.211 | 0.291 |
| AE | 0 | 1206 | 0.123 | 0.142 | 0.137 |
| AE | 1 | 496 | 0.027 | 0.137 | 0.159 |
| AE | 2 | 414 | -0.189 | 0.206 | 0.370 |
| VolQ | 0 | 732 | 0.112 | 0.119 | 0.074 |
| VolQ | 1 | 662 | 0.070 | 0.143 | 0.165 |
| VolQ | 2 | 722 | -0.061 | 0.197 | 0.324 |

Does the regime label predict next-month volatility **beyond** today's realised vol? (OLS on non-overlapping
21-day samples; F-test on the regime dummies; averaged over 5 sampling offsets)

| method | n_per_sample | R2_vol_only | R2_vol_plus_regime | R2_gain | F_pvalue_median |
|---|---|---|---|---|---|
| HMM | 100 | 0.185 | 0.197 | 0.012 | 0.620 |
| GMM | 100 | 0.185 | 0.213 | 0.028 | 0.418 |
| KMeans | 100 | 0.185 | 0.222 | 0.037 | 0.217 |
| AE | 100 | 0.185 | 0.197 | 0.011 | 0.760 |
| VolQ | 100 | 0.185 | 0.207 | 0.022 | 0.393 |

`VolQ` is built from current vol alone, so it should add ~nothing here: it is the control.

## Headline backtest - futures-style Indian costs (STT 0.05% sell), 2 bp slippage/side, exec lag 2

| strategy | CAGR | AnnVol | Sharpe | Sortino | MaxDD | Calmar | TimeInMkt | Turnover/yr | CostDrag_bps/yr |
|---|---|---|---|---|---|---|---|---|---|
| BuyHold | 0.036 | 0.173 | 0.012 | 0.016 | -0.413 | 0.088 | 1.000 | 0.118 | 0.284 |
| Trend200 | 0.038 | 0.121 | -0.036 | -0.049 | -0.368 | 0.103 | 0.636 | 8.026 | 38.606 |
| VolFilter | 0.083 | 0.130 | 0.303 | 0.434 | -0.266 | 0.312 | 0.782 | 4.839 | 22.994 |
| HMM|risk_off_top | 0.079 | 0.116 | 0.296 | 0.429 | -0.226 | 0.351 | 0.693 | 6.374 | 30.658 |
| HMM|train_mean | 0.063 | 0.123 | 0.162 | 0.231 | -0.247 | 0.255 | 0.722 | 5.666 | 27.251 |
| GMM|risk_off_top | 0.098 | 0.122 | 0.426 | 0.620 | -0.237 | 0.413 | 0.779 | 8.852 | 42.297 |
| GMM|train_mean | 0.097 | 0.117 | 0.429 | 0.616 | -0.237 | 0.408 | 0.747 | 10.269 | 49.110 |
| KMeans|risk_off_top | 0.069 | 0.142 | 0.198 | 0.273 | -0.258 | 0.268 | 0.855 | 11.685 | 55.923 |
| KMeans|train_mean | 0.060 | 0.135 | 0.142 | 0.193 | -0.347 | 0.174 | 0.721 | 14.164 | 68.129 |
| AE|risk_off_top | 0.114 | 0.137 | 0.504 | 0.735 | -0.239 | 0.478 | 0.806 | 2.951 | 13.910 |
| AE|train_mean | 0.076 | 0.150 | 0.237 | 0.336 | -0.277 | 0.273 | 0.886 | 2.007 | 9.368 |
| VolQ|risk_off_top | 0.115 | 0.109 | 0.608 | 0.889 | -0.248 | 0.463 | 0.656 | 6.374 | 30.658 |
| VolQ|train_mean | 0.115 | 0.109 | 0.608 | 0.889 | -0.248 | 0.463 | 0.656 | 6.374 | 30.658 |

## Sharpe difference vs buy-and-hold (block bootstrap, 500 reps)

| strategy | obs_diff | ci_lo | ci_hi | p_better |
|---|---|---|---|---|
| Trend200 | -0.048 | -0.598 | 0.534 | 0.412 |
| VolFilter | 0.292 | -0.141 | 0.835 | 0.882 |
| HMM|risk_off_top | 0.285 | -0.274 | 0.899 | 0.836 |
| HMM|train_mean | 0.151 | -0.389 | 0.730 | 0.706 |
| GMM|risk_off_top | 0.414 | -0.149 | 1.007 | 0.914 |
| GMM|train_mean | 0.417 | -0.158 | 1.100 | 0.900 |
| KMeans|risk_off_top | 0.186 | -0.278 | 0.551 | 0.804 |
| KMeans|train_mean | 0.130 | -0.304 | 0.535 | 0.740 |
| AE|risk_off_top | 0.493 | 0.015 | 1.065 | 0.978 |
| AE|train_mean | 0.225 | -0.123 | 0.703 | 0.848 |
| VolQ|risk_off_top | 0.597 | 0.020 | 1.325 | 0.976 |
| VolQ|train_mean | 0.597 | 0.020 | 1.325 | 0.976 |

## Robustness: Sharpe by cost profile and execution lag

| strategy | cash_delivery / lag1 | cash_delivery / lag2 | futures / lag1 | futures / lag2 | futures_slip5 / lag1 | futures_slip5 / lag2 | gross / lag1 | gross / lag2 |
|---|---|---|---|---|---|---|---|---|
| AE|risk_off_top | 0.450 | 0.490 | 0.470 | 0.500 | 0.470 | 0.500 | 0.480 | 0.510 |
| AE|train_mean | 0.180 | 0.230 | 0.190 | 0.240 | 0.190 | 0.230 | 0.200 | 0.240 |
| BuyHold | 0.020 | 0.010 | 0.020 | 0.010 | 0.020 | 0.010 | 0.020 | 0.010 |
| GMM|risk_off_top | 0.360 | 0.370 | 0.420 | 0.430 | 0.400 | 0.400 | 0.450 | 0.460 |
| GMM|train_mean | 0.340 | 0.360 | 0.410 | 0.430 | 0.380 | 0.400 | 0.450 | 0.470 |
| HMM|risk_off_top | 0.440 | 0.250 | 0.490 | 0.300 | 0.470 | 0.280 | 0.520 | 0.320 |
| HMM|train_mean | 0.290 | 0.120 | 0.330 | 0.160 | 0.310 | 0.150 | 0.350 | 0.180 |
| KMeans|risk_off_top | -0.030 | 0.130 | 0.040 | 0.200 | 0.010 | 0.170 | 0.070 | 0.240 |
| KMeans|train_mean | 0.090 | 0.060 | 0.180 | 0.140 | 0.150 | 0.110 | 0.230 | 0.190 |
| Trend200 | 0.100 | -0.090 | 0.150 | -0.040 | 0.130 | -0.060 | 0.180 | -0.000 |
| VolFilter | 0.310 | 0.270 | 0.340 | 0.300 | 0.330 | 0.290 | 0.360 | 0.320 |
| VolQ|risk_off_top | 0.460 | 0.560 | 0.510 | 0.610 | 0.490 | 0.590 | 0.540 | 0.640 |
| VolQ|train_mean | 0.460 | 0.560 | 0.510 | 0.610 | 0.490 | 0.590 | 0.540 | 0.640 |

## Out-of-sample regime stability (walk-forward labels)

|  | share_of_days | n_spells | mean_duration_days | median_duration_days |
|---|---|---|---|---|
| HMM R0 | 0.417 | 15 | 59.467 | 24.000 |
| HMM R1 | 0.275 | 29 | 20.241 | 18.000 |
| HMM R2 | 0.308 | 27 | 24.370 | 20.000 |
| GMM R0 | 0.473 | 30 | 33.667 | 11.500 |
| GMM R1 | 0.307 | 50 | 13.100 | 4.500 |
| GMM R2 | 0.221 | 37 | 12.757 | 5.000 |
| KMeans R0 | 0.600 | 52 | 24.673 | 5.000 |
| KMeans R1 | 0.255 | 61 | 8.934 | 5.000 |
| KMeans R2 | 0.145 | 49 | 6.306 | 4.000 |
| AE R0 | 0.564 | 14 | 86.143 | 41.000 |
| AE R1 | 0.242 | 11 | 47.000 | 36.000 |
| AE R2 | 0.194 | 12 | 34.500 | 31.000 |
| VolQ R0 | 0.343 | 38 | 19.289 | 8.000 |
| VolQ R1 | 0.312 | 60 | 11.117 | 9.000 |
| VolQ R2 | 0.345 | 27 | 27.296 | 21.000 |

Regime switches per year (out-of-sample): HMM 8.3, GMM 13.7, KMeans 19.0, AE 4.2, VolQ 14.6

## Agreement between methods - adjusted Rand index (out-of-sample)

|  | HMM | GMM | KMeans | AE | VolQ |
|---|---|---|---|---|---|
| HMM | 1.000 | 0.590 | 0.410 | 0.250 | 0.380 |
| GMM | 0.590 | 1.000 | 0.470 | 0.270 | 0.330 |
| KMeans | 0.410 | 0.470 | 1.000 | 0.250 | 0.330 |
| AE | 0.250 | 0.270 | 0.250 | 1.000 | 0.140 |
| VolQ | 0.380 | 0.330 | 0.330 | 0.140 | 1.000 |

## Event alignment: % of days in the most turbulent regime

Out-of-sample (NaN = event lies inside the initial training window, so no out-of-sample labels exist):

|  | GFC 2008 | COVID 2020 | Fed/War 2022 | Calm 2017 |
|---|---|---|---|---|
| HMM |  |  |  | 0.190 |
| GMM |  |  |  | 0.190 |
| KMeans |  |  |  | 0.120 |
| AE |  |  |  | 0.200 |
| VolQ |  |  |  | 0.220 |

Descriptive full-sample fit (in-sample, includes 2008):

|  | GFC 2008 | COVID 2020 | Fed/War 2022 | Calm 2017 |
|---|---|---|---|---|
| HMM | 0.630 |  |  | 0.170 |
| GMM | 0.580 |  |  | 0.160 |
| KMeans | 0.490 |  |  | 0.110 |
| AE | 0.290 |  |  | 0.100 |
| VolQ | 0.810 |  |  | 0.210 |
| Spectral | 0.600 |  |  | 0.180 |

## Model selection (full sample; descriptive)

| K | BIC_HMM | BIC_GMM | sil_KMeans | sil_GMM | sil_HMM |
|---|---|---|---|---|---|
| 2 | 35674.633 | 39273.056 | 0.313 | 0.294 | 0.234 |
| 3 | 32537.882 | 37881.084 | 0.271 | 0.188 | 0.189 |
| 4 | 30306.908 | 37639.684 | 0.306 | 0.259 | 0.189 |
| 5 | 29180.922 | 37168.224 | 0.244 | 0.228 | 0.156 |
| 6 | 29125.221 | 36492.894 | 0.248 | 0.230 | 0.065 |

## Feature means per HMM regime (descriptive fit)

|  | ret_5d | ret_21d | log_rv_21 | vol_shift | avg_corr |
|---|---|---|---|---|---|
| 0 | 0.003 | 0.012 | -2.356 | 0.020 | 0.214 |
| 1 | 0.004 | 0.016 | -2.015 | -0.072 | 0.480 |
| 2 | -0.005 | -0.020 | -1.381 | 0.113 | 0.571 |

## Synthetic ground-truth recovery (planted 3-state Markov chain)

|  | ARI_descriptive | ARI_oos | crisis_recall_oos | crisis_precision_oos |
|---|---|---|---|---|
| AE | 0.082 | 0.135 | 0.661 | 0.386 |
| GMM | 0.241 | 0.259 | 0.905 | 0.464 |
| HMM | 0.241 | 0.202 | 0.917 | 0.337 |
| KMeans | 0.267 | 0.331 | 0.607 | 0.476 |
| Spectral | 0.301 |  |  |  |
| VolQ | 0.192 | 0.216 | 0.983 | 0.323 |

*Recovery of planted regimes is a code/method sanity check. Backtest numbers on synthetic data are meaningless (the planted crisis regime has negative drift by construction).*

## Run metadata

See `run_meta.json`. HMM backend: hmmlearn; AE backend: torch.

# Methodology: every design choice in plain language

Format for each choice: **what** I did, **why**, and **the weakness**.

## 1. Framing
**What:** find regimes first, judge them by pattern quality (stability, agreement, event alignment), then use trading only as a test of whether they carry information.
**Why:** there is no ground truth for "regime". A strategy P&L is a noisy, overfit-prone way to judge a clustering, so it is secondary.
**Weakness:** "interpretable and stable" is partly subjective.

## 2. Data
**What:** `^NSEI` index plus current NIFTY 50 constituents (split/dividend adjusted), from 2007-09-17 (start of Yahoo's index history). Keep constituents with at least 90% history.
**Why:** longest free history; constituents give breadth/correlation information the index alone lacks.
**Weakness:** survivorship bias. Today's constituents are the winners of the period. Mitigation: constituents are used **only for correlation and volume features, never for return levels**, and I trade only the index. Index membership history isn't freely available, so this is a limitation, not a solved problem. The 90% filter drops recent listings, which is itself a survivor filter, and it is reported in `constituent_coverage.csv`.

## 3. Features (all causal: row *t* uses data up to *t*)
| feature | why |
|---|---|
| 5d and 21d log return | direction/trend at two speeds |
| log 21d realised vol | the core regime signal; log because vol is right-skewed |
| volume shift = log(5d avg / 60d median volume), averaged across stocks | activity surges in stress; per-stock ratio so share counts/composition don't matter |
| average pairwise correlation (63d) | in crises stocks move together: diversification disappears |

**Dropped: 1-year drawdown.** On synthetic data it let the HMM latch onto a slow, path-dependent variable (still "in drawdown" months after the crisis ended) instead of volatility, and out-of-sample recovery collapsed (HMM ARI 0.01 vs 0.20 without it). I decided this on synthetic data only, before any real-data backtest. It also matches the brief (returns, vol, volume, correlation).
**Weakness:** rolling windows overlap, so consecutive rows are highly autocorrelated. Labels lag turning points by about the window length.
**Enforced by test:** features computed on truncated data equal the same rows on full data.

## 4. Models
* **Gaussian HMM (diagonal covariance).** A hidden state follows a Markov chain; each state emits features from its own Gaussian. Natural for regimes because it has *persistence built in* (the transition matrix). Diagonal covariance keeps parameters low (about 2KD+K^2) at the cost of ignoring within-state correlation between features. hmmlearn is the backend; a small numpy implementation is the fallback and is also what provides causal filtering.
* **Gaussian mixture (diagonal).** Same emission model, no time dependence: each day classified alone. Isolates "does the temporal structure of the HMM help?"
* **K-means.** Hard-assignment baseline. Assumes spherical equal-size clusters (wrong for fat-tailed finance data, which is the point of comparison).
* **Spectral clustering.** Descriptive only: sklearn has no out-of-sample `predict`, so it cannot be walk-forward.
* **Autoencoder + K-means.** Compress a 20-day window of features into a 3-number latent vector, then cluster. Torch LSTM encoder/decoder when torch is installed, otherwise an MLP autoencoder on the flattened window. It is the only method that sees *shape over time*, not just today's values. The latent space is not directly interpretable and the result depends on the random seed.
* **VolQ baseline.** Equal-frequency bins of realised vol with train-window edges. Not a model, a yardstick: if an ML method can't beat it, it has found nothing beyond volatility.

## 5. Label ordering
**What:** after each fit, regimes are renumbered by their mean realised vol in the training window (0 calmest, K-1 most turbulent).
**Why:** cluster IDs are arbitrary and change every refit (label switching). Without ordering, "regime 2" means different things in different windows and ARI/duration/event metrics are meaningless.
**Weakness:** it assumes vol is what separates regimes. If two states have near-equal vol the order is unstable (this is what happened with drawdown in the feature set).

## 6. Number of regimes
**What:** K = 3 fixed in advance (calm / transitional / turbulent). BIC and silhouette over K=2..6 are computed and reported but **not used to tune the backtest**.
**Why:** choosing K on the full sample would leak future information into a walk-forward test. Also, BIC for an HMM/GMM on financial data typically keeps falling as K grows (fat tails and autocorrelated features reward extra states), while silhouette favours small K, so they disagree and neither is decisive.
**Weakness:** K=3 is a judgement call. `--k` lets you test sensitivity; treat it as robustness, not selection.

## 6b. Descriptive vs walk-forward
Full-sample fits (Viterbi for the HMM) are **descriptive** and in-sample; they use the future and support no performance claims. Pattern-quality numbers appear for both versions so you can see how much weaker the honest out-of-sample version is.

## 7. Walk-forward
**What:** expanding window. Initial fit on 1,000 days (~4 years), refit every 63 days; labels for the next block come from the frozen model.
**Why:** each label only depends on parameters estimated from earlier data. Expanding rather than rolling because regimes are rare (a crisis needs to stay in the training set).
**Weakness:** the first 4 years are never out-of-sample, so 2008 is in-sample. Quarterly refit is a choice.
**Tested:** corrupt all data after row *q*; labels before *q* must be unchanged, for every method.

## 8. Causal HMM filtering (the subtle one)
Viterbi / `predict_proba` use the whole sequence, so the state at day *t* depends on days after *t*. That is lookahead. I use only the **forward recursion**: P(state_t | x_1..x_t). It works with hmmlearn parameters too. Tested: labels for the first *t* rows are identical whether or not later rows exist.

## 9. Scalers and calibration use training data only
The standardiser is fit on the training window. The "train_mean" rule drops the last training row because its next-day return is the first test day (tested).

## 10. Strategy rules
* `risk_off_top`: invested unless the most turbulent regime is active. No fitted parameters, decided in advance.
* `train_mean`: invested in a regime only if its mean next-day return in the training window was positive. Flexible, so more overfit-prone.
* Long-only, one asset, exposure 0 or 1, cash earns 5%.
**Why so simple:** every extra knob (thresholds, sizing, smoothing) is another way to overfit. The question is whether regimes carry information, not whether I can engineer a P&L.

## 11. Timing and costs
* Signal at close *t*; **default execution at close t+1** (lag 2). Lag 1 (same close) is reported as robustness.
* Cost stacks per side in bps: **futures** = STT 0.05% on sells (the Budget 2026-27 rate effective April 2026; it was 0.02% before) + stamp 0.002% on buys + exchange charge ~0.002% + SEBI fee, plus slippage. **Cash delivery** = STT 0.1% each side + stamp 0.015% on buys + charges (a deliberately harsh upper bound). Slippage 2 bp per side (5 bp as a stress case). Brokerage is negligible on index-sized flat-fee orders. Verify rates before relying on them; they change.
* Applying today's STT to 2011-2024 overstates historical costs (conservative).
* **Futures rolls are not in the headline table.** A monthly roll costs about 9.6 bp, or 1.2% a year when fully invested. `roll_costs.csv` repeats the comparison with it: all Sharpe ratios fall by about 0.08 and the gaps to buy-and-hold stay within 0.02.
* CAGR uses calendar years. Volatility and Sharpe use the usual 252-day convention, and cash accrues at 5% per 252 trading days, which is about 4.9% a calendar year because NSE trades about 246 days.
* All strategies, including buy-and-hold, start in cash and pay entry costs.

## 12. Benchmarks and statistics
* **Buy-and-hold**, **200-day trend filter**, **vol filter** (cash when 21d vol exceeds its expanding 80th percentile), **VolQ**. The key question is not "does it beat buy-and-hold" but "does it beat a one-line rule".
* **Block bootstrap** (21-day blocks, paired days) of Sharpe(strategy) - Sharpe(buy-and-hold). A point estimate of Sharpe on ~14 years is very noisy; the CI shows whether any edge is distinguishable from zero.
* Multiple testing: 8 ML strategies were evaluated, so the best one is selection-biased. The report states how many would clear the bar by luck.
* **White's reality check** puts a p-value on that: all 8 strategies are resampled on the same blocks, and the best observed Sharpe difference is compared with the best one luck produces.

## 12b. Volatility forecast comparison (`volatility.py`)
**What:** walk-forward forecasts of the variance of the next 21 days from trailing variance, EWMA (lambda 0.94), GJR-GARCH(1,1), the HMM alone, HAR, HAR plus the HMM's filtered probabilities, and HAR plus K-means dummies. All refit on the schedule of section 7.
**Why:** the F-test in `informativeness.py` is in-sample and controls for one volatility measure. HAR+HMM against HAR asks the same question out-of-sample, against a model that already uses volatility at three horizons.
**Loss:** QLIKE, because it ranks forecasts correctly even though realised variance is a noisy measure of true variance (Patton 2011).
**Test:** Diebold-Mariano with a Newey-West variance (42 lags), because 21-day targets overlap.
**Leakage trap:** the last 21 training rows have targets that extend into the test block. They are excluded (tested).
**Weaknesses:** (1) Only daily closes, so realised variance is noisy and HAR uses 5/21/63 days instead of the usual 1/5/22. (2) HAR is nested in HAR+HMM, so if regimes add nothing the bigger model is expected to score slightly worse from estimation noise. The result therefore reads "no gain", not "regimes are harmful". (3) GJR-GARCH and HAR over-forecast volatility on average (18% and 14%, in logs); no bias correction was added after seeing this.

## 12c. Extension: India VIX and five other markets
**This section was committed before either study was run.** The git history shows it.

**India VIX.** It is the volatility priced into NIFTY options, so it contains what traders expect, not just what has happened. Three models are added to 12b: HAR+VIX (log VIX as a fourth regressor), HAR+VIX+KMeans, and an equal-weight average of GJR-GARCH and HAR+VIX. Weights are not fitted. Gaps in the VIX series are filled with the last value, for at most 5 days.
* Question 1: does HAR+VIX beat HAR?
* Question 2: does K-means still add anything once VIX is included? The test is against HAR+VIX.

**Other markets.** On the NIFTY, HAR+KMeans beat HAR with p = 0.07, which is neither a finding nor nothing. New data can settle it. The contest is repeated on the S&P 500, FTSE 100, DAX, Nikkei 225 and Hang Seng with the same dates and settings, using only the features an index provides by itself (5-day return, 21-day return, 21-day volatility).
* Question 3: do K-means or HMM regimes improve HAR in the five markets not used so far? One pooled Diebold-Mariano test per method, on losses averaged across markets by date, because crises hit all markets at once.

All results are reported whichever way they come out.

**Results.**
* Question 1: yes. HAR+VIX has 15% lower loss than HAR (p = 0.003), and it holds without 2020 (p = 0.001). The equal-weight average has the lowest loss (0.224), but its lead over HAR+VIX is not significant (p = 0.60).
* Question 2: no (p = 0.33).
* Question 3: K-means yes (p = 0.019, or 0.037 after correcting for testing two methods), HMM no (p = 0.33).

**A check added afterwards.** K-means sees 5-day and 21-day returns and HAR does not, and volatility is known to rise after falls (the leverage effect). So HAR+returns was added as a control. It does at least as well as HAR+KMeans on average, and adding K-means on top of it gives nothing (p = 0.34 in the five markets). The K-means gain is real, but it is the leverage effect and not evidence for regimes.
**Weakness:** the six markets share global crises, so they are less than six independent tests. Pooling by date accounts for this.

## 13. Bias checklist
| risk | what I did | residual risk |
|---|---|---|
| lookahead in features | causal windows + truncation test | low |
| lookahead in HMM labels | forward filter only + test | low |
| leakage via scaling/clustering | fit on train only + test | low |
| leakage via regime->exposure map | train rows only, last row dropped + test | low |
| execution lookahead | 1-day delay default, lag semantics tested | low |
| label switching | order by train vol | medium if states have similar vol |
| overfitting | fixed K, pre-specified rule, bootstrap CI, simple baselines | medium: 8 strategies, one path |
| survivorship | constituents only for structure features; trade the index | medium: not eliminated |
| costs | Indian stack, slippage stress, lag test | low-medium |

## 14. Decisions made after looking at data (full log)
1. Dropped `dd_252` after seeing synthetic recovery (see 3).
2. Added the VolQ baseline after seeing that on synthetic data a plain vol rule matched the ML methods.
Before the first real-data run (December 2026):
3. Replaced `TATAMOTORS.NS` (delisted after the Oct-2025 demerger) with `TMPV.NS`, which carries the old history, and added four recent entrants (all dropped by the coverage filter). Made the loader retry symbols that fail in batch mode.
4. Wrote the forward-outcome / incremental-information tests (`informativeness.py`) and the nowcast. These add analyses; they change no model, feature or rule.

After seeing the first real-data results (logged because it matters):
5. Reworded the auto-verdict line comparing the best ML strategy with the best simple rule. It printed a bold "Yes", which overstated a best-of-8 vs best-of-3 comparison with a CI that includes zero. **Presentation only: no number changed.**
6. Added `robustness.py` (seed and K sensitivity) because the top strategy turned out to be the autoencoder, the most seed-sensitive method. This is a check on the headline, not a tuning step: nothing in the main configuration was changed in response.
7. Split max drawdown by sub-period after noticing in the equity chart that the drawdown improvement comes from a single event (2020).

8. Added the volatility forecast comparison and the reality check after seeing findings 4 and 5. The windows, horizon and loss were chosen before the first run and not changed after it. HAR+KMeans was added after the first run, because K-means is the only method that passed the in-sample test and leaving it out would have been an unfair omission.
9. Second review, after all of the above. **Corrected an error:** CAGR was annualised with 252 trading days, but NSE trades about 246, so every CAGR was overstated by 0.2 to 0.3 points (buy-and-hold 11.9% is really 11.6%). Sharpe, volatility and drawdown were not affected. Added futures roll costs, a significance test for returns after turbulent labels (the earlier text stated that finding too strongly), and a filter that drops today's unfinished price row when data is downloaded during market hours.
10. Added India VIX and five other markets. Their design was committed before the runs (section 12c). The HAR+returns control was added after seeing that K-means passed.

No model, feature, K, rule, cost or window was changed after seeing real results. The main run is therefore still a clean walk-forward test of choices fixed in advance.

## 15. Defaults at a glance
K=3 | 5 features | 21d vol, 63d correlation, 60d volume baseline | min train 1000d, refit 63d | 5 restarts | AE window 20, latent 3 | cash 5% | exec lag 2 | slippage 2bp | bootstrap 2000 x 21d blocks. All in `src/regimes/config.py`.

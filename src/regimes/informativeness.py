"""
Do the regimes carry information about the FUTURE? (pattern validation without a trading rule)

A regime label is only worth having if markets actually behave differently after each label is
issued. This module tests that directly on the out-of-sample (walk-forward) labels:

  1. regime_conditional_table : mean forward 21-day return, forward realised vol and the chance of a
                                >5% forward drawdown, split by the regime that was active on day t.
  2. incremental_vol_test      : does the regime label predict next-month volatility BEYOND what
                                today's realised volatility already tells you? OLS of forward log-vol on
                                current log-vol, with and without regime dummies, F-test on the dummies.

Overlap problem: forward 21-day windows on consecutive days share 20 days, so the observations are
heavily autocorrelated and naive p-values would be far too small. The tests therefore use
NON-OVERLAPPING samples (every h-th day). Several offsets are averaged so the result doesn't hinge on
which day the sampling grid starts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252


def forward_outcomes(px: pd.Series, h: int = 21) -> pd.DataFrame:
    """For each day t: outcomes over days t+1 .. t+h (strictly the future of t)."""
    lr = np.log(px).diff()
    fwd_ret = np.log(px.shift(-h) / px)
    # std of lr over t+1..t+h: rolling window ending at t+h, shifted back by h
    fwd_vol = lr.rolling(h).std().shift(-h) * np.sqrt(ANN)
    # worst close over t+1..t+h relative to close t
    fwd_min = px[::-1].rolling(h, min_periods=h).min()[::-1].shift(-1)
    fwd_dd = fwd_min / px - 1
    return pd.DataFrame({"fwd_ret": fwd_ret, "fwd_vol": fwd_vol, "fwd_dd": fwd_dd})


def regime_conditional_table(labels: pd.DataFrame, px: pd.Series, h: int = 21, dd_thresh: float = -0.05) -> pd.DataFrame:
    """Forward behaviour of the market conditional on the label active at day t, for every method."""
    fo = forward_outcomes(px, h).reindex(labels.index)
    rows = []
    for m in labels.columns:
        for r in sorted(int(x) for x in labels[m].unique() if x >= 0):
            sel = (labels[m] == r) & fo["fwd_vol"].notna()
            f = fo[sel]
            rows.append({
                "method": m, "regime": r, "days": int(sel.sum()),
                f"fwd_{h}d_ret_ann": f["fwd_ret"].mean() * ANN / h,
                f"fwd_{h}d_vol": f["fwd_vol"].mean(),
                f"P(fwd_dd<{dd_thresh:.0%})": float((f["fwd_dd"] < dd_thresh).mean()),
            })
    return pd.DataFrame(rows).set_index(["method", "regime"])


def turbulent_return_test(labels: pd.DataFrame, px: pd.Series, k: int, h: int = 21) -> pd.DataFrame:
    """
    Are returns after a turbulent label different from returns after any other label? Regression on a turbulent-day
    dummy with Newey-West errors (2h lags), because h-day returns on neighbouring days overlap. The number of
    separate turbulent spells is reported because it, not the number of days, is the real sample size.
    """
    y_all = (np.log(px.shift(-h) / px) * ANN / h).reindex(labels.index)
    rows = []
    for m in labels.columns:
        ok = ((labels[m] >= 0) & y_all.notna()).to_numpy()
        top = (labels[m].to_numpy() == k - 1)
        y, A = y_all.to_numpy()[ok], np.column_stack([np.ones(ok.sum()), top[ok]])
        inv = np.linalg.inv(A.T @ A)
        beta = inv @ A.T @ y
        g = A * (y - A @ beta)[:, None]
        S = g.T @ g
        for j in range(1, 2 * h + 1):
            c = g[j:].T @ g[:-j]
            S += (1 - j / (2 * h + 1)) * (c + c.T)
        t = beta[1] / np.sqrt((inv @ S @ inv)[1, 1])
        rows.append({"method": m, "turbulent_spells": int((top & ~np.r_[False, top[:-1]]).sum()),
                     "ann_return_gap": beta[1], "t": t, "p": 2 * stats.norm.sf(abs(t))})
    return pd.DataFrame(rows).set_index("method")


def _ols_rss(y: np.ndarray, X: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    return float(e @ e)


def incremental_vol_test(labels: pd.DataFrame, px: pd.Series, cur_log_vol: pd.Series, k: int, h: int = 21,
                         n_offsets: int = 5) -> pd.DataFrame:
    """
    Restricted:   log fwd_vol = a + b * log current_vol
    Unrestricted: log fwd_vol = a + b * log current_vol + sum_r c_r * 1[regime = r]   (r = 1..K-1)
    Reports the in-sample R^2 of each (volatility.py runs
    the out-of-sample version) and the F-test p-value of the regime dummies, on non-overlapping
    samples. A small p-value means the regime label knows something about next month's volatility that
    today's volatility does not.
    """
    fo = forward_outcomes(px, h).reindex(labels.index)
    y_all = np.log(fo["fwd_vol"])
    x_all = cur_log_vol.reindex(labels.index)
    out = []
    for m in labels.columns:
        r2r, r2u, pv, ns = [], [], [], []
        for off in np.linspace(0, h - 1, n_offsets).astype(int):
            idx = labels.index[off::h]
            lab = labels.loc[idx, m]
            ok = (lab >= 0) & y_all.loc[idx].notna() & x_all.loc[idx].notna()
            if ok.sum() < 30:
                continue
            y, x, lab = y_all.loc[idx][ok].to_numpy(), x_all.loc[idx][ok].to_numpy(), lab[ok].to_numpy()
            Xr = np.column_stack([np.ones_like(x), x])
            present = [r for r in range(1, k) if (lab == r).sum() > 0 and (lab != r).sum() > 0]
            if not present:
                continue
            Xu = np.column_stack([Xr] + [(lab == r).astype(float) for r in present])
            tss = float(((y - y.mean()) ** 2).sum())
            rss_r, rss_u = _ols_rss(y, Xr), _ols_rss(y, Xu)
            q, n, p = len(present), len(y), Xu.shape[1]
            F = ((rss_r - rss_u) / q) / (rss_u / (n - p))
            r2r.append(1 - rss_r / tss)
            r2u.append(1 - rss_u / tss)
            pv.append(float(stats.f.sf(F, q, n - p)))
            ns.append(n)
        if pv:
            out.append({"method": m, "n_per_sample": int(np.mean(ns)), "R2_vol_only": np.mean(r2r),
                        "R2_vol_plus_regime": np.mean(r2u), "R2_gain": np.mean(r2u) - np.mean(r2r),
                        "F_pvalue_median": float(np.median(pv))})
    return pd.DataFrame(out).set_index("method")

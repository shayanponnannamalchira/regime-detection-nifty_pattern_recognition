"""
Feature engineering.

CAUSALITY RULE: the feature in row t may only use data up to and including day t.
tests/test_features_causal.py enforces this by computing features on truncated data
and checking that the overlapping rows are identical.
"""
import numpy as np
import pandas as pd

from .config import Config
from .data import MarketData


def rolling_avg_corr(returns: pd.DataFrame, window: int) -> pd.Series:
    """
    Average pairwise correlation across stocks over a trailing window.
    High values = stocks move together (typical of crises: diversification disappears).
    """
    A = returns.to_numpy()
    out = np.full(len(A), np.nan)
    for t in range(window, len(A)):
        win = A[t - window + 1: t + 1]               # rows t-w+1 .. t  (no future rows)
        ok = ~np.isnan(win).any(axis=0)              # only stocks with a full window
        if ok.sum() < 5:
            continue
        C = np.corrcoef(win[:, ok], rowvar=False)
        iu = np.triu_indices(C.shape[0], k=1)
        out[t] = np.nanmean(C[iu])
    return pd.Series(out, index=returns.index)


def volume_shift(volume: pd.DataFrame, window: int) -> pd.Series:
    """
    Log of (5-day average volume / trailing median volume), averaged across stocks.
    Scale-free per stock, so changing index composition / share counts doesn't matter.
    """
    v5 = volume.rolling(5, min_periods=3).mean()
    med = volume.rolling(window, min_periods=window // 2).median()
    x = np.log(v5 / med).replace([np.inf, -np.inf], np.nan)
    return x.mean(axis=1)


def compute_features(data: MarketData, cfg: Config) -> pd.DataFrame:
    px = data.index_close
    logp = np.log(px)
    lr = logp.diff()

    f = pd.DataFrame(index=px.index)
    f["ret_5d"] = logp.diff(5)                                          # short-term return
    f["ret_21d"] = logp.diff(21)                                        # ~1 month trend
    rv = lr.rolling(cfg.rv_window).std() * np.sqrt(252)                 # annualised realized vol
    f["log_rv_21"] = np.log(rv + 1e-6)                                  # log: vol is right-skewed
    f["vol_shift"] = volume_shift(data.stock_volume, cfg.volume_window)
    f["avg_corr"] = rolling_avg_corr(np.log(data.stock_close).diff(), cfg.corr_window)
    f["dd_252"] = px / px.rolling(cfg.dd_window, min_periods=63).max() - 1.0   # drawdown from 1y high

    return f[list(cfg.feature_cols)].dropna()      # dd_252 is available by adding it to cfg.feature_cols

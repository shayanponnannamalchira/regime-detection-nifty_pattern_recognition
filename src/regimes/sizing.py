"""
Position sizing from regimes (volatility targeting), instead of switching fully in or out.

Finding 3 in the README says regimes forecast RISK, and finding 5 says they do not forecast RETURN.
The natural use of a risk forecast is to size the position so that expected volatility stays near a
target. This module tests that use, walk-forward, against the obvious baseline that uses no regimes
at all: sizing from trailing 21-day realised volatility.

HMM forecast for day t+1, made at the close of day t (all parameters from the training block only):
    p_t          causal filtered state probabilities, calm -> turbulent
    p_{t+1|t}  = p_t @ A                    (A = transition matrix, same order)
    sigma_r      annualised std of index returns on TRAINING days labelled r
    forecast   = sqrt( sum_r p_{t+1|t}[r] * sigma_r^2 )

Exposure for both methods:
    target     = annualised std of index returns over the training window (no leverage target)
    exposure   = min(cap, target / forecast)
A no-trade band skips rebalances smaller than `band`, so daily noise does not pay costs every day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .models import HMMRegime

ANN = 252


def apply_band(exposure: pd.Series, band: float) -> pd.Series:
    """Hold the previous exposure unless the new one differs by more than `band`. NaN stays NaN."""
    out = exposure.copy()
    prev = np.nan
    vals = exposure.to_numpy()
    res = np.full(len(vals), np.nan)
    for i, v in enumerate(vals):
        if np.isnan(v):
            prev = np.nan
            continue
        if np.isnan(prev) or abs(v - prev) > band:
            prev = v
        res[i] = prev
    out[:] = res
    return out


def hmm_vol_forecast(X: pd.DataFrame, px: pd.Series, cfg: Config, k: int, seed: int | None = None):
    """
    Walk-forward HMM volatility forecast. Returns (forecast, target), both annualised and indexed
    like X, NaN before the first out-of-sample day. Uses the same refit schedule as walk_forward.
    """
    seed = cfg.seed if seed is None else seed
    Xv = X.to_numpy()
    n = len(Xv)
    vol_idx = list(X.columns).index(cfg.vol_col)
    r = px.pct_change().reindex(X.index).to_numpy()
    forecast = np.full(n, np.nan)
    target = np.full(n, np.nan)
    for s in range(cfg.min_train_days, n, cfg.refit_every):
        e = min(s + cfg.refit_every, n)
        model = HMMRegime(cfg, k, vol_idx, seed=seed).fit(Xv[:s])
        train_lab = model.predict(Xv[:s])
        r_tr = r[:s]
        overall = np.nanstd(r_tr, ddof=1) * np.sqrt(ANN)
        sig = np.full(k, overall)                              # a state never seen in training -> overall vol
        for j in range(k):
            sel = (train_lab == j) & ~np.isnan(r_tr)
            if sel.sum() >= 20:
                sig[j] = r_tr[sel].std(ddof=1) * np.sqrt(ANN)
        p_next = model.posterior(Xv[:e])[s:e] @ model.ordered_transmat
        forecast[s:e] = np.sqrt(p_next @ sig**2)
        target[s:e] = overall
    return pd.Series(forecast, index=X.index), pd.Series(target, index=X.index)


def trailing_vol_forecast(px: pd.Series, X_index: pd.Index, cfg: Config, window: int = 21):
    """Baseline with no regimes: trailing realised vol as the forecast, expanding-window vol as target."""
    r = px.pct_change()
    fc = r.rolling(window).std() * np.sqrt(ANN)
    tgt = r.expanding(min_periods=ANN).std() * np.sqrt(ANN)
    start = X_index[cfg.min_train_days]
    fc, tgt = fc.reindex(X_index), tgt.reindex(X_index)
    fc[fc.index < start] = np.nan
    tgt[tgt.index < start] = np.nan
    return fc, tgt


def vol_target_exposure(forecast: pd.Series, target: pd.Series, cap: float = 1.0, band: float = 0.10) -> pd.Series:
    raw = np.minimum(cap, target / forecast)
    return apply_band(raw, band)


def realised_forward_vol(px: pd.Series, h: int = 21) -> pd.Series:
    """Annualised std of the NEXT h daily returns (days t+1..t+h). Evaluation only: uses future data."""
    r = px.pct_change()
    return r[::-1].rolling(h).std()[::-1].shift(-1) * np.sqrt(ANN)


def forecast_accuracy(forecasts: dict, px: pd.Series, h: int = 21) -> pd.DataFrame:
    """How well each forecast predicts next-month realised vol, on the dates where all are available."""
    fwd = realised_forward_vol(px, h)
    df = pd.DataFrame({n: f for n, f in forecasts.items()})
    df["realised"] = fwd.reindex(df.index)
    df = df.dropna()
    rows = []
    for n in forecasts:
        err = np.log(df[n]) - np.log(df["realised"])
        rows.append({"forecast": n, "corr_with_realised": df[n].corr(df["realised"]),
                     "rmse_log": float(np.sqrt((err**2).mean())), "bias_log": float(err.mean()), "days": len(df)})
    return pd.DataFrame(rows).set_index("forecast")

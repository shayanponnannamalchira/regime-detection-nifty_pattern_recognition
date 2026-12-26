"""
Backtest: does acting on regimes beat buy-and-hold AFTER Indian transaction costs?

Timing convention (the single most common place for lookahead bugs):
    exposure[t]  = decision made with information up to the close of day t.
    position[u]  = exposure[u - lag]  is what we actually HOLD during day u's return.
    lag = 2 (default): signal at close t, trade at close t+1, first affected return is day t+2.
    lag = 1: trade at the very close used to compute the signal (optimistic, shown as robustness).

Strategies always start in cash at the first out-of-sample date and pay entry costs - including
buy-and-hold, so the comparison is like-for-like.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config

ANN = 252


# ---------------------------------------------------------------- costs
@dataclass
class CostProfile:
    name: str
    buy_bps: float    # cost of buying 1.0 of notional, in basis points (1 bp = 0.01%)
    sell_bps: float


def cost_profiles(slippage_bps: float = 2.0) -> dict[str, CostProfile]:
    """
    Indian cost stacks, per side, in bps of traded notional. Rates as of 2026 (verify - they change):
      futures        : STT 0.05% on the SELL side only (raised from 0.02% on 1 Apr 2026, Budget 2026-27),
                       stamp duty 0.002% on buy, NSE transaction charge ~0.002%, SEBI fee 0.0001%.
                       Brokerage (flat ~Rs20/order) is negligible on index-sized notional -> ignored.
      cash_delivery  : buying/selling shares for delivery (what you'd pay trading constituents, or an
                       ETF if it were taxed like a share): STT 0.1% on BOTH sides, stamp 0.015% on buy,
                       transaction charge ~0.003%. A deliberately harsh upper bound for an index strategy.
    Using today's STT for the whole 2010-2026 history OVERSTATES costs for earlier years (futures STT
    was 0.01-0.0125% until 2024) - i.e. it is conservative.
    """
    s = slippage_bps
    return {
        "gross": CostProfile("gross", 0.0, 0.0),
        "futures": CostProfile("futures", 0.2 + 0.2 + 0.01 + s, 5.0 + 0.2 + 0.01 + s),
        "futures_slip5": CostProfile("futures_slip5", 0.2 + 0.2 + 0.01 + 5.0, 5.0 + 0.2 + 0.01 + 5.0),
        "cash_delivery": CostProfile("cash_delivery", 1.5 + 0.3 + 0.01 + 10.0 + s, 10.0 + 0.3 + 0.01 + s),
    }


# ---------------------------------------------------------------- exposures (decisions at close t)
def exposure_buyhold(index: pd.Index, start: pd.Timestamp) -> pd.Series:
    return pd.Series(np.where(index >= start, 1.0, np.nan), index=index)


def exposure_trend(px: pd.Series, start: pd.Timestamp, window: int = 200) -> pd.Series:
    """Classic 200-day moving-average filter: invested when price is above its trailing mean."""
    e = (px > px.rolling(window).mean()).astype(float)
    e[px.rolling(window).mean().isna()] = np.nan
    e[e.index < start] = np.nan
    return e


def exposure_volfilter(px: pd.Series, start: pd.Timestamp, window: int = 21, q: float = 0.8) -> pd.Series:
    """Cash when 21d realised vol exceeds its EXPANDING 80th percentile (only past data enters it)."""
    rv = np.log(px).diff().rolling(window).std()
    thr = rv.expanding(min_periods=252).quantile(q)
    e = (rv <= thr).astype(float)
    e[thr.isna()] = np.nan
    e[e.index < start] = np.nan
    return e


def regime_exposure(labels: pd.Series, blocks, fwd_ret: pd.Series, k: int, rule: str) -> pd.Series:
    """
    Turn regime labels into exposures. The regime -> exposure map is decided per block from TRAIN data only.
      risk_off_top : pre-specified, no fitting. 0 in the most turbulent regime, 1 elsewhere.
      train_mean   : data-driven. 1 if the regime's mean NEXT-DAY return in the training window is
                     > 0, else 0. More flexible and therefore more prone to overfitting.
    """
    exp = pd.Series(np.nan, index=labels.index)
    for b in blocks:
        s, e = b.train_end, b.test_end
        m = np.ones(k)
        if rule == "risk_off_top":
            m[k - 1] = 0.0
        elif rule == "train_mean":
            # drop the last train row: its "next-day return" is the first TEST day (would be leakage)
            tl, fr = b.train_labels[: s - 1], fwd_ret.iloc[: s - 1].to_numpy()
            for r in range(k):
                sel = (tl == r) & ~np.isnan(fr)
                if sel.sum() >= 20:
                    m[r] = 1.0 if fr[sel].mean() > 0 else 0.0
        else:
            raise ValueError(rule)
        lab = labels.iloc[s:e].to_numpy()
        exp.iloc[s:e] = np.where(lab >= 0, m[np.clip(lab, 0, k - 1)], np.nan)
    return exp


# ---------------------------------------------------------------- engine
def run_backtest(px: pd.Series, exposure: pd.Series, cost: CostProfile, cash_rate: float, lag: int) -> pd.DataFrame:
    r = px.pct_change()
    pos = exposure.reindex(px.index).shift(lag)                   # what we hold DURING day u
    df = pd.DataFrame({"r": r, "pos": pos}).dropna()
    d = df["pos"] - df["pos"].shift(1).fillna(0.0)                # start from cash -> first day pays entry cost
    c = (d.clip(lower=0) * cost.buy_bps + (-d).clip(lower=0) * cost.sell_bps) / 1e4
    cash_d = (1 + cash_rate) ** (1 / ANN) - 1
    df["cost"] = c
    df["ret"] = df["pos"] * df["r"] + (1 - df["pos"]) * cash_d - c
    return df


def add_roll_costs(df: pd.DataFrame, cost: CostProfile) -> pd.DataFrame:
    """
    Charge a futures position for rolling: on the last trading day of each month it is sold and bought again.
    run_backtest() charges only changes in exposure, which flatters whichever strategy is invested the most.
    """
    month = df.index.to_period("M")
    last_day = np.r_[month[:-1] != month[1:], False]
    roll = df["pos"] * last_day * (cost.buy_bps + cost.sell_bps) / 1e4
    return df.assign(ret=df["ret"] - roll, cost=df["cost"] + roll)


def metrics(df: pd.DataFrame, cash_rate: float) -> dict:
    ret, pos = df["ret"], df["pos"]
    n = len(ret)
    cash_d = (1 + cash_rate) ** (1 / ANN) - 1
    eq = (1 + ret).cumprod()
    ex = ret - cash_d
    dd = eq / eq.cummax() - 1
    # Calendar years, not n / 252: NSE trades about 246 days a year, so n / 252 overstates CAGR.
    years = (ret.index[-1] - ret.index[0]).days / 365.25 * n / (n - 1)
    cagr = eq.iloc[-1] ** (1 / years) - 1
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    turnover = pos.diff().abs().fillna(pos.iloc[0]).sum() / years
    return {
        "CAGR": cagr,
        "AnnVol": ret.std() * np.sqrt(ANN),
        "Sharpe": ex.mean() / ex.std() * np.sqrt(ANN),
        "Sortino": ex.mean() / downside * np.sqrt(ANN) if downside > 0 else np.nan,
        "MaxDD": dd.min(),
        "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "TimeInMkt": pos.mean(),
        "Turnover/yr": turnover,
        "CostDrag_bps/yr": df["cost"].sum() / years * 1e4,
        "Days": n,
    }


# ---------------------------------------------------------------- uncertainty
def _sharpe(x):
    return x.mean() / x.std() * np.sqrt(ANN)


def bootstrap_sharpe_diff(ret_s: pd.Series, ret_b: pd.Series, cash_rate: float,
                          reps: int, block: int, seed: int = 0) -> dict:
    """
    Circular block bootstrap of (Sharpe_strategy - Sharpe_buyhold). Resampling PAIRED days in blocks keeps
    both the cross-correlation between the two return streams and short-term autocorrelation.
    """
    cash_d = (1 + cash_rate) ** (1 / ANN) - 1
    a, b = (ret_s - cash_d).to_numpy(), (ret_b - cash_d).to_numpy()
    n = len(a)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    diffs = np.empty(reps)
    for i in range(reps):
        starts = rng.integers(0, n, nb)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        diffs[i] = _sharpe(a[idx]) - _sharpe(b[idx])
    obs = _sharpe(a) - _sharpe(b)
    return {"obs_diff": obs, "ci_lo": np.percentile(diffs, 2.5), "ci_hi": np.percentile(diffs, 97.5),
            "p_better": float((diffs > 0).mean())}


def reality_check(returns: pd.DataFrame, benchmark: str, cash_rate: float, reps: int, block: int, seed: int = 0) -> dict:
    """
    White's (2000) reality check on Sharpe differences: is the BEST of several strategies better than the benchmark
    once you account for having picked the best? Every strategy is resampled on the same blocks of days, and the
    observed maximum is compared with the maximum of the re-centred bootstrap differences.
    """
    cash_d = (1 + cash_rate) ** (1 / ANN) - 1
    names = [c for c in returns.columns if c != benchmark]
    M = returns[names + [benchmark]].to_numpy() - cash_d
    sharpe = lambda A: A.mean(axis=0) / A.std(axis=0, ddof=1) * np.sqrt(ANN)
    diff = lambda A: sharpe(A)[:-1] - sharpe(A)[-1]
    n, obs = len(M), diff(M)
    rng = np.random.default_rng(seed)
    nb, hits = int(np.ceil(n / block)), 0
    for _ in range(reps):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        hits += (diff(M[idx]) - obs).max() >= obs.max()
    return {"best": names[int(obs.argmax())], "best_diff": float(obs.max()), "n_strategies": len(names),
            "p_value": float((hits + 1) / (reps + 1))}


# ---------------------------------------------------------------- orchestration
def build_strategies(px, X_index, labels, blocks, k, cfg: Config) -> dict[str, pd.Series]:
    start = X_index[cfg.min_train_days]
    fwd = px.pct_change().shift(-1).reindex(X_index)
    S = {
        "BuyHold": exposure_buyhold(px.index, start),
        "Trend200": exposure_trend(px, start),
        "VolFilter": exposure_volfilter(px, start),
    }
    for m in labels.columns:
        for rule in ("risk_off_top", "train_mean"):
            e = regime_exposure(labels[m], blocks[m], fwd, k, rule)
            S[f"{m}|{rule}"] = e.reindex(px.index)
    return S


def run_grid(px: pd.Series, strategies: dict, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """All strategies x cost profiles x execution lags, evaluated on ONE common date window."""
    profiles = cost_profiles(cfg.slippage_bps)
    rows, curves = [], {}
    for lag in (1, 2):
        for pname, cp in profiles.items():
            runs = {n: run_backtest(px, e, cp, cfg.cash_rate, lag) for n, e in strategies.items()}
            common = None
            for df in runs.values():
                common = df.index if common is None else common.intersection(df.index)
            for n, df in runs.items():
                df = df.loc[common]
                rows.append({"strategy": n, "cost": pname, "lag": lag, **metrics(df, cfg.cash_rate)})
                if lag == cfg.exec_lag and pname == "futures":
                    curves[n] = df
    return pd.DataFrame(rows), curves


def bootstrap_table(curves: dict, cfg: Config) -> pd.DataFrame:
    bh = curves["BuyHold"]["ret"]
    rows = []
    for n, df in curves.items():
        if n == "BuyHold":
            continue
        rows.append({"strategy": n, **bootstrap_sharpe_diff(df["ret"], bh, cfg.cash_rate,
                                                             cfg.bootstrap_reps, cfg.bootstrap_block, cfg.seed)})
    return pd.DataFrame(rows).set_index("strategy")

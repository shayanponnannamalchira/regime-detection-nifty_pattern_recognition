"""
Volatility forecast comparison: do regimes add anything to standard volatility models?

informativeness.py shows that regime labels mostly repeat what today's volatility already says, but it does so
in-sample with one regressor. This module runs the stricter version: a walk-forward contest over the next h days
against the models a volatility desk would use as benchmarks.

    Trailing   mean squared return over the last 21 days, carried forward
    EWMA       RiskMetrics, lambda = 0.94
    GJR-GARCH  GARCH(1,1) with a leverage term, Gaussian QML, variance targeting, analytic h-day forecast
    HMM        regime variances weighted by the state probabilities expected over the next h days
    HAR        OLS of log future variance on log past variance at three horizons (5, 21, 63 days)
    HAR+HMM    HAR plus the HMM's filtered state probabilities    <- the question of interest
    HAR+returns, HAR+returns+KMeans   control: K-means sees recent returns and HAR does not, so K-means could
               look useful only because volatility rises after falls (the leverage effect)
    HAR+VIX    HAR plus India VIX, the volatility priced into NIFTY options (only if a VIX series is given)
    HAR+VIX+KMeans, and Combination = equal-weight average of GJR-GARCH and HAR+VIX
    HAR+KMeans HAR plus K-means regime dummies (K-means is the one method that passed the in-sample test)

HAR normally uses intraday realised variance at 1, 5 and 22 days. Only daily closes are available here, and one
squared return is too noisy to take a log of, so the horizons are 5, 21 and 63 days.

Everything is a VARIANCE of daily returns (not annualised) until it is reported.

Leakage trap specific to this module: a regression row t has a target built from days t+1..t+h, so the last h rows
of a training block have targets that reach into the test block. fit_har() must never see them (`embargo`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

from .config import Config
from .models import HMMRegime, KMeansRegime

ANN = 252
HAR_WINDOWS = (5, 21, 63)
EWMA_LAMBDA = 0.94


def forward_variance(r: pd.Series, h: int) -> pd.Series:
    """Mean squared return over days t+1..t+h. Uses the future: target and evaluation only."""
    return (r**2).rolling(h).mean().shift(-h)


# ---------------------------------------------------------------- GJR-GARCH(1,1)
def _gjr_path(params, r: np.ndarray, var0: float) -> np.ndarray:
    """s2[t] = variance of r[t] given returns before t. One extra element at the end: the forecast for the next day."""
    a, g, b = params
    omega = var0 * (1 - a - g / 2 - b)                        # variance targeting: long-run variance = var0
    shock = omega + (a + g * (r < 0)) * r**2
    s2 = lfilter([1.0], [1.0, -b], shock, zi=[b * var0])[0]   # s2[t+1] = shock[t] + b * s2[t]
    return np.r_[var0, s2]


def fit_gjr(r: np.ndarray) -> tuple[np.ndarray, float]:
    """Gaussian quasi-maximum likelihood. Returns ((alpha, gamma, beta), long-run variance)."""
    var0 = float(np.mean(r**2))

    def nll(p):
        if p[0] + p[1] / 2 + p[2] >= 0.999:
            return 1e6
        s2 = _gjr_path(p, r, var0)[:-1]
        return 0.5 * float(np.mean(np.log(s2 / var0) + r**2 / s2))

    fits = [minimize(nll, x0, method="Nelder-Mead", bounds=[(0, 0.5), (0, 0.5), (0, 0.998)],
                     options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 2000})
            for x0 in ([0.05, 0.08, 0.88], [0.08, 0.02, 0.80])]
    return min(fits, key=lambda f: f.fun).x, var0


def gjr_forecast(params, var0: float, r: np.ndarray, h: int) -> np.ndarray:
    """Average expected variance over t+1..t+h for every t, given returns up to t."""
    a, g, b = params
    persistence = a + g / 2 + b
    nxt = _gjr_path(params, r, var0)[1:]
    return var0 + (nxt - var0) * np.mean(persistence ** np.arange(h))


# ---------------------------------------------------------------- HAR
def har_features(r: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({f"log_var_{w}": np.log((r**2).rolling(w).mean() + 1e-10) for w in HAR_WINDOWS})


def fit_har(F: np.ndarray, log_target: np.ndarray, train_end: int, embargo: int):
    """OLS on rows [0, train_end - embargo). Returns (coefficients, residual variance)."""
    stop = train_end - embargo
    A, y = np.column_stack([np.ones(stop), F[:stop]]), log_target[:stop]
    ok = ~np.isnan(A).any(axis=1) & ~np.isnan(y)
    beta = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
    return beta, float(np.var(y[ok] - A[ok] @ beta, ddof=A.shape[1]))


def predict_har(fit, F: np.ndarray) -> np.ndarray:
    beta, s2 = fit
    return np.exp(np.column_stack([np.ones(len(F)), F]) @ beta + s2 / 2)      # + s2/2: mean of a log-normal


# ---------------------------------------------------------------- HMM
def hmm_forecast(model: HMMRegime, post: np.ndarray, r_train: np.ndarray, h: int) -> np.ndarray:
    """Expected variance over t+1..t+h: propagate the filtered probabilities and average over the horizon."""
    lab = post[: len(r_train)].argmax(axis=1)
    overall = np.mean(r_train**2)
    state_var = np.array([np.mean(r_train[lab == j] ** 2) if (lab == j).sum() >= 20 else overall
                          for j in range(model.k)])
    T, step, weights = model.ordered_transmat, np.eye(model.k), np.zeros((model.k, model.k))
    for _ in range(h):
        step = step @ T
        weights += step / h
    return post @ weights @ state_var


# ---------------------------------------------------------------- walk-forward
def _block(Xv, r, F, log_target, s, e, vol_idx, cfg: Config, h: int, seed: int, ret_idx, log_vix=None) -> dict:
    """All models fitted on rows [0, s) and applied to rows [s, e)."""
    hmm = HMMRegime(cfg, cfg.n_regimes, vol_idx, seed=seed).fit(Xv[:s])
    post = hmm.posterior(Xv[:e])
    lab = KMeansRegime(cfg, cfg.n_regimes, vol_idx, seed=seed).fit(Xv[:s]).predict(Xv[:e])
    dummies = np.column_stack([lab == j for j in range(1, cfg.n_regimes)])
    gjr = fit_gjr(r[:s])
    out = {
        "GJR-GARCH": gjr_forecast(*gjr, r[:e], h)[s:],
        "HMM": hmm_forecast(hmm, post, r[:s], h)[s:],
    }
    designs = {"HAR": [], "HAR+HMM": [post[:, 1:]], "HAR+KMeans": [dummies],
               "HAR+returns": [Xv[:e, ret_idx]], "HAR+returns+KMeans": [Xv[:e, ret_idx], dummies]}      # calm is the reference state
    if log_vix is not None:
        vix = log_vix[:e, None]
        designs |= {"HAR+VIX": [vix], "HAR+VIX+KMeans": [vix, dummies]}
    for name, extra in designs.items():
        A = np.column_stack([F[:e], *extra])
        out[name] = predict_har(fit_har(A, log_target, s, h), A[s:e])
    if log_vix is not None:
        out["Combination"] = (out["GJR-GARCH"] + out["HAR+VIX"]) / 2
    return out


def forecast_all(X: pd.DataFrame, px: pd.Series, cfg: Config, h: int = 21, seed: int | None = None,
                 n_jobs: int = 1, vix: pd.Series | None = None) -> pd.DataFrame:
    """Out-of-sample variance forecasts for the next h days, one column per model. NaN before the first test day."""
    from joblib import Parallel, delayed

    seed = cfg.seed if seed is None else seed
    r_full = px.pct_change()
    r = r_full.reindex(X.index)
    F = har_features(r_full).reindex(X.index)
    Xv, rv, Fv = X.to_numpy(), r.to_numpy(), F.to_numpy()
    log_target = np.log(forward_variance(r_full, h).reindex(X.index).to_numpy())
    vol_idx = list(X.columns).index(cfg.vol_col)
    ret_idx = [i for i, c in enumerate(X.columns) if c.startswith("ret_")]
    log_vix = None if vix is None else np.log(vix.reindex(X.index).ffill(limit=5)).to_numpy()
    starts = range(cfg.min_train_days, len(X), cfg.refit_every)
    ends = [min(s + cfg.refit_every, len(X)) for s in starts]
    blocks = Parallel(n_jobs=n_jobs)(
        delayed(_block)(Xv, rv, Fv, log_target, s, e, vol_idx, cfg, h, seed, ret_idx, log_vix) for s, e in zip(starts, ends))

    cols = ["Trailing", "EWMA", "GJR-GARCH", "HMM", "HAR", "HAR+HMM", "HAR+KMeans", "HAR+returns",
            "HAR+returns+KMeans"]
    if vix is not None:
        cols += ["HAR+VIX", "HAR+VIX+KMeans", "Combination"]
    out = pd.DataFrame(np.nan, index=X.index, columns=cols)
    out["Trailing"] = (r_full**2).rolling(21).mean().reindex(X.index)
    out["EWMA"] = (r_full**2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean().reindex(X.index)
    out.iloc[: cfg.min_train_days] = np.nan
    for s, e, b in zip(starts, ends, blocks):
        for name, v in b.items():
            out.iloc[s:e, out.columns.get_loc(name)] = v
    return out


# ---------------------------------------------------------------- scoring
def qlike(forecast, realised):
    """Patton (2011) QLIKE: 0 for a perfect forecast, and its ranking is robust to noise in the realised variance."""
    x = realised / forecast
    return x - np.log(x) - 1


def diebold_mariano(loss_a, loss_b, h: int) -> dict:
    """
    H0: equal expected loss. diff = mean(loss_a - loss_b), so NEGATIVE favours a.
    Overlapping h-day targets make the differences autocorrelated: Newey-West variance with 2h lags.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n, u = len(d), d - d.mean()
    lags = 2 * h
    lrv = u @ u / n + 2 * sum((1 - j / (lags + 1)) * (u[j:] @ u[:-j]) / n for j in range(1, lags + 1))
    if lrv <= 0:
        return {"diff": float(d.mean()), "t": np.nan, "p": np.nan}
    t = d.mean() / np.sqrt(lrv / n)
    return {"diff": float(d.mean()), "t": float(t), "p": float(2 * stats.norm.sf(abs(t)))}


def pooled_dm(losses: dict[str, pd.DataFrame], model: str, h: int, benchmark: str = "HAR") -> dict:
    """
    One Diebold-Mariano test over several markets. Losses are averaged across markets by date first, so days on
    which every market moves together count once, not once per market.
    """
    gap = pd.concat({m: loss[model] - loss[benchmark] for m, loss in losses.items()}, axis=1).mean(axis=1).dropna()
    return diebold_mariano(gap, np.zeros(len(gap)), h)


def score_forecasts(fc: pd.DataFrame, realised: pd.Series, h: int, benchmark: str = "HAR") -> pd.DataFrame:
    """Accuracy of every forecast on the days where all of them exist, with a DM test against `benchmark`."""
    df = fc.assign(_y=realised.reindex(fc.index)).dropna()
    y = df.pop("_y")
    loss = df.apply(lambda f: qlike(f, y))
    rows = []
    for m in df:
        err = 0.5 * np.log(df[m] / y)                          # log error in volatility units
        row = {"model": m, "QLIKE": loss[m].mean(), "rmse_log_vol": float(np.sqrt((err**2).mean())),
               "bias_log_vol": float(err.mean()), "corr_vol": np.sqrt(df[m]).corr(np.sqrt(y)), "days": len(df)}
        if m != benchmark:
            dm = diebold_mariano(loss[m], loss[benchmark], h)
            row.update({"dQLIKE": dm["diff"], "DM_t": dm["t"], "DM_p": dm["p"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")

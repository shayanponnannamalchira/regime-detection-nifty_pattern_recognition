"""
Synthetic market with KNOWN regimes.

Why: on real data there is no ground truth, so you can't tell whether a method
that "finds regimes" is finding real structure or fitting noise. On synthetic
data generated from a 3-state Markov chain we CAN measure recovery (ARI vs truth).
This is a sanity check on the code and methods only - never quote its backtest numbers.

States: 0 = calm bull, 1 = choppy, 2 = crisis. Crisis has higher vol, negative drift,
higher cross-stock correlation (idiosyncratic vol shrinks) and a volume surge.
"""
import numpy as np
import pandas as pd

from .data import MarketData


def make_synthetic(n_days: int = 3200, n_stocks: int = 25, seed: int = 0,
                   start: str = "2007-09-17") -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)

    P = np.array([[0.985, 0.012, 0.003],
                  [0.020, 0.965, 0.015],
                  [0.010, 0.040, 0.950]])
    mu = np.array([0.0007, 0.0, -0.0015])          # daily drift per regime
    sig = np.array([0.0065, 0.0115, 0.022])        # daily index vol per regime
    idio = np.array([0.013, 0.012, 0.008])         # stock-specific vol per regime
    vol_shift = np.array([0.0, 0.15, 0.55])        # log-volume shift per regime

    s = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        s[t] = rng.choice(3, p=P[s[t - 1]])

    def t_noise(shape):  # fat-tailed (Student-t, 5 dof), unit variance
        return rng.standard_t(5, shape) / np.sqrt(5 / 3)

    r_idx = mu[s] + sig[s] * t_noise(n_days)
    beta = rng.uniform(0.6, 1.4, n_stocks)
    r_stk = beta * r_idx[:, None] + idio[s][:, None] * t_noise((n_days, n_stocks))

    index_close = pd.Series(5000 * np.exp(np.cumsum(r_idx)), index=dates, name="^NSEI")
    stock_close = pd.DataFrame(100 * np.exp(np.cumsum(r_stk, axis=0)), index=dates,
                               columns=[f"S{i:02d}.NS" for i in range(n_stocks)])

    base = rng.uniform(13, 17, n_stocks)
    ar = np.zeros((n_days, n_stocks))
    for t in range(1, n_days):
        ar[t] = 0.8 * ar[t - 1] + 0.2 * rng.standard_normal(n_stocks)
    stock_volume = pd.DataFrame(np.exp(base + vol_shift[s][:, None] + ar), index=dates,
                                columns=stock_close.columns)

    return MarketData(index_close, stock_close, stock_volume, "synthetic",
                      pd.Series(s, index=dates, name="true_regime"))

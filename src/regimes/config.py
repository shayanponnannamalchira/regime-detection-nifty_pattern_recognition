"""
Central configuration.

Every tunable choice lives here, so METHODOLOGY.md can point at one place
and so there is no "hidden" parameter buried in a function body.
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---------------- data ----------------
    index_ticker: str = "^NSEI"          # NIFTY 50 index on Yahoo Finance
    start: str = "2007-09-17"            # Yahoo's ^NSEI history starts here
    end: str | None = None               # None = up to today
    cache_dir: str = "data_cache"
    min_coverage: float = 0.90           # keep constituents with >=90% non-missing history

    # ---------------- features ----------------
    rv_window: int = 21                  # ~1 trading month of realized vol
    corr_window: int = 63                # ~1 quarter for rolling cross-stock correlation
    volume_window: int = 60              # baseline window for the volume-shift feature
    dd_window: int = 252                 # 1-year rolling-high drawdown
    # dd_252 (drawdown from 1y high) is computed but NOT used by default: on synthetic data it
    # let the HMM latch onto a slow, path-dependent variable instead of volatility and wrecked
    # out-of-sample regime recovery. Decided on synthetic data only - never on backtest results.
    feature_cols: tuple = ("ret_5d", "ret_21d", "log_rv_21", "vol_shift", "avg_corr")
    vol_col: str = "log_rv_21"           # regimes are ordered calm -> turbulent by this feature

    # ---------------- models ----------------
    n_regimes: int = 3                   # fixed a priori (see METHODOLOGY.md); K sweep is reported separately
    k_range: tuple = (2, 3, 4, 5, 6)
    n_init: int = 5                      # random restarts for HMM / GMM
    hmm_max_iter: int = 100
    hmm_backend: str = "auto"            # "auto" | "hmmlearn" | "numpy"
    ae_backend: str = "auto"             # "auto" | "torch" | "sklearn"
    ae_window: int = 20                  # days of history per autoencoder input sequence
    ae_latent: int = 3
    ae_epochs: int = 60                  # torch backend only
    seed: int = 42

    # ---------------- walk-forward ----------------
    min_train_days: int = 1000           # ~4 years before the first out-of-sample prediction
    refit_every: int = 63                # re-fit every ~quarter (expanding window)

    # ---------------- backtest ----------------
    cash_rate: float = 0.05              # annual yield earned while out of the market
    exec_lag: int = 2                    # 1 = trade at the close the signal was computed; 2 = next close (conservative)
    slippage_bps: float = 2.0            # per side
    bootstrap_reps: int = 2000
    bootstrap_block: int = 21

    # ---------------- event windows for alignment checks ----------------
    # name -> (start, end, kind). "stress" windows should be flagged as turbulent;
    # the "control" window is a calm year where a good detector should NOT fire.
    events: dict = field(default_factory=lambda: {
        "GFC 2008":      ("2008-09-15", "2008-12-31", "stress"),
        "COVID 2020":    ("2020-02-24", "2020-04-30", "stress"),
        "Fed/War 2022":  ("2022-02-15", "2022-06-30", "stress"),
        "Calm 2017":     ("2017-01-01", "2017-12-31", "control"),
    })

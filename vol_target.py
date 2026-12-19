#!/usr/bin/env python
"""
Regime-based volatility targeting vs a no-regime baseline, walk-forward.

    python vol_target.py                  # offline: reads results/real/features.csv and index_close.csv
    python vol_target.py --seeds 42,1,2   # repeat the HMM part with other seeds

Questions it answers:
1. Is the HMM's one-step volatility forecast better than trailing 21-day realised vol?
2. Does sizing the position from it (exposure = target vol / forecast vol, capped at 1) beat
   buy-and-hold, and beat the same sizing rule driven by trailing vol?

Same conventions as the main backtest: futures-style Indian costs, signal at close t, trade at close t+1
(lag 2), cash earns 5%, every strategy evaluated on one common out-of-sample window.
Writes results/real/vol_target.csv, vol_target_forecast.csv and figures/vol_target.png.
"""
import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
warnings.filterwarnings("ignore")

from regimes.backtest import (  # noqa: E402
    bootstrap_sharpe_diff,
    cost_profiles,
    exposure_buyhold,
    metrics,
    run_backtest,
)
from regimes.config import Config  # noqa: E402
from regimes.sizing import (  # noqa: E402
    forecast_accuracy,
    hmm_vol_forecast,
    trailing_vol_forecast,
    vol_target_exposure,
)


def load_offline(folder: Path, cfg: Config):
    X = pd.read_csv(folder / "features.csv", index_col=0, parse_dates=True)[list(cfg.feature_cols)]
    px = pd.read_csv(folder / "index_close.csv", index_col=0, parse_dates=True)["close"]
    return X, px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/real", help="folder with features.csv and index_close.csv")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--band", type=float, default=0.10)
    args = ap.parse_args()
    cfg = Config()
    k = cfg.n_regimes
    folder = Path(args.data)
    X, px = load_offline(folder, cfg)
    start = X.index[cfg.min_train_days]
    cp = cost_profiles(cfg.slippage_bps)["futures"]

    fc_trail, tgt_trail = trailing_vol_forecast(px, X.index, cfg)
    exposures = {"BuyHold": exposure_buyhold(px.index, start),
                 "VolTarget trailing-21d": vol_target_exposure(fc_trail, tgt_trail, args.cap, args.band)}
    forecasts = {"trailing-21d": fc_trail}
    for sd in [int(s) for s in args.seeds.split(",")]:
        fc, tgt = hmm_vol_forecast(X, px, cfg, k, seed=sd)
        forecasts[f"HMM seed {sd}"] = fc
        exposures[f"VolTarget HMM seed {sd}"] = vol_target_exposure(fc, tgt, args.cap, args.band)
        print(f"  HMM forecast done (seed {sd})", flush=True)

    runs = {n: run_backtest(px, e.reindex(px.index), cp, cfg.cash_rate, cfg.exec_lag) for n, e in exposures.items()}
    common = None
    for df in runs.values():
        common = df.index if common is None else common.intersection(df.index)
    bh = runs["BuyHold"].loc[common, "ret"]
    rows = []
    for n, df in runs.items():
        df = df.loc[common]
        row = {"strategy": n, **metrics(df, cfg.cash_rate), "AvgExposure": df["pos"].mean()}
        if n != "BuyHold":
            b = bootstrap_sharpe_diff(df["ret"], bh, cfg.cash_rate, cfg.bootstrap_reps, cfg.bootstrap_block, cfg.seed)
            row.update({"SharpeDiff": b["obs_diff"], "ci_lo": b["ci_lo"], "ci_hi": b["ci_hi"]})
        rows.append(row)
    table = pd.DataFrame(rows).set_index("strategy")
    acc = forecast_accuracy(forecasts, px)

    table.to_csv(folder / "vol_target.csv")
    acc.to_csv(folder / "vol_target_forecast.csv")
    pd.set_option("display.width", 200)
    print(f"\nOut-of-sample {common[0].date()} -> {common[-1].date()}, futures costs, lag {cfg.exec_lag}\n")
    print(table[["CAGR", "AnnVol", "Sharpe", "MaxDD", "AvgExposure", "Turnover/yr", "SharpeDiff", "ci_lo", "ci_hi"]]
          .round(3).to_string())
    print("\nForecast of next-21-day realised vol\n")
    print(acc.round(3).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        first_hmm = next(n for n in runs if n.startswith("VolTarget HMM"))
        shown = {"BuyHold": "#4c72b0", "VolTarget trailing-21d": "#dd8452", first_hmm: "#55a868"}
        for n, colour in shown.items():
            df = runs[n].loc[common]
            ax[0].plot((1 + df["ret"]).cumprod(), label=n, lw=1.2, color=colour)
            if n != "BuyHold":
                ax[1].plot(df["pos"], lw=0.9, color=colour)
        ax[0].set_yscale("log")
        ax[0].set_title("Volatility targeting, out-of-sample, after costs (other HMM seeds overlap the green line)")
        ax[0].legend(fontsize=8)
        ax[1].set_ylabel("exposure")
        fig.tight_layout()
        (folder / "figures").mkdir(exist_ok=True)
        fig.savefig(folder / "figures" / "vol_target.png", dpi=110)
    except ImportError:
        pass


if __name__ == "__main__":
    main()

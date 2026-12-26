#!/usr/bin/env python
"""
Do regimes improve a proper volatility forecast? And is the best strategy still good after a multiple-testing correction?

    python vol_forecast.py                       # offline: reads the committed files in results/real/
    python vol_forecast.py --seeds 42,1,2,3,4    # repeat the HMM-based models with other seeds

1. Walk-forward forecasts of the next 21 days' variance: trailing, EWMA, GJR-GARCH, HMM, HAR, HAR+HMM,
   HAR+KMeans, and three that also use India VIX (from results/real/india_vix.csv, if it is there).
   Scored with QLIKE; Diebold-Mariano tests against HAR. Repeated without 2020.
2. The same forecasts used for position sizing, after costs (rule and conventions as in vol_target.py).
3. White's reality check on the 8 ML strategies of the main backtest.
4. The main backtest again with monthly futures roll costs, rebuilt from the committed labels.
5. Are returns after turbulent labels really higher?

Writes vol_forecast_*.csv, reality_check.json, roll_costs.csv, turbulent_returns.csv and figures/vol_forecast.png to the data folder.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
warnings.filterwarnings("ignore")

from regimes.backtest import (  # noqa: E402
    add_roll_costs,
    bootstrap_sharpe_diff,
    cost_profiles,
    exposure_buyhold,
    exposure_volfilter,
    metrics,
    reality_check,
    run_backtest,
)
from regimes.config import Config  # noqa: E402
from regimes.informativeness import turbulent_return_test  # noqa: E402
from regimes.models import MAIN_METHODS  # noqa: E402
from regimes.sizing import vol_target_exposure  # noqa: E402
from regimes.volatility import ANN, forecast_all, forward_variance, qlike, score_forecasts  # noqa: E402

H = 21
REGIME_MODELS = ("HMM", "HAR+HMM", "HAR+KMeans", "HAR+returns+KMeans", "HAR+VIX+KMeans")


def sizing_table(fc: pd.DataFrame, px: pd.Series, cfg: Config) -> pd.DataFrame:
    """Volatility targeting (exposure = long-run vol / forecast vol, capped at 1) driven by each forecast."""
    target = (px.pct_change().expanding(ANN).std() * np.sqrt(ANN)).reindex(fc.index)
    exposures = {"BuyHold": exposure_buyhold(px.index, fc.index[cfg.min_train_days])}
    exposures |= {m: vol_target_exposure(np.sqrt(fc[m] * ANN), target) for m in fc}
    cost = cost_profiles(cfg.slippage_bps)["futures"]
    runs = {m: run_backtest(px, e.reindex(px.index), cost, cfg.cash_rate, cfg.exec_lag) for m, e in exposures.items()}
    common = pd.concat([d["ret"] for d in runs.values()], axis=1, join="inner").index
    base, rows = runs["BuyHold"].loc[common, "ret"], []
    for m, d in runs.items():
        d = d.loc[common]
        row = {"strategy": m, **metrics(d, cfg.cash_rate)}
        if m != "BuyHold":
            b = bootstrap_sharpe_diff(d["ret"], base, cfg.cash_rate, cfg.bootstrap_reps, cfg.bootstrap_block, cfg.seed)
            row |= {"SharpeDiff": b["obs_diff"], "ci_lo": b["ci_lo"], "ci_hi": b["ci_hi"]}
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def roll_cost_table(folder: Path, px: pd.Series, start: pd.Timestamp, cfg: Config) -> pd.DataFrame:
    """Headline strategies with and without the cost of rolling a futures position every month."""
    labels = pd.read_csv(folder / "labels_oos.csv", index_col=0, parse_dates=True).loc[start:]
    top = cfg.n_regimes - 1
    exposures = {"BuyHold": exposure_buyhold(px.index, start), "VolFilter": exposure_volfilter(px, start)}
    exposures |= {f"{m}|risk_off_top": (labels[m] < top).astype(float).where(labels[m] >= 0).reindex(px.index)
                  for m in labels}
    cost = cost_profiles(cfg.slippage_bps)["futures"]
    rows = {}
    for name, e in exposures.items():
        base = run_backtest(px, e, cost, cfg.cash_rate, cfg.exec_lag)
        rolled = add_roll_costs(base, cost)
        a, b = metrics(base, cfg.cash_rate), metrics(rolled, cfg.cash_rate)
        rows[name] = {"CAGR": a["CAGR"], "Sharpe": a["Sharpe"], "CAGR_rolled": b["CAGR"], "Sharpe_rolled": b["Sharpe"]}
    t = pd.DataFrame(rows).T.rename_axis("strategy")
    t["SharpeDiff_rolled"] = t["Sharpe_rolled"] - t.loc["BuyHold", "Sharpe_rolled"]
    return t


def plot(fc: pd.DataFrame, realised: pd.Series, acc: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    q = acc["QLIKE"].sort_values(ascending=False)
    ax[0].barh(q.index, q, color=["#e76f51" if m in REGIME_MODELS else "#457b9d" for m in q.index])
    for i, v in enumerate(q):
        ax[0].text(v, i, f" {v:.3f}", va="center", fontsize=9)
    ax[0].set_xlim(0, q.max() * 1.15)
    ax[0].set_title("Forecast loss, next 21 days (QLIKE, lower is better)\norange = uses regimes", fontsize=10)
    df = fc[["HAR", "HAR+HMM"]].assign(y=realised.reindex(fc.index)).dropna()
    gap = (qlike(df["HAR+HMM"], df["y"]) - qlike(df["HAR"], df["y"])).cumsum()
    ax[1].plot(gap, color="#e76f51", lw=1.3)
    ax[1].axhline(0, color="black", lw=0.8)
    ax[1].set_title("Cumulative loss of HAR+HMM minus HAR\nrising = adding regimes made the forecast worse", fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/real", help="folder written by run_pipeline.py")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cfg, folder = Config(), Path(args.data)
    X = pd.read_csv(folder / "features.csv", index_col=0, parse_dates=True)[list(cfg.feature_cols)]
    px = pd.read_csv(folder / "index_close.csv", index_col=0, parse_dates=True)["close"]
    vix_file = folder / "india_vix.csv"
    vix = pd.read_csv(vix_file, index_col=0, parse_dates=True)["close"] if vix_file.exists() else None
    realised = forward_variance(px.pct_change(), H)
    pd.set_option("display.width", 200)

    seed_rows = []
    for i, seed in enumerate(int(s) for s in args.seeds.split(",")):
        f = forecast_all(X, px, cfg, H, seed=seed, n_jobs=args.jobs, vix=vix)
        a = score_forecasts(f, realised, H)
        seed_rows += [{"seed": seed, "model": m, **a.loc[m, ["QLIKE", "dQLIKE", "DM_p"]]} for m in REGIME_MODELS if m in a.index]
        if i == 0:
            fc, acc = f, a
    ex2020 = score_forecasts(fc[fc.index.year != 2020], realised, H)
    if vix is not None:
        vs_vix = score_forecasts(fc, realised, H, benchmark="HAR+VIX")
        vs_vix.to_csv(folder / "vol_forecast_accuracy_vs_vix.csv")
        print("\nTested against HAR+VIX\n", vs_vix.round(4).to_string())
    size = sizing_table(fc, px, cfg)
    seeds = pd.DataFrame(seed_rows)
    acc.to_csv(folder / "vol_forecast_accuracy.csv")
    ex2020.to_csv(folder / "vol_forecast_accuracy_ex2020.csv")
    size.to_csv(folder / "vol_forecast_sizing.csv")
    seeds.to_csv(folder / "vol_forecast_seeds.csv", index=False)
    plot(fc, realised, acc, folder / "figures" / "vol_forecast.png")

    eq = pd.read_csv(folder / "equity_curves.csv", index_col=0, parse_dates=True)
    ret = eq.pct_change().fillna(eq.iloc[[0]] - 1)
    ml = [c for c in ret if c.split("|")[0] in MAIN_METHODS]
    rc = reality_check(ret[ml + ["BuyHold"]], "BuyHold", cfg.cash_rate, cfg.bootstrap_reps, cfg.bootstrap_block, cfg.seed)
    (folder / "reality_check.json").write_text(json.dumps(rc, indent=2) + "\n")

    rolls = roll_cost_table(folder, px, X.index[cfg.min_train_days], cfg)
    rolls.to_csv(folder / "roll_costs.csv")
    labels = pd.read_csv(folder / "labels_oos.csv", index_col=0, parse_dates=True).loc[X.index[cfg.min_train_days]:]
    rebound = turbulent_return_test(labels, px, cfg.n_regimes, H)
    rebound.to_csv(folder / "turbulent_returns.csv")

    print("\nAccuracy, all days\n", acc.round(3).to_string())
    print("\nAccuracy, without 2020\n", ex2020.round(3).to_string())
    print("\nSeeds\n", seeds.round(4).to_string(index=False))
    print("\nVolatility targeting after costs\n",
          size[["CAGR", "AnnVol", "Sharpe", "MaxDD", "TimeInMkt", "SharpeDiff", "ci_lo", "ci_hi"]].round(3).to_string())
    print("\nReality check on the main backtest:", rc)
    print("\nWith monthly futures rolls\n", rolls.round(3).to_string())
    print("\nReturns after turbulent labels\n", rebound.round(3).to_string())


if __name__ == "__main__":
    main()

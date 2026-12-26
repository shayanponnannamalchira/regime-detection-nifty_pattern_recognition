#!/usr/bin/env python
"""
Is the NIFTY result a one-market accident? The same volatility contest on six stock indices.

    python cross_market.py               # offline: reads results/cross_market/closes.csv
    python cross_market.py --download    # fetch the closes again first

Uses only the three features an index provides by itself (5-day return, 21-day return, 21-day volatility); every
other setting is the one used for the NIFTY. Writes results/cross_market/accuracy.csv, pooled.csv and figure.png.
"""
import argparse
import dataclasses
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

from regimes.config import Config  # noqa: E402
from regimes.volatility import ANN, forecast_all, forward_variance, pooled_dm, qlike, score_forecasts  # noqa: E402

H = 21
MARKETS = {"^NSEI": "India, NIFTY 50", "^GSPC": "US, S&P 500", "^FTSE": "UK, FTSE 100", "^GDAXI": "Germany, DAX",
           "^N225": "Japan, Nikkei 225", "^HSI": "Hong Kong, Hang Seng"}
FEATURES = ("ret_5d", "ret_21d", "log_rv_21")


def index_features(px: pd.Series) -> pd.DataFrame:
    logp = np.log(px)
    rv = logp.diff().rolling(21).std() * np.sqrt(ANN)
    return pd.DataFrame({"ret_5d": logp.diff(5), "ret_21d": logp.diff(21), "log_rv_21": np.log(rv + 1e-6)}).dropna()


def download(path: Path):
    import yfinance as yf

    cfg = Config()
    d = yf.download(list(MARKETS), start=cfg.start, auto_adjust=True, progress=False, threads=False)["Close"]
    d.index = pd.DatetimeIndex(d.index).tz_localize(None)
    d = d[d.index < pd.Timestamp.now().normalize()]             # today may be unfinished somewhere
    path.parent.mkdir(parents=True, exist_ok=True)
    d[list(MARKETS)].round(4).to_csv(path)


def plot(acc: pd.DataFrame, path: Path):
    gain = acc["dQLIKE"].unstack("model")[["HAR+KMeans", "HAR+returns", "HAR+HMM"]].div(
        acc["QLIKE"].unstack("model")["HAR"], axis=0).loc[list(MARKETS.values())]
    fig, ax = plt.subplots(figsize=(9, 4))
    y = np.arange(len(gain))
    for i, (m, colour) in enumerate(zip(gain, ("#e76f51", "#457b9d", "#e9c46a"))):
        ax.barh(y + (i - 1) * 0.26, gain[m] * 100, 0.24, color=colour, label=m)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, gain.index)
    ax.invert_yaxis()
    ax.set_xlabel("change in forecast loss compared with HAR, % (left of zero = better)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/cross_market")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    folder = Path(args.data)
    if args.download:
        download(folder / "closes.csv")
    closes = pd.read_csv(folder / "closes.csv", index_col=0, parse_dates=True)
    cfg = dataclasses.replace(Config(), feature_cols=FEATURES)

    tables, losses = {}, {}
    for ticker, name in MARKETS.items():
        px = closes[ticker].dropna()
        fc = forecast_all(index_features(px), px, cfg, H, n_jobs=args.jobs)
        realised = forward_variance(px.pct_change(), H)
        tables[name] = score_forecasts(fc, realised, H)
        ok = fc.assign(y=realised.reindex(fc.index)).dropna()
        losses[name] = ok.drop(columns="y").apply(lambda f: qlike(f, ok["y"]))
        print(f"\n{name}\n", tables[name][["QLIKE", "dQLIKE", "DM_t", "DM_p", "days"]].round(4).to_string(), flush=True)
    acc = pd.concat(tables, names=["market"])
    acc.to_csv(folder / "accuracy.csv")

    others = {m: v for m, v in losses.items() if "NIFTY" not in m}
    models = [c for c in next(iter(losses.values())) if c != "HAR"]
    pooled = pd.DataFrame([{"sample": s, "model": m, **pooled_dm(d, m, H)}
                           for s, d in (("all six", losses), ("without India", others)) for m in models])
    control = [{"sample": s, "model": "HAR+returns+KMeans", "against": "HAR+returns",
                **pooled_dm(d, "HAR+returns+KMeans", H, "HAR+returns")}
               for s, d in (("all six", losses), ("without India", others))]
    pooled = pd.concat([pooled.assign(against="HAR"), pd.DataFrame(control)], ignore_index=True)
    pooled.to_csv(folder / "pooled.csv", index=False)
    print("\nPooled over markets, loss minus benchmark (negative = better)\n", pooled.round(4).to_string(index=False))

    plot(acc, folder / "figure.png")


if __name__ == "__main__":
    main()

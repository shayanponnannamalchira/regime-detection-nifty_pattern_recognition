#!/usr/bin/env python
"""
Robustness of the headline results to choices that should NOT matter.

    python robustness.py                 # seeds x methods, and K = 2/3/4   (~45 min, the AE dominates)
    python robustness.py --no-ae         # a few minutes

1. Seed sensitivity: rerun the whole walk-forward with different random seeds. A real effect should not
   depend on the seed; if the "best" strategy's Sharpe swings a lot across seeds, its headline number is luck.
2. K sensitivity: rerun with K = 2, 3, 4 regimes. Reported as robustness, NOT used to pick K.

Every run uses the pre-specified `risk_off_top` rule, futures-style costs and execution lag 2, evaluated
on the same out-of-sample window as buy-and-hold. Writes results/real/seed_robustness.csv and
results/real/k_robustness.csv.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
warnings.filterwarnings("ignore")

from regimes.backtest import cost_profiles, exposure_buyhold, metrics, regime_exposure, run_backtest  # noqa: E402
from regimes.config import Config  # noqa: E402
from regimes.data import load_real  # noqa: E402
from regimes.features import compute_features  # noqa: E402
from regimes.walkforward import walk_forward  # noqa: E402


def evaluate(px, X, cfg, k, methods):
    labels, blocks = walk_forward(X, cfg, k, methods=methods, verbose=False)
    start = X.index[cfg.min_train_days]
    fwd = px.pct_change().shift(-1).reindex(X.index)
    cp = cost_profiles(cfg.slippage_bps)["futures"]
    runs = {"BuyHold": run_backtest(px, exposure_buyhold(px.index, start), cp, cfg.cash_rate, cfg.exec_lag)}
    for m in methods:
        e = regime_exposure(labels[m], blocks[m], fwd, k, "risk_off_top").reindex(px.index)
        runs[m] = run_backtest(px, e, cp, cfg.cash_rate, cfg.exec_lag)
    common = None
    for df in runs.values():
        common = df.index if common is None else common.intersection(df.index)
    return {n: metrics(df.loc[common], cfg.cash_rate) for n, df in runs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ae", action="store_true")
    ap.add_argument("--seeds", default="42,1,2,3,4")
    ap.add_argument("--out", default="results/real")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = Config()
    data = load_real(base)
    px = data.index_close
    X = compute_features(data, base)
    methods = ("HMM", "GMM", "KMeans") + (() if args.no_ae else ("AE",))
    keep = ["CAGR", "Sharpe", "MaxDD", "TimeInMkt"]

    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        cfg = Config(seed=seed)
        res = evaluate(px, X, cfg, cfg.n_regimes, methods)
        for m in methods:
            rows.append({"seed": seed, "method": m, **{c: res[m][c] for c in keep}})
        bh = res["BuyHold"]
        print(f"seed {seed:3d}: " + " | ".join(f"{m} Sharpe {res[m]['Sharpe']:.2f}" for m in methods)
              + f" | BuyHold {bh['Sharpe']:.2f}   ({time.time() - t0:.0f}s)", flush=True)
    seeds = pd.DataFrame(rows)
    seeds.to_csv(out / "seed_robustness.csv", index=False)
    agg = seeds.groupby("method")[["Sharpe", "MaxDD", "CAGR"]].agg(["mean", "std", "min", "max"]).round(3)
    agg.to_csv(out / "seed_robustness_summary.csv")
    print("\nAcross seeds (risk_off_top, futures costs, lag 2):\n", agg, "\nBuyHold Sharpe", round(bh["Sharpe"], 3))

    rows = []
    for k in (2, 3, 4):
        cfg = Config()
        res = evaluate(px, X, cfg, k, ("HMM", "GMM", "KMeans", "VolQ"))
        for m, r in res.items():
            rows.append({"K": k, "strategy": m, **{c: r[c] for c in keep}})
        print(f"K={k}: " + " | ".join(f"{m} {r['Sharpe']:.2f}/{r['MaxDD']:.0%}" for m, r in res.items()), flush=True)
    kdf = pd.DataFrame(rows)
    kdf.to_csv(out / "k_robustness.csv", index=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
End-to-end runner.

    python run_pipeline.py --source real                 # NIFTY 50 via yfinance (needs internet)
    python run_pipeline.py --source synthetic --quick    # offline sanity check with planted regimes

Outputs go to results/<source>/ : figures/, CSV tables, run_meta.json, summary.md
"""
import argparse
import dataclasses
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")          # headless: write PNGs, never open windows
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from regimes import plots as P  # noqa: E402
from regimes.backtest import bootstrap_table, build_strategies, run_grid  # noqa: E402
from regimes.config import Config  # noqa: E402
from regimes.data import data_quality_report, load_real  # noqa: E402
from regimes.evaluation import (  # noqa: E402
    ari_matrix,
    ari_vs_truth,
    event_alignment,
    feature_profile,
    select_k,
    stability_table,
)
from regimes.features import compute_features  # noqa: E402
from regimes.informativeness import incremental_vol_test, regime_conditional_table  # noqa: E402
from regimes.models import BASELINE_METHODS, MAIN_METHODS, REGISTRY, spectral_labels  # noqa: E402
from regimes.nowcast import nowcast, nowcast_markdown  # noqa: E402
from regimes.synthetic import make_synthetic  # noqa: E402
from regimes.walkforward import walk_forward  # noqa: E402

warnings.filterwarnings("ignore")


def md(df: pd.DataFrame, fmt="{:.3f}") -> str:
    """Tiny markdown-table writer (avoids needing the 'tabulate' package)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, vals in zip(df.index, df.itertuples(index=False)):   # positional: safe with duplicate index labels
        cells = [str(i)] + [("" if (isinstance(v, (float, np.floating)) and np.isnan(v)) else
                             fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)) for v in vals]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["real", "synthetic"], default="real")
    ap.add_argument("--k", type=int, default=None, help="number of regimes (default: config, 3)")
    ap.add_argument("--quick", action="store_true", help="fewer refits/restarts for a fast smoke run")
    ap.add_argument("--no-ae", action="store_true", help="skip the autoencoder method")
    ap.add_argument("--refresh", action="store_true", help="re-download data instead of using the cache")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = Config()
    if args.k:
        cfg.n_regimes = args.k
    if args.quick:
        cfg.refit_every, cfg.n_init, cfg.bootstrap_reps, cfg.hmm_max_iter = 126, 2, 500, 60
    k = cfg.n_regimes
    main_methods = tuple(m for m in MAIN_METHODS if not (args.no_ae and m == "AE"))
    all_methods = main_methods + BASELINE_METHODS
    out = Path(args.out) / args.source
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ------------------------------------------------------------------ 1. data + features
    print("[1/6] data + features", flush=True)
    data = make_synthetic() if args.source == "synthetic" else load_real(cfg, refresh=args.refresh)
    px = data.index_close
    X = compute_features(data, cfg)
    Xv, vol_idx = X.to_numpy(), list(X.columns).index(cfg.vol_col)
    print(f"  index days {len(px)} | feature rows {len(X)} | constituents used {data.stock_close.shape[1]} "
          f"| {X.index[0].date()} -> {X.index[-1].date()}")
    X.to_csv(out / "features.csv")
    px.rename("close").to_frame().to_csv(out / "index_close.csv")
    dq = None
    if data.coverage is not None:
        data.coverage.to_csv(out / "constituent_coverage.csv")
        dq = data_quality_report(data)
        (out / "data_quality.json").write_text(json.dumps(dq, indent=2))

    # ------------------------------------------------------------------ 2. descriptive (full-sample) fits
    print("[2/6] descriptive full-sample fits (IN-SAMPLE: for pattern analysis only, not for trading claims)", flush=True)
    desc, fitted = {}, {}
    for m in all_methods:
        mdl = REGISTRY[m](cfg, k, vol_idx, seed=cfg.seed).fit(Xv)
        fitted[m] = mdl
        desc[m] = mdl.predict_smoothed(Xv) if m == "HMM" else mdl.predict(Xv)   # HMM: Viterbi (uses future, descriptive)
    desc["Spectral"] = spectral_labels(Xv, k, vol_idx, cfg.seed)
    desc = pd.DataFrame(desc, index=X.index)
    desc.to_csv(out / "labels_descriptive.csv")

    stab_desc = {m: stability_table(desc[m].to_numpy(), k) for m in desc.columns}
    ari_desc = ari_matrix(desc)
    ev_desc = event_alignment(desc, k, cfg.events)
    ari_desc.to_csv(out / "ari_descriptive.csv")
    ev_desc.to_csv(out / "events_descriptive.csv")
    profile_hmm = feature_profile(X, desc["HMM"].to_numpy())
    profile_hmm.to_csv(out / "hmm_feature_profile.csv")

    for m in main_methods:
        P.plot_regime_price(px.loc[X.index], desc[m], f"{m} regimes (full-sample fit, in-sample)", fig / f"price_{m}.png")
    P.plot_method_strips(desc, k, "Regime labels by method (full-sample fit)", fig / "method_strips_descriptive.png")
    P.plot_transition_diagram(fitted["HMM"].ordered_transmat, stab_desc["HMM"]["share_of_days"].to_numpy(),
                              "HMM transition diagram (model-implied)", fig / "transition_hmm.png")
    P.plot_feature_distributions(X, desc["HMM"].to_numpy(), k, "Feature distributions per HMM regime", fig / "features_hmm.png")
    P.plot_heatmap(ari_desc, "Adjusted Rand index between methods (descriptive fit)", fig / "ari_descriptive.png", vmin=0, vmax=1)
    P.plot_heatmap(ev_desc.T, "% of event days in the most turbulent regime (descriptive fit)",
                   fig / "events_descriptive.png", fmt="{:.0%}", cmap="magma", vmin=0, vmax=1)
    if "AE" in fitted:
        lab_ae = desc["AE"].to_numpy()[cfg.ae_window - 1:]
        P.plot_latent_space(fitted["AE"].latent(Xv), lab_ae, X.index[cfg.ae_window - 1:],
                            f"Autoencoder latent space ({fitted['AE'].backend} backend)", fig / "latent_space.png")

    print("[3/6] model selection (BIC / silhouette over K)", flush=True)
    sel = select_k(X, cfg)
    sel.to_csv(out / "model_selection.csv")
    P.plot_model_selection(sel, fig / "model_selection.png")

    # ------------------------------------------------------------------ 4. walk-forward
    print("[4/6] walk-forward labelling (expanding window, causal)", flush=True)
    oos, blocks = walk_forward(X, cfg, k, methods=all_methods)
    oos.to_csv(out / "labels_oos.csv")
    first_oos = X.index[cfg.min_train_days]
    oos_v = oos.loc[first_oos:]
    stab_oos = {m: stability_table(oos_v[m].to_numpy(), k) for m in oos_v.columns}
    ari_oos = ari_matrix(oos_v)
    ev_oos = event_alignment(oos_v, k, cfg.events)
    ari_oos.to_csv(out / "ari_oos.csv")
    ev_oos.to_csv(out / "events_oos.csv")
    P.plot_method_strips(oos_v, k, "Out-of-sample regime labels (walk-forward, causal)", fig / "method_strips_oos.png")
    P.plot_heatmap(ari_oos, "Adjusted Rand index between methods (out-of-sample)", fig / "ari_oos.png", vmin=0, vmax=1)
    P.plot_regime_price(px.loc[oos_v.index], oos_v["HMM"], "HMM regimes - out-of-sample (walk-forward)", fig / "price_HMM_oos.png")

    # ------------------------------------------------------------------ 5. backtest
    print("[5/6] backtest (costs, lags, bootstrap)", flush=True)
    strategies = build_strategies(px, X.index, oos, blocks, k, cfg)
    grid, curves = run_grid(px, strategies, cfg)
    boot = bootstrap_table(curves, cfg)
    grid.to_csv(out / "backtest_grid.csv", index=False)
    boot.to_csv(out / "bootstrap_sharpe_diff.csv")
    shown = {n: c for n, c in curves.items() if n in ("BuyHold", "Trend200", "VolFilter") or n.endswith("risk_off_top")}
    P.plot_equity(shown, f"Walk-forward equity curves (futures costs, exec lag {cfg.exec_lag})", fig / "equity_curves.png")
    pd.DataFrame({n: (1 + c["ret"]).cumprod() for n, c in curves.items()}).to_csv(out / "equity_curves.csv")

    # ------------------------------------------------------------------ 5b. do regimes predict the future?
    print("[5b] regime informativeness (forward returns / vol by out-of-sample regime)", flush=True)
    fwd_tbl = regime_conditional_table(oos_v, px)
    inc_tbl = incremental_vol_test(oos_v, px, X[cfg.vol_col], k)
    fwd_tbl.to_csv(out / "regime_forward_outcomes.csv")
    inc_tbl.to_csv(out / "incremental_vol_test.csv")
    P.plot_forward_outcomes(fwd_tbl, k, fig / "forward_outcomes.png")

    # ------------------------------------------------------------------ 5c. nowcast (today's regime)
    print("[5c] nowcast: regime as of the latest close", flush=True)
    nc = nowcast(X, px, cfg, k, all_methods)
    (out / "nowcast.json").write_text(json.dumps(nc, indent=2))

    truth_txt = ""
    if data.true_regimes is not None:
        a_d = ari_vs_truth(desc[list(all_methods) + ["Spectral"]], data.true_regimes)
        a_o = ari_vs_truth(oos_v, data.true_regimes)
        tr = data.true_regimes.loc[oos_v.index]
        crisis = (tr == 2)
        pr = {m: ((oos_v[m] == k - 1) & crisis).sum() / max((oos_v[m] == k - 1).sum(), 1) for m in oos_v.columns}
        rc = {m: ((oos_v[m] == k - 1) & crisis).sum() / max(crisis.sum(), 1) for m in oos_v.columns}
        truth_df = pd.DataFrame({"ARI_descriptive": a_d, "ARI_oos": a_o,
                                 "crisis_recall_oos": pd.Series(rc), "crisis_precision_oos": pd.Series(pr)})
        truth_df.to_csv(out / "synthetic_recovery.csv")
        truth_txt = ("\n## Synthetic ground-truth recovery (planted 3-state Markov chain)\n\n" + md(truth_df) +
                     "\n\n*Recovery of planted regimes is a code/method sanity check. Backtest numbers on synthetic data "
                     "are meaningless (the planted crisis regime has negative drift by construction).*\n")

    # ------------------------------------------------------------------ 6. summary
    print("[6/6] writing summary", flush=True)
    head = grid[(grid.cost == "futures") & (grid.lag == cfg.exec_lag)].set_index("strategy")
    cols = ["CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "Calmar", "TimeInMkt", "Turnover/yr", "CostDrag_bps/yr"]
    bh = head.loc["BuyHold"]
    ml = [s for s in head.index if s.split("|")[0] in main_methods]
    best = head.loc[ml, "Sharpe"].idxmax()
    brow = boot.loc[best]
    n_tested = len(ml)
    sig_pos = [s for s in boot.index if boot.loc[s, "ci_lo"] > 0 and s.split("|")[0] in main_methods]
    refs = ["Trend200", "VolFilter", "VolQ|risk_off_top"]
    best_ref = head.loc[refs, "Sharpe"].idxmax()
    beats_ref = head.loc[best, "Sharpe"] > head.loc[best_ref, "Sharpe"]
    verdict = [
        f"* Buy-and-hold (out-of-sample window, futures-style costs, exec lag {cfg.exec_lag}): Sharpe {bh.Sharpe:.2f}, "
        f"CAGR {bh.CAGR:.1%}, max drawdown {bh.MaxDD:.1%}.",
        f"* Best of the {n_tested} ML regime strategies by Sharpe: **{best}** - Sharpe {head.loc[best, 'Sharpe']:.2f}, "
        f"CAGR {head.loc[best, 'CAGR']:.1%}, max drawdown {head.loc[best, 'MaxDD']:.1%}.",
        f"* Sharpe difference vs buy-and-hold for that strategy: {brow.obs_diff:+.2f} "
        f"(95% block-bootstrap CI [{brow.ci_lo:+.2f}, {brow.ci_hi:+.2f}]) -> "
        + ("the CI excludes zero on the positive side." if brow.ci_lo > 0 else
           "**the CI includes zero: no statistically distinguishable edge in Sharpe.**"),
        f"* {len(sig_pos)} of {n_tested} ML strategies have a bootstrap CI entirely above zero"
        f"{' (' + ', '.join(sig_pos) + ')' if sig_pos else ''}. With {n_tested} strategies tested, expect about "
        f"{0.025 * n_tested:.1f} to clear that bar by luck alone, so the best one is selection-biased.",
        f"* Drawdown: buy-and-hold {bh.MaxDD:.1%}; regime strategies range {head.loc[ml, 'MaxDD'].min():.1%} to "
        f"{head.loc[ml, 'MaxDD'].max():.1%}.",
        f"* Non-ML references: Trend200 Sharpe {head.loc['Trend200', 'Sharpe']:.2f}, VolFilter Sharpe "
        f"{head.loc['VolFilter', 'Sharpe']:.2f}, VolQ|risk_off_top Sharpe {head.loc['VolQ|risk_off_top', 'Sharpe']:.2f}.",
        f"* Does the best ML strategy ({best}, Sharpe {head.loc[best, 'Sharpe']:.2f}) beat the best simple non-ML rule "
        f"({best_ref}, Sharpe {head.loc[best_ref, 'Sharpe']:.2f})? "
        + (f"**On the point estimate, yes - but** this compares the best of {n_tested} ML strategies with the best of "
           f"{len(refs)} simple rules (selection bias favours the larger pool), and the ML strategy's own CI vs "
           "buy-and-hold " + ("excludes" if brow.ci_lo > 0 else "includes") + " zero. Treat it as suggestive, not proven."
           if beats_ref else "**No.** A regime model only earns its complexity if it beats these simple rules."),
    ]
    # risk-reduction view: same-ish return with a smaller drawdown is the realistic use of a regime signal
    rot = [s for s in ml if s.endswith("risk_off_top")]
    dd_better = [s for s in rot if head.loc[s, "MaxDD"] > bh.MaxDD + 0.05 and head.loc[s, "CAGR"] > bh.CAGR - 0.015]
    dd_list = ", ".join(f"{s.split('|')[0]} {head.loc[s, 'MaxDD']:.1%}" for s in dd_better)
    verdict.append(
        f"* Risk view: {len(dd_better)} of {len(rot)} pre-specified `risk_off_top` strategies cut max drawdown by more than "
        f"5 points while giving up less than 1.5 points of CAGR" + (f" ({dd_list} vs {bh.MaxDD:.1%})." if dd_better else "."))
    stab_tbl = pd.concat({m: stab_oos[m] for m in oos_v.columns}, names=["method"]).round(3)
    stab_tbl.index = [f"{m} R{r}" for m, r in stab_tbl.index]
    stab_tbl["n_spells"] = stab_tbl["n_spells"].astype(int)
    sw = pd.Series({m: stab_oos[m].attrs.get("switches_per_year", np.nan) for m in oos_v.columns}, name="switches/yr")
    robust = grid.pivot_table(index='strategy', columns=['cost', 'lag'], values='Sharpe').round(2)
    robust.columns = [f"{c} / lag{l}" for c, l in robust.columns]
    robust.index.name = "strategy"
    src_note = ("**SYNTHETIC DATA - these numbers validate the code, not markets.**\n\n"
                if args.source == "synthetic" else "")
    summary = f"""# Results summary ({args.source})

{src_note}Generated {time.strftime('%Y-%m-%d %H:%M')} by `run_pipeline.py`. Walk-forward: expanding window, first {cfg.min_train_days} days
for the initial fit, refit every {cfg.refit_every} days, K = {k}. Out-of-sample window starts {first_oos.date()}.

## Frank verdict (auto-generated from the numbers below)

{chr(10).join(verdict)}

## Regime today (nowcast)

{nowcast_markdown(nc)}

## Do the regimes predict the future? (out-of-sample labels, next 21 trading days)

{md(fwd_tbl.round(3).reset_index().set_index("method"))}

Does the regime label predict next-month volatility **beyond** today's realised vol? (OLS on non-overlapping
21-day samples; F-test on the regime dummies; averaged over 5 sampling offsets)

{md(inc_tbl.round(4))}

`VolQ` is built from current vol alone, so it should add ~nothing here: it is the control.

## Headline backtest - futures-style Indian costs (STT 0.05% sell), {cfg.slippage_bps:g} bp slippage/side, exec lag {cfg.exec_lag}

{md(head[cols].round(3))}

## Sharpe difference vs buy-and-hold (block bootstrap, {cfg.bootstrap_reps} reps)

{md(boot.round(3))}

## Robustness: Sharpe by cost profile and execution lag

{md(robust)}

## Out-of-sample regime stability (walk-forward labels)

{md(stab_tbl)}

Regime switches per year (out-of-sample): {', '.join(f'{m} {v:.1f}' for m, v in sw.items())}

## Agreement between methods - adjusted Rand index (out-of-sample)

{md(ari_oos.round(2))}

## Event alignment: % of days in the most turbulent regime

Out-of-sample (NaN = event lies inside the initial training window, so no out-of-sample labels exist):

{md(ev_oos.round(2))}

Descriptive full-sample fit (in-sample, includes 2008):

{md(ev_desc.round(2))}

## Model selection (full sample; descriptive)

{md(sel.round(3))}

## Feature means per HMM regime (descriptive fit)

{md(profile_hmm.round(3))}
{truth_txt}
## Run metadata

See `run_meta.json`. HMM backend: {fitted['HMM'].backend}; AE backend: {fitted['AE'].backend if 'AE' in fitted else 'n/a'}.
"""
    if dq:
        summary += "\n## Data quality\n\n" + "\n".join(f"* {a}: {b}" for a, b in dq.items()) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    meta = {"source": args.source, "python": platform.python_version(), "config": dataclasses.asdict(cfg),
            "hmm_backend": fitted["HMM"].backend, "ae_backend": fitted["AE"].backend if "AE" in fitted else None,
            "n_constituents": int(data.stock_close.shape[1]), "first_feature_date": str(X.index[0].date()),
            "last_feature_date": str(X.index[-1].date()), "first_oos_date": str(first_oos.date()),
            "runtime_sec": round(time.time() - t_start, 1)}
    for lib in ("numpy", "pandas", "sklearn", "scipy", "hmmlearn", "torch", "yfinance"):
        try:
            meta[lib] = __import__(lib).__version__
        except Exception:
            meta[lib] = None
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nDone in {meta['runtime_sec']}s -> {out}/summary.md")


if __name__ == "__main__":
    main()

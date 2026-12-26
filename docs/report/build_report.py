#!/usr/bin/env python
"""
Build docs/Project_Report.pdf from the committed results, so the report cannot drift from the numbers.

    python docs/report/build_report.py          # needs Chrome or Edge; fonts are Bahnschrift and Sitka (Windows)

Every figure is drawn as SVG from results/real/. Layout and wording live in report.html.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results" / "real"
CALM, TRANS, TURB, INK, GREY = "#9fb6cc", "#4a6fb3", "#d11f66", "#1a2350", "#6b7390"
REGIME = [CALM, TRANS, TURB]
NAMES = {"HMM": "Hidden Markov model", "GMM": "Gaussian mixture", "KMeans": "K-means", "AE": "LSTM autoencoder",
         "VolQ": "Volatility thirds (no ML)"}


def read(name, **kw):
    return pd.read_csv(RES / name, **kw)


def dated(name):
    return read(name, index_col=0, parse_dates=True)


def text(x, y, s, size=3.1, fill=INK, anchor="start", weight=400):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def line(x1, y1, x2, y2, stroke=INK, w=0.25, extra=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{w}" {extra}/>'


def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" width="{w}mm" height="{h}mm" role="img" aria-label="{label}">{"".join(body)}</svg>'


def signed(v, d=2):
    return f"{v:+.{d}f}".replace("-", "\u2212")


def pct(v, d=1):
    return f"{v:.{d}%}".replace("-", "\u2212")


# ---------------------------------------------------------------- figures (all units are millimetres)
def trace(px, labels):
    """Page-wide trace: one line per trading day, length = that day's return, colour = the regime called that day."""
    w, up, down, mm = 210, 30, 43, 3.2                          # mm of height per 1% move
    r = px.pct_change().reindex(labels.index).to_numpy() * 100
    x = np.linspace(0, w, len(r))
    out = []
    for k, colour in enumerate(REGIME):
        d = "".join(f"M{x[i]:.2f} {up}V{up - r[i] * mm:.2f}" for i in np.flatnonzero(labels.to_numpy() == k))
        out.append(f'<path d="{d}" stroke="{colour}" stroke-width="0.11" fill="none"/>')
    for year in range(2013, 2027, 2):
        i = labels.index.searchsorted(pd.Timestamp(year, 1, 1))
        out.append(text(x[i], up + down - 1, year, 3, GREY))
    worst = int(np.argmin(r))
    out.append(text(x[worst] + 2, up - r[worst] * mm - 6, f"{labels.index[worst]:%d %B %Y}: {pct(r[worst] / 100, 0)}", 3.2))
    return svg(w, up + down, out, "Daily NIFTY 50 returns coloured by HMM regime")


def walk_diagram():
    out, w = [], 118
    for i in range(4):
        y, train = 3 + i * 7, 46 + i * 15
        out.append(f'<rect x="0" y="{y}" width="{train}" height="4.4" fill="{CALM}"/>')
        out.append(f'<rect x="{train}" y="{y}" width="15" height="4.4" fill="{TURB}"/>')
        gap = 35 if i == 0 else 0                               # leave room for the label on the first row
        out.append(line(train + 15 + gap, y + 2.2, w, y + 2.2, GREY, 0.2, 'stroke-dasharray="0.8 0.8"'))
    out += [text(1.5, 6.3, "learn from the past", 3), text(63, 6.3, "label the next 63 days", 3)]
    return svg(w, 30, out, "Expanding training window followed by a 63-day test block")


def risk_dots(fwd):
    """Next-month volatility after each label, one row per method."""
    out, x0, x1, lo, hi = [], 40, 116, 0.10, 0.28
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    for v in (0.10, 0.15, 0.20, 0.25):
        out += [line(sx(v), 5, sx(v), 42, "#d9deea", 0.2), text(sx(v), 3.4, f"{v:.0%}", 2.9, GREY, "middle")]
    for i, (m, name) in enumerate(NAMES.items()):
        y = 10 + i * 7
        v = [fwd.loc[(m, r), "fwd_21d_vol"] for r in range(3)]
        out += [text(0, y + 1, name, 3.1), line(sx(min(v)), y, sx(max(v)), y, "#c3cbdc", 0.5)]
        out += [f'<circle cx="{sx(v[r]):.2f}" cy="{y}" r="1.5" fill="{REGIME[r]}"/>' for r in range(3)]
    return svg(118, 43, out, "Average volatility in the month after each label")


def loss_bars(acc):
    names = {"GJR-GARCH": "GJR-GARCH", "HAR+KMeans": "HAR with K-means regimes", "HAR": "HAR", "HAR+HMM": "HAR with HMM regimes",
             "HAR+VIX": "HAR with India VIX", "Combination": "GARCH and VIX average", "HAR+returns": "HAR with recent returns",
             "EWMA": "EWMA (RiskMetrics)", "Trailing": "Last 21 days repeated", "HMM": "HMM regimes alone"}
    out, x0 = [], 42
    for i, (m, v) in enumerate(acc["QLIKE"].reindex(names).sort_values().items()):
        y = 1 + i * 6.2
        w = v / 0.4 * 62
        out += [text(0, y + 3.2, names[m], 3.1),
                f'<rect x="{x0}" y="{y}" width="{w:.2f}" height="4.4" fill="{TURB if m in ("HMM", "HAR+HMM", "HAR+KMeans") else CALM}"/>',
                text(x0 + w + 1.5, y + 3.2, f"{v:.3f}", 3.1)]
    return svg(118, 63, out, "Forecast loss by model, lower is better")


def market_dots(acc):
    """Change in forecast loss against HAR in each market: with K-means, and with recent returns instead."""
    q = acc["QLIKE"].unstack("model")
    gain = q[["HAR+KMeans", "HAR+returns", "HAR+HMM"]].div(q["HAR"], axis=0) - 1
    order = ["India, NIFTY 50", "US, S&P 500", "UK, FTSE 100", "Germany, DAX", "Japan, Nikkei 225", "Hong Kong, Hang Seng"]
    out, x0, x1, lo, hi = [], 40, 116, -0.10, 0.05
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    for v in (-0.10, -0.05, 0, 0.05):
        out += [line(sx(v), 5, sx(v), 46, INK if v == 0 else "#d9deea", 0.35 if v == 0 else 0.2),
                text(sx(v), 3.4, signed(v * 100, 0) + "%" if v else "0", 2.9, INK if v == 0 else GREY, "middle")]
    for i, m in enumerate(order):
        y = 9.5 + i * 6.6
        out.append(text(0, y + 1, m.replace("&", "&amp;"), 3.1))
        out += [f'<circle cx="{sx(gain.loc[m, c]):.2f}" cy="{y + dy}" r="1.4" fill="{colour}"/>'
                for c, colour, dy in (("HAR+HMM", CALM, 0), ("HAR+returns", TRANS, 1.2), ("HAR+KMeans", TURB, -1.2))]
    return svg(118, 47, out, "Change in forecast loss against HAR in six markets")


def sharpe_gaps(boot):
    """Sharpe difference vs buy-and-hold with its 95% interval."""
    show = {"AE|risk_off_top": "LSTM autoencoder", "GMM|risk_off_top": "Gaussian mixture", "HMM|risk_off_top": "Hidden Markov model",
            "KMeans|risk_off_top": "K-means", "VolFilter": "One-line volatility rule", "VolQ|risk_off_top": "Volatility thirds"}
    out, x0, x1, lo, hi = [], 40, 116, -0.5, 0.5
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    for v in (-0.4, -0.2, 0.2, 0.4):
        out += [line(sx(v), 5, sx(v), 45, "#d9deea", 0.2), text(sx(v), 3.4, signed(v, 1), 2.9, GREY, "middle")]
    out += [line(sx(0), 5, sx(0), 45, INK, 0.35), text(sx(0), 3.4, "0", 2.9, INK, "middle")]
    for i, (k, name) in enumerate(show.items()):
        y, b = 9.5 + i * 6.6, boot.loc[k]
        out += [text(0, y + 1, name, 3.1), line(sx(b.ci_lo), y, sx(b.ci_hi), y, TRANS, 0.9),
                f'<circle cx="{sx(b.obs_diff):.2f}" cy="{y}" r="1.5" fill="{INK}"/>']
    return svg(118, 46, out, "Sharpe ratio minus buy-and-hold with 95 percent intervals")


# ---------------------------------------------------------------- tables
def table(head, rows):
    th = "".join(f"<th>{h}</th>" for h in head)
    return (f"<table><thead><tr>{th}</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def build_html() -> str:
    px = dated("index_close.csv")["close"]
    oos = dated("labels_oos.csv").loc["2012-01-20":]
    fwd = read("regime_forward_outcomes.csv", index_col=[0, 1])
    ev = read("events_oos.csv", index_col=0)
    grid = read("backtest_grid.csv")
    grid = grid[(grid.cost == "futures") & (grid.lag == 2)].set_index("strategy")
    boot = read("bootstrap_sharpe_diff.csv", index_col=0)
    acc = read("vol_forecast_accuracy.csv", index_col=0)
    seeds = read("seed_robustness.csv").groupby("method")["Sharpe"].agg(["mean", "min", "max"])
    roll = read("roll_costs.csv", index_col=0)
    prof = read("hmm_feature_profile.csv", index_col=0)
    rebound = read("turbulent_returns.csv", index_col=0)
    markets = pd.read_csv(ROOT / "results" / "cross_market" / "accuracy.csv", index_col=[0, 1])
    pooled = pd.read_csv(ROOT / "results" / "cross_market" / "pooled.csv")
    pooled = pooled[pooled["sample"] == "without India"].set_index(["model", "against"])["p"]
    check = pd.read_json(RES / "reality_check.json", typ="series")

    shares = oos["HMM"].value_counts(normalize=True)
    regimes = table(["", "Calm", "Transitional", "Turbulent"], [
        ["Yearly volatility", *(f"{np.exp(v):.0%}" for v in prof["log_rv_21"])],
        ["Average correlation between stocks", *(f"{v:.2f}" for v in prof["avg_corr"])],
        ["Return over the previous 21 days", *(pct(v) for v in prof["ret_21d"])],
        ["Share of days, 2012 to 2026", *(f"{shares[r]:.0%}" for r in range(3))]])
    events = table(["Days called turbulent", "COVID crash 2020", "Sell-off 2022", "Calm 2017"], [
        [n, *(f"{ev.loc[m, c]:.0%}" for c in ("COVID 2020", "Fed/War 2022", "Calm 2017"))] for m, n in NAMES.items()])
    trading = table(["Strategy", "Yearly return", "Sharpe", "Worst fall"], [
        [n, pct(grid.loc[s, "CAGR"]), f"{grid.loc[s, 'Sharpe']:.2f}", pct(grid.loc[s, "MaxDD"])] for s, n in (
            ("BuyHold", "Buy and hold"), ("VolFilter", "One-line volatility rule"), ("HMM|risk_off_top", "Hidden Markov model"),
            ("GMM|risk_off_top", "Gaussian mixture"), ("KMeans|risk_off_top", "K-means"),
            ("AE|risk_off_top", "LSTM autoencoder"))])
    return Template((HERE / "report.html").read_text(encoding="utf-8")).substitute(
        CALM=CALM, TRANS=TRANS, TURB=TURB, INK=INK, GREY=GREY,
        trace=trace(px, oos["HMM"]), walk=walk_diagram(), risk=risk_dots(fwd), loss=loss_bars(acc), gaps=sharpe_gaps(boot),
        regimes=regimes, events=events, trading=trading,
        days=f"{len(px):,}", last=f"{px.index[-1]:%d %B %Y}",
        covid=f"{ev.loc['HMM', 'COVID 2020']:.0%}", war=f"{ev.loc['HMM', 'Fed/War 2022']:.0%}",
        vol_turb=f"{fwd.loc[('HMM', 2), 'fwd_21d_vol']:.0%}", vol_calm=f"{fwd.loc[('HMM', 0), 'fwd_21d_vol']:.1%}",
        km_gain=f"{1 - acc.loc['HAR+KMeans', 'QLIKE'] / acc.loc['HAR', 'QLIKE']:.0%}", km_p=f"{acc.loc['HAR+KMeans', 'DM_p']:.2f}",
        markets=market_dots(markets), pool_km=f"{pooled['HAR+KMeans', 'HAR']:.2f}",
        pool_ctl=f"{pooled['HAR+returns+KMeans', 'HAR+returns']:.2f}",
        vix_gain=f"{1 - acc.loc['HAR+VIX', 'QLIKE'] / acc.loc['HAR', 'QLIKE']:.0%}", vix_p=f"{acc.loc['HAR+VIX', 'DM_p']:.3f}",
        rc_p=f"{check['p_value']:.2f}", bh=f"{grid.loc['BuyHold', 'Sharpe']:.2f}", ae=f"{grid.loc['AE|risk_off_top', 'Sharpe']:.2f}",
        ae_mean=f"{seeds.loc['AE', 'mean']:.2f}", ae_min=f"{seeds.loc['AE', 'min']:.2f}", ae_max=f"{seeds.loc['AE', 'max']:.2f}",
        hmm_min=f"{seeds.loc['HMM', 'min']:.2f}", hmm_max=f"{seeds.loc['HMM', 'max']:.2f}",
        roll_bh=f"{roll.loc['BuyHold', 'Sharpe_rolled']:.2f}", roll_hmm=f"{roll.loc['HMM|risk_off_top', 'Sharpe_rolled']:.2f}",
        hmm=f"{grid.loc['HMM|risk_off_top', 'Sharpe']:.2f}",
        gmm_t=f"{rebound.loc['GMM', 't']:.1f}", hmm_t=f"{rebound.loc['HMM', 't']:.1f}",
        gmm_spells=rebound.loc["GMM", "turbulent_spells"])


def find_browser() -> str:
    options = ["google-chrome", "chromium", "chrome", "msedge", r"C:\Program Files\Google\Chrome\Application\chrome.exe",
               r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
               "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    for o in options:
        if shutil.which(o) or Path(o).exists():
            return shutil.which(o) or o
    sys.exit("Chrome or Edge is needed to print the report to PDF.")


def main():
    out = ROOT / "docs" / "Project_Report.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(build_html(), encoding="utf-8")
        subprocess.run([find_browser(), "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""
Interactive results explorer.

    streamlit run app/dashboard.py

Reads the files written by `python run_pipeline.py` (default results/real/). No model is refit here,
so the dashboard is instant and shows exactly the numbers in summary.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ["#2a9d8f", "#e9c46a", "#e76f51", "#9b2226", "#6a4c93", "#457b9d"]
NAMES3 = ["calm", "transitional", "turbulent"]

st.set_page_config(page_title="NIFTY 50 regime detection", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_data
def load(res_dir: str):
    d = Path(res_dir)
    rd = lambda f, **kw: pd.read_csv(d / f, **kw) if (d / f).exists() else None  # noqa: E731
    out = {
        "px": rd("index_close.csv", index_col=0, parse_dates=True),
        "X": rd("features.csv", index_col=0, parse_dates=True),
        "desc": rd("labels_descriptive.csv", index_col=0, parse_dates=True),
        "oos": rd("labels_oos.csv", index_col=0, parse_dates=True),
        "grid": rd("backtest_grid.csv"),
        "boot": rd("bootstrap_sharpe_diff.csv", index_col=0),
        "eq": rd("equity_curves.csv", index_col=0, parse_dates=True),
        "ari_oos": rd("ari_oos.csv", index_col=0),
        "ev_oos": rd("events_oos.csv", index_col=0),
        "ev_desc": rd("events_descriptive.csv", index_col=0),
        "fwd": rd("regime_forward_outcomes.csv"),
        "inc": rd("incremental_vol_test.csv", index_col=0),
        "sel": rd("model_selection.csv", index_col=0),
        "profile": rd("hmm_feature_profile.csv", index_col=0),
        "seeds": rd("seed_robustness.csv"),
    }
    for f in ("run_meta.json", "nowcast.json"):
        out[f.split(".")[0]] = json.loads((d / f).read_text()) if (d / f).exists() else None
    return out


def regime_label(r: int, k: int) -> str:
    return f"{r} · {NAMES3[r]}" if k == 3 else f"Regime {r}"


def spans(lab: pd.Series):
    v, idx = lab.to_numpy(), lab.index
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        yield idx[i], idx[min(j + 1, len(idx) - 1)], int(v[i])
        i = j + 1


def price_chart(px_s: pd.Series, lab: pd.Series, k: int, title: str):
    lab = lab[lab >= 0]
    px_s = px_s.reindex(lab.index)
    fig = go.Figure()
    for a, b, r in spans(lab):
        fig.add_vrect(x0=a, x1=b, fillcolor=PALETTE[r], opacity=0.28, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=px_s.index, y=px_s.values, mode="lines", line=dict(color="#111", width=1.2),
                             name="NIFTY 50", hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f}<extra></extra>"))
    for r in range(k):  # legend entries for the shading
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=PALETTE[r],
                                 symbol="square"), name=regime_label(r, k)))
    fig.update_layout(title=title, yaxis_type="log", height=430, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.02, x=0), hovermode="x unified")
    return fig


# ----------------------------------------------------------------------------- sidebar
res_dirs = sorted(str(p) for p in (ROOT / "results").glob("*") if (p / "labels_oos.csv").exists())
if not res_dirs:
    st.error("No results found. Run `python run_pipeline.py --source real` first.")
    st.stop()
default = next((i for i, p in enumerate(res_dirs) if p.endswith("real")), 0)
res = st.sidebar.selectbox("Results folder", res_dirs, index=default, format_func=lambda p: Path(p).name)
D = load(res)
meta = D["run_meta"] or {}
k = int(meta.get("config", {}).get("n_regimes", 3))
first_oos = pd.Timestamp(meta.get("first_oos_date", D["oos"].index[0]))
methods = [c for c in D["oos"].columns]

st.sidebar.markdown("---")
st.sidebar.caption(f"Data: {meta.get('first_feature_date')} → {meta.get('last_feature_date')}  \n"
                   f"Out-of-sample from {first_oos.date()}  \nK = {k} regimes · refit every "
                   f"{meta.get('config', {}).get('refit_every')} days  \nHMM backend: {meta.get('hmm_backend')} · "
                   f"AE backend: {meta.get('ae_backend')}")
if "synthetic" in res:
    st.warning("Synthetic data: these numbers validate the code, not markets.")

st.title("Market regime detection on NIFTY 50")
st.caption("Unsupervised regimes (HMM · GMM · K-means · LSTM autoencoder) vs a one-line volatility baseline, "
           "evaluated strictly walk-forward with Indian transaction costs.")

tab_now, tab_reg, tab_pred, tab_bt, tab_agree = st.tabs(
    ["Today", "Regimes over time", "Do regimes predict?", "Backtest", "Agreement & events"])

# ----------------------------------------------------------------------------- today
with tab_now:
    nc = D["nowcast"]
    if nc is None:
        st.info("No nowcast.json in this folder.")
    else:
        c = nc["consensus"]
        cols = st.columns(4)
        cols[0].metric("As of", nc["as_of"])
        cols[1].metric("NIFTY 50", f"{nc['index_close']:,.0f}")
        cols[2].metric("21-day realised vol", f"{nc['features']['realised_vol_21d_ann']:.1%}")
        cols[3].metric("Consensus regime", c["name"].title(), f"{c['agreement']:.0%} of methods agree",
                       delta_color="off")
        h = nc["methods"].get("HMM", {})
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Each method's call today")
            st.dataframe(pd.DataFrame([{"method": m, "regime": regime_label(e["regime"], k),
                                        "days in regime": e["days_in_regime"]}
                                       for m, e in nc["methods"].items()]).set_index("method"),
                         width="stretch")
        with right:
            if "probabilities" in h:
                st.subheader("HMM regime probabilities")
                pr = pd.DataFrame({"today": h["probabilities"], "in 21 trading days": h["probabilities_in_21d"]})
                fig = go.Figure()
                for col, op in (("today", 1.0), ("in 21 trading days", 0.5)):
                    fig.add_trace(go.Bar(x=pr.index, y=pr[col], name=col, opacity=op,
                                         marker_color=PALETTE[:len(pr)], text=[f"{v:.0%}" for v in pr[col]]))
                fig.update_layout(barmode="group", height=300, yaxis_tickformat=".0%", margin=dict(t=10, b=10))
                st.plotly_chart(fig, width="stretch")
        if "recent_turbulent_prob" in h:
            pr = pd.Series(h["recent_turbulent_prob"], index=D["X"].index[-len(h["recent_turbulent_prob"]):])
            fig = px.area(pr, title="HMM: probability of the turbulent regime, last 3 months (causal filter)")
            fig.update_layout(showlegend=False, height=260, yaxis_tickformat=".0%", yaxis_range=[0, 1],
                              margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")
        st.caption("Models refit on all data up to the latest close; the HMM uses forward filtering only, "
                   "so today's call uses no information a live user wouldn't have. Not investment advice.")

# ----------------------------------------------------------------------------- regimes over time
with tab_reg:
    c1, c2, c3 = st.columns([1, 1, 2])
    view = c1.radio("Labels", ["Out-of-sample (walk-forward)", "Descriptive (full-sample fit)"])
    src = D["oos"].loc[first_oos:] if view.startswith("Out") else D["desc"]
    m = c2.selectbox("Method", [c for c in src.columns], index=0)
    lo, hi = src.index[0].date(), src.index[-1].date()
    rng = c3.slider("Date range", min_value=lo, max_value=hi, value=(lo, hi))
    lab = src[m].loc[str(rng[0]):str(rng[1])]
    st.plotly_chart(price_chart(D["px"]["close"], lab, k, f"{m}: {view.lower()}"), width="stretch")
    if view.startswith("Desc"):
        st.caption("Descriptive labels come from a model fit on the whole sample (HMM: Viterbi path). They use "
                   "future data and support pattern analysis only, never performance claims.")

    lab_ok = lab[lab >= 0]
    runs = (lab_ok != lab_ok.shift()).cumsum()
    spell = lab_ok.groupby(runs).agg(["first", "size"])
    st_tbl = pd.DataFrame({
        "share of days": lab_ok.value_counts(normalize=True).sort_index(),
        "spells": spell.groupby("first").size(),
        "mean spell (days)": spell.groupby("first")["size"].mean(),
    })
    st_tbl.index = [regime_label(int(r), k) for r in st_tbl.index]
    a, b = st.columns(2)
    a.subheader("Stability")
    a.dataframe(st_tbl.style.format({"share of days": "{:.1%}", "mean spell (days)": "{:.1f}"}),
                width="stretch")
    a.caption(f"Switches per year: {(len(spell) - 1) / (len(lab_ok) / 252):.1f}")
    if D["X"] is not None:
        feats = D["X"].reindex(lab_ok.index)
        prof = feats.groupby(lab_ok.values).mean()
        prof.index = [regime_label(int(r), k) for r in prof.index]
        prof["realised vol (ann.)"] = np.exp(prof["log_rv_21"])
        b.subheader("What each regime looks like (feature means)")
        b.dataframe(prof.style.format("{:.3f}").format({"realised vol (ann.)": "{:.1%}"}),
                    width="stretch")

# ----------------------------------------------------------------------------- predictive content
with tab_pred:
    st.markdown("A regime label is only worth having if the market **behaves differently after** it is issued. "
                "These use the out-of-sample labels only.")
    if D["fwd"] is not None:
        f = D["fwd"].copy()
        vol_col = [c for c in f.columns if c.endswith("_vol")][0]
        dd_col = [c for c in f.columns if c.startswith("P(")][0]
        ret_col = [c for c in f.columns if c.endswith("_ret_ann")][0]
        f["regime"] = [regime_label(int(r), k) for r in f["regime"]]
        a, b = st.columns(2)
        for col, ttl, box in ((vol_col, "Realised vol over the next 21 days", a),
                              (dd_col, "P(drawdown worse than −5% within 21 days)", b)):
            fig = px.bar(f, x="method", y=col, color="regime", barmode="group",
                         color_discrete_sequence=PALETTE, title=ttl)
            fig.update_layout(yaxis_tickformat=".0%", height=360, margin=dict(t=40, b=10), legend_title="")
            box.plotly_chart(fig, width="stretch")
        fig = px.bar(f, x="method", y=ret_col, color="regime", barmode="group", color_discrete_sequence=PALETTE,
                     title="Annualised index return over the next 21 days")
        fig.update_layout(yaxis_tickformat=".0%", height=320, margin=dict(t=40, b=10), legend_title="")
        st.plotly_chart(fig, width="stretch")
    if D["inc"] is not None:
        st.subheader("Information beyond today's volatility")
        st.markdown("OLS of log next-month vol on log current vol, **with vs without** regime dummies, on "
                    "non-overlapping 21-day samples. A small p-value means the regime knows something about "
                    "next month that today's vol does not. `VolQ` is built from current vol, so it is the control.")
        st.dataframe(D["inc"].style.format({"R2_vol_only": "{:.3f}", "R2_vol_plus_regime": "{:.3f}",
                                            "R2_gain": "{:+.3f}", "F_pvalue_median": "{:.4f}"}),
                     width="stretch")

# ----------------------------------------------------------------------------- backtest
with tab_bt:
    g = D["grid"]
    costs = list(dict.fromkeys(g["cost"]))
    c1, c2 = st.columns(2)
    cost = c1.selectbox("Cost profile", costs, index=costs.index("futures") if "futures" in costs else 0)
    lag = c2.selectbox("Execution lag", sorted(g["lag"].unique()), index=len(g["lag"].unique()) - 1,
                       format_func=lambda x: {1: "1 · trade at signal close (optimistic)",
                                              2: "2 · trade next close (default)"}.get(x, str(x)))
    tbl = g[(g.cost == cost) & (g.lag == lag)].set_index("strategy")
    cols = ["CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "Calmar", "TimeInMkt", "Turnover/yr", "CostDrag_bps/yr"]
    st.dataframe(tbl[cols].style.format({"CAGR": "{:.1%}", "AnnVol": "{:.1%}", "Sharpe": "{:.2f}",
                                         "Sortino": "{:.2f}", "MaxDD": "{:.1%}", "Calmar": "{:.2f}",
                                         "TimeInMkt": "{:.0%}", "Turnover/yr": "{:.1f}",
                                         "CostDrag_bps/yr": "{:.0f}"})
                 .background_gradient(subset=["Sharpe"], cmap="RdYlGn"), width="stretch")
    if D["eq"] is not None:
        eq = D["eq"]
        default_sel = [s for s in eq.columns if s in ("BuyHold", "Trend200", "VolFilter", "HMM|risk_off_top",
                                                      "VolQ|risk_off_top")]
        sel = st.multiselect("Equity curves (futures costs, default lag)", list(eq.columns), default=default_sel)
        if sel:
            fig = px.line(eq[sel], log_y=True)
            fig.update_layout(height=420, legend_title="", yaxis_title="growth of ₹1", margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            dd = eq[sel] / eq[sel].cummax() - 1
            fig = px.line(dd)
            fig.update_layout(height=260, legend_title="", yaxis_title="drawdown", yaxis_tickformat=".0%",
                              margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
    if D["boot"] is not None:
        b = D["boot"].sort_values("obs_diff")
        fig = go.Figure(go.Scatter(x=b["obs_diff"], y=b.index, mode="markers", marker=dict(size=9),
                                   error_x=dict(type="data", symmetric=False, array=b["ci_hi"] - b["obs_diff"],
                                                arrayminus=b["obs_diff"] - b["ci_lo"])))
        fig.add_vline(x=0, line_dash="dash", line_color="red")
        fig.update_layout(title="Sharpe(strategy) − Sharpe(buy-and-hold), 95% block-bootstrap CI",
                          height=40 + 28 * len(b), margin=dict(t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("CIs that cross the red line mean the strategy is not distinguishable from buy-and-hold. "
                   "With many strategies tested, roughly 2.5% of them would clear zero by luck alone.")

    if D["seeds"] is not None:
        st.subheader("Is it luck? Sharpe across random seeds")
        sd = D["seeds"]
        fig = px.strip(sd, x="method", y="Sharpe", color="method", hover_data=["seed", "MaxDD"])
        bh_sh = float(g[(g.cost == "futures") & (g.lag == 2) & (g.strategy == "BuyHold")]["Sharpe"].iloc[0])
        fig.add_hline(y=bh_sh, line_dash="dash", annotation_text="buy-and-hold")
        fig.update_traces(marker=dict(size=12))
        fig.update_layout(height=340, showlegend=False, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Whole walk-forward rerun with 5 seeds (risk_off_top, futures costs, lag 2). A real edge should not "
                   "depend on the seed: HMM and GMM don't; the autoencoder's best number is its luckiest draw.")

# ----------------------------------------------------------------------------- agreement
with tab_agree:
    a, b = st.columns(2)
    if D["ari_oos"] is not None:
        fig = px.imshow(D["ari_oos"], text_auto=".2f", zmin=0, zmax=1, color_continuous_scale="viridis",
                        title="Adjusted Rand index between methods (out-of-sample)")
        a.plotly_chart(fig, width="stretch")
    if D["ev_oos"] is not None:
        ev = D["ev_oos"].T
        fig = px.imshow(ev, text_auto=".0%", zmin=0, zmax=1, color_continuous_scale="magma",
                        title="% of event days labelled turbulent (out-of-sample)")
        b.plotly_chart(fig, width="stretch")
        b.caption("Blank = event lies in the initial training window (no out-of-sample labels). "
                  "'Calm 2017' is a control: a good detector should stay quiet there.")
    if D["sel"] is not None:
        st.subheader("Choosing K (full sample, descriptive)")
        s = D["sel"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(s[["BIC_HMM", "BIC_GMM"]], markers=True, title="BIC (lower is better)"),
                        width="stretch")
        c2.plotly_chart(px.line(s[[c for c in s.columns if c.startswith("sil")]], markers=True,
                                title="Silhouette (higher is better)"), width="stretch")
        st.caption("BIC keeps falling with K (fat tails reward extra states) while silhouette prefers small K. "
                   "K = 3 was fixed in advance; this sweep is reported, not used for tuning.")

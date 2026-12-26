"""
Interactive version of the study.

    pip install -r app/requirements.txt
    streamlit run app/dashboard.py

Reads the committed files in results/ and fits nothing, so it starts at once and cannot disagree with the README.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPO = "https://github.com/shayanponnannamalchira/regime-detection-nifty_pattern_recognition"
CALM, TRANS, TURB, INK, GRID = "#9fb6cc", "#4a6fb3", "#d11f66", "#1a2350", "#d9deea"
REGIMES = {0: ("Calm", CALM), 1: ("Transitional", TRANS), 2: ("Turbulent", TURB)}
METHODS = {"HMM": "Hidden Markov model", "GMM": "Gaussian mixture", "KMeans": "K-means", "AE": "LSTM autoencoder",
           "VolQ": "Volatility thirds (no ML)"}
STRATEGIES = {"BuyHold": "Buy and hold", "VolFilter": "One-line volatility rule", "Trend200": "200-day trend rule",
              **{f"{m}|risk_off_top": name for m, name in METHODS.items()}}
FORECASTS = {"Combination": "GARCH and VIX average", "HAR+VIX+KMeans": "HAR with VIX and K-means", "HAR+VIX": "HAR with India VIX",
             "GJR-GARCH": "GJR-GARCH", "HAR+returns+KMeans": "HAR with returns and K-means", "HAR+returns": "HAR with recent returns",
             "HAR+KMeans": "HAR with K-means", "HAR": "HAR", "HAR+HMM": "HAR with HMM", "EWMA": "EWMA (RiskMetrics)",
             "Trailing": "Last 21 days repeated", "HMM": "HMM alone"}
COSTS = {"futures": "Futures costs", "futures_slip5": "Futures with 5 bp slippage", "cash_delivery": "Cash delivery", "gross": "No costs"}
PERIODS = {"All, 2012 to 2026": ("2012-01-20", None), "COVID crash": ("2020-01-01", "2020-12-31"),
           "2022 sell-off": ("2022-01-01", "2022-12-31"), "Calm 2017": ("2017-01-01", "2017-12-31")}


@st.cache_data
def table(name, dated=False, **kw):
    return pd.read_csv(RESULTS / name, **({"index_col": 0, "parse_dates": True} if dated else kw))


@st.cache_data
def read_json(name):
    return json.loads((RESULTS / name).read_text())


def style(fig, height, **layout):
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=30, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color=INK, size=14), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def show(fig, key):
    # theme=None keeps the dark text on white, so charts stay readable if the visitor uses dark mode
    st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displayModeBar": False})


def by_regime(prices, labels):
    """Price line coloured by regime. Each day is joined to the next, so the line has no gaps."""
    fig = go.Figure()
    for r, (name, colour) in REGIMES.items():
        here = labels == r
        y = prices.where(here | here.shift(fill_value=False))
        fig.add_scatter(x=prices.index, y=y, name=name, mode="lines", line=dict(color=colour, width=2.4), connectgaps=False,
                        hovertemplate="%{x|%d %b %Y}: %{y:,.0f}<extra>" + name + "</extra>")
    fig = style(fig, 420)
    if len(prices) > 600:
        fig.update_yaxes(type="log", tickvals=[5000, 10000, 15000, 20000, 25000], tickformat=",")
    return fig


def filter_belief(rough, stay_calm, stay_rough, p_rough_calm=0.1, p_rough_turb=0.6, start=0.1):
    """Two-state forward filter: P(turbulent) after each day, using only the days so far."""
    p, out = start, []
    for day in rough:
        prior = p * stay_rough + (1 - p) * (1 - stay_calm)
        turb = prior * (p_rough_turb if day else 1 - p_rough_turb)
        calm = (1 - prior) * (p_rough_calm if day else 1 - p_rough_calm)
        p = turb / (turb + calm)
        out.append(p)
    return out


def regimes_tab():
    left, right = st.columns([1, 2])
    method = left.selectbox("Model", METHODS, format_func=METHODS.get)
    period = right.segmented_control("Period", PERIODS, default="All, 2012 to 2026") or "All, 2012 to 2026"
    lo, hi = PERIODS[period]
    labels = table("real/labels_oos.csv", dated=True)[method].loc[lo:hi]
    prices = table("real/index_close.csv", dated=True)["close"].reindex(labels.index)
    show(by_regime(prices, labels), "price")
    st.caption("NIFTY 50 close. Every label was made without seeing later days. Drag across the chart to zoom, double-click to reset.")

    ann = np.sqrt(252)
    ret = prices.pct_change()
    rows = {name: {"Share of days": (labels == r).mean(), "Volatility on those days": ret[labels == r].std() * ann}
            for r, (name, _) in REGIMES.items() if (labels == r).any()}
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("In this period")
        st.dataframe(pd.DataFrame(rows).T.style.format("{:.0%}"), width="stretch")
    with b:
        st.subheader("What happens next")
        fwd = table("real/regime_forward_outcomes.csv", index_col=[0, 1]).loc[method, "fwd_21d_vol"]
        fig = go.Figure(go.Bar(y=[REGIMES[r][0] for r in fwd.index], x=fwd, orientation="h",
                               marker_color=[REGIMES[r][1] for r in fwd.index],
                               text=[f"{v:.1%}" for v in fwd], textposition="outside", cliponaxis=False, hoverinfo="skip"))
        fig = style(fig, 170, bargap=0.35)
        fig.update_xaxes(visible=False, range=[0, 0.32])
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(fig, "next")
        st.caption("Average yearly volatility over the 21 days after each label, whole test period.")


def filter_tab():
    st.write("A hidden Markov model never sees the regime. It sees evidence and updates its belief one day at a time. "
             "Choose which days are rough and watch the belief move.")
    days = list(range(1, 21))
    rough = st.pills("Rough days", days, selection_mode="multi", default=[6, 11, 12, 13, 14])
    a, b = st.columns(2)
    stay_calm = a.slider("Chance that a calm day is followed by a calm day", 0.50, 0.99, 0.95, 0.01)
    stay_rough = b.slider("Chance that a turbulent day is followed by a turbulent day", 0.50, 0.99, 0.90, 0.01)
    seen = [d in rough for d in days]
    fig = go.Figure()
    fig.add_bar(x=days, y=[1 if s else 0 for s in seen], name="Rough day", marker_color=GRID, hoverinfo="skip")
    fig.add_scatter(x=days, y=filter_belief(seen, 0.5, 0.5), name="Without memory", mode="lines+markers",
                    line=dict(color=TRANS, dash="dot"),
                    hovertemplate="Day %{x}: %{y:.0%}<extra>Without memory</extra>")
    fig.add_scatter(x=days, y=filter_belief(seen, stay_calm, stay_rough), name="With memory (HMM)", mode="lines+markers",
                    line=dict(color=TURB, width=3), hovertemplate="Day %{x}: %{y:.0%}<extra>HMM</extra>")
    fig = style(fig, 360, bargap=0)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02], title="Belief that the market is turbulent")
    fig.update_xaxes(dtick=1, range=[0.5, 20.5], title="Day")
    show(fig, "filter")
    st.caption("A simplified two-state example. A rough day is six times as likely in a turbulent market (60%) as in a calm one (10%). "
               "The real model has three states and five measures. Each point uses only the days up to it, never later ones.")


def forecast_tab():
    acc = table("real/vol_forecast_accuracy.csv", index_col=0)
    without = st.toggle("Leave out 2020")
    if without:
        acc = table("real/vol_forecast_accuracy_ex2020.csv", index_col=0)
    acc = acc.sort_values("QLIKE", ascending=False)
    uses = [("HMM" in m or "KMeans" in m) for m in acc.index]
    gain = 1 - acc["QLIKE"] / acc.loc["HAR", "QLIKE"]
    st.subheader("Do regimes improve a forecast of next month's volatility?")
    st.write(f"No. India VIX does: adding it to HAR, the standard model, cuts the error by **{gain['HAR+VIX']:.0%}** "
             f"(p {p_text(acc.loc['HAR+VIX', 'DM_p'])}).")
    fig = go.Figure()
    for flag, name, colour in ((True, "Uses regimes", TURB), (False, "No regimes", CALM)):
        rows = acc[[u == flag for u in uses]]
        fig.add_bar(y=[FORECASTS[m] for m in rows.index], x=rows["QLIKE"], orientation="h", name=name, marker_color=colour,
                    text=[f"{v:.3f}" for v in rows["QLIKE"]], textposition="inside", insidetextanchor="end", textangle=0,
                    textfont_color="white" if flag else INK,
                    customdata=[p_text(p) if np.isfinite(p) else "benchmark" for p in rows["DM_p"]],
                    hovertemplate="%{y}: %{x:.3f}<br>against HAR: p %{customdata}<extra></extra>")
    fig = style(fig, 460, bargap=0.3)
    fig.update_yaxes(categoryorder="array", categoryarray=[FORECASTS[m] for m in acc.index], showgrid=False)
    fig.update_xaxes(visible=False)
    show(fig, "loss")
    st.caption("Forecast error (QLIKE). Shorter is better. Hover for the p-value against HAR.")

    st.subheader("The K-means gain, tested in six countries")
    pooled = table("cross_market/pooled.csv")
    p = pooled[pooled["sample"] == "without India"].set_index(["model", "against"])["p"]
    st.write(f"K-means lowers the error in all six (p {p_text(p['HAR+KMeans', 'HAR'])} over the five new ones). But it sees recent returns "
             f"and HAR does not. Give HAR the same returns and K-means adds nothing (p {p_text(p['HAR+returns+KMeans', 'HAR+returns'])}). "
             "The gain is real, but regimes are not the reason.")
    q = table("cross_market/accuracy.csv", index_col=[0, 1])["QLIKE"].unstack("model")
    order = ["India, NIFTY 50", "US, S&P 500", "UK, FTSE 100", "Germany, DAX", "Japan, Nikkei 225", "Hong Kong, Hang Seng"]
    fig = go.Figure()
    for m, name, colour in (("HAR+HMM", "Add HMM", CALM), ("HAR+returns", "Add recent returns", TRANS),
                            ("HAR+KMeans", "Add K-means", TURB)):
        fig.add_scatter(x=(q[m] / q["HAR"] - 1).reindex(order), y=order, mode="markers", name=name, marker=dict(size=13, color=colour),
                        hovertemplate="%{y}: %{x:+.1%}<extra>" + name + "</extra>")
    fig = style(fig, 340)
    fig.add_vline(x=0, line_color=INK, line_width=1.5)
    fig.update_xaxes(tickformat="+.0%", title="Change in error compared with HAR (left is better)")
    fig.update_yaxes(autorange="reversed")
    show(fig, "markets")


def p_text(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}" if p < 0.01 else f"= {p:.2f}"


def trading_tab():
    check = read_json("real/reality_check.json")
    st.write("The rule: hold the index, and move to cash when the model says turbulent. "
             f"No strategy reliably beats buying and holding. Allowing for picking the best of {check['n_strategies']}, "
             f"p {p_text(check['p_value'])}.")
    a, b = st.columns(2)
    cost = a.selectbox("Trading costs", COSTS, format_func=COSTS.get)
    lag = b.selectbox("When the trade happens", [2, 1], format_func={2: "Next day's close", 1: "Same day's close (optimistic)"}.get)
    grid = table("real/backtest_grid.csv")
    grid = grid[(grid.cost == cost) & (grid.lag == lag)].set_index("strategy").loc[list(STRATEGIES)]
    out = grid[["CAGR", "Sharpe", "MaxDD", "TimeInMkt"]].set_axis(["Yearly return", "Sharpe ratio", "Worst fall", "Time invested"], axis=1)
    st.dataframe(out.rename(index=STRATEGIES).rename_axis("Strategy").style.format(
        {"Yearly return": "{:.1%}", "Sharpe ratio": "{:.2f}", "Worst fall": "{:.1%}", "Time invested": "{:.0%}"}), width="stretch")

    st.subheader("Growth of ₹1")
    picked = st.multiselect("Strategies", STRATEGIES, default=["BuyHold", "HMM|risk_off_top", "VolFilter"], format_func=STRATEGIES.get)
    curves = table("real/equity_curves.csv", dated=True)
    if picked:
        colours = dict(zip(STRATEGIES, [INK, CALM, "#8a93a8", TURB, "#e0913a", TRANS, "#7a4fa3", "#3d8f86"]))
        growth = curves[picked]
        for key, data, height in (("growth", growth, 360), ("fall", growth / growth.cummax().clip(lower=1) - 1, 220)):
            fig = go.Figure([go.Scatter(x=data.index, y=data[s], name=STRATEGIES[s], line=dict(color=colours[s], width=1.8),
                                        showlegend=key == "growth",
                                        hovertemplate=("₹%{y:.2f}" if key == "growth" else "%{y:.1%}")) for s in picked])
            fig = style(fig, height, hovermode="x unified")
            fig.update_yaxes(**(dict(type="log", tickprefix="₹", tickvals=[1, 2, 3, 4, 5, 6]) if key == "growth"
                                else dict(tickformat=".0%")), automargin=False)
            fig.update_layout(margin_l=55)
            show(fig, key)
        st.caption("Top: growth, log scale. Bottom: how far each strategy is below its own peak. Futures costs, next day's close.")
    else:
        st.info("Choose at least one strategy to draw the chart.")

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Better than holding?")
        boot = table("real/bootstrap_sharpe_diff.csv", index_col=0).loc[[s for s in STRATEGIES if s != "BuyHold"]].sort_values("obs_diff")
        fig = go.Figure(go.Scatter(x=boot["obs_diff"], y=[STRATEGIES[s] for s in boot.index], mode="markers",
                                   marker=dict(size=10, color=INK),
                                   error_x=dict(type="data", symmetric=False, array=boot["ci_hi"] - boot["obs_diff"],
                                                arrayminus=boot["obs_diff"] - boot["ci_lo"], color=TRANS, thickness=3, width=0),
                                   customdata=boot[["ci_lo", "ci_hi"]],
                                   hovertemplate="%{x:+.2f} [%{customdata[0]:+.2f}, %{customdata[1]:+.2f}]<extra></extra>"))
        fig = style(fig, 330)
        fig.add_vline(x=0, line_color=INK, line_width=1.5)
        show(fig, "boot")
        st.caption("Sharpe ratio minus buy-and-hold's, with 95% intervals. All of them cross zero.")
    with b:
        st.subheader("Skill or a lucky start?")
        seeds = table("real/seed_robustness.csv")
        fig = go.Figure(go.Scatter(x=seeds["Sharpe"], y=seeds["method"].map(METHODS), mode="markers", customdata=seeds["seed"],
                                   marker=dict(size=12, color=TURB, opacity=0.65),
                                   hovertemplate="Seed %{customdata}: %{x:.2f}<extra></extra>"))
        fig = style(fig, 330)
        hold = table("real/backtest_grid.csv").query("strategy == 'BuyHold' and cost == 'futures' and lag == 2")["Sharpe"].iloc[0]
        fig.add_vline(x=hold, line_color=INK, line_width=1.5, annotation_text="Buy and hold", annotation_position="top")
        show(fig, "seeds")
        ae = seeds.loc[seeds["method"] == "AE", "Sharpe"]
        st.caption(f"Sharpe ratio with five random seeds. The autoencoder's {ae.iloc[0]:.2f} was a lucky draw: "
                   f"it averages {ae.mean():.2f}.")


def main():
    st.set_page_config(page_title="NIFTY 50 market regimes", page_icon="📈", layout="wide")
    st.title("The market regimes are real. The trading edge is not.")
    ev = table("real/events_oos.csv", index_col=0)
    st.write("Four machine-learning models learned to recognise calm and turbulent markets from 19 years of NIFTY 50 data. "
             f"The hidden Markov model called {ev.loc['HMM', 'COVID 2020']:.0%} of COVID-crash days turbulent and "
             f"{ev.loc['HMM', 'Calm 2017']:.0%} of calm 2017. "
             "Every result here is on days the models had not seen.")
    now = read_json("real/nowcast.json")
    hmm = now["methods"]["HMM"]
    st.info(f"Last saved reading, {pd.Timestamp(now['as_of']):%d %B %Y}: the hidden Markov model says **{hmm['name']}**, for "
            f"{hmm['days_in_regime']} trading days. This is not live.")
    tabs = st.tabs(["Regimes", "How the model decides", "Risk forecasts", "Trading"])
    for tab, draw in zip(tabs, (regimes_tab, filter_tab, forecast_tab, trading_tab)):
        with tab:
            draw()
    st.divider()
    st.caption(f"By Shayan Ponnanna Malchira. [Code]({REPO}), [report]({REPO}/blob/main/docs/Project_Report.pdf) and "
               f"[methodology]({REPO}/blob/main/METHODOLOGY.md). Research project, not investment advice.")


if __name__ == "__main__":
    main()

"""
Nowcast: which regime is the market in TODAY, according to each method?

Every model is fit on all history up to the latest close and labels the latest day causally
(HMM: forward filter, so today's probability uses data up to today only). This is exactly what a
live user would see if they ran the model this evening - no future data is involved, because there is
no future data yet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .evaluation import run_lengths
from .models import REGISTRY

REGIME_NAMES = {3: ["calm", "transitional", "turbulent"],
                2: ["calm", "turbulent"],
                4: ["calm", "steady", "nervous", "turbulent"]}


def regime_name(r: int, k: int) -> str:
    names = REGIME_NAMES.get(k)
    return names[r] if names else f"regime {r}"


def nowcast(X: pd.DataFrame, px: pd.Series, cfg: Config, k: int, methods) -> dict:
    Xv = X.to_numpy()
    vol_idx = list(X.columns).index(cfg.vol_col)
    asof = X.index[-1]
    res = {"as_of": str(asof.date()), "index_close": float(px.loc[asof]), "k": k,
           "features": {c: float(X[c].iloc[-1]) for c in X.columns}, "methods": {}}
    res["features"]["realised_vol_21d_ann"] = float(np.exp(X[cfg.vol_col].iloc[-1]))
    for m in methods:
        mdl = REGISTRY[m](cfg, k, vol_idx, seed=cfg.seed).fit(Xv)
        lab = mdl.predict(Xv)
        cur = int(lab[-1])
        runs = run_lengths(lab)
        entry = {"regime": cur, "name": regime_name(cur, k),
                 "days_in_regime": int(runs["length"].iloc[-1]) if len(runs) else None}
        if m == "HMM":
            post = mdl.posterior(Xv)[-1]
            T = mdl.ordered_transmat
            entry["probabilities"] = {regime_name(r, k): float(post[r]) for r in range(k)}
            entry["expected_duration_days"] = float(1 / max(1 - T[cur, cur], 1e-9))
            # P(regime in 21 trading days) = today's filtered probs propagated through the transition matrix
            ahead = post @ np.linalg.matrix_power(T, 21)
            entry["probabilities_in_21d"] = {regime_name(r, k): float(ahead[r]) for r in range(k)}
            entry["recent_turbulent_prob"] = [float(x) for x in mdl.posterior(Xv)[-63:, k - 1]]
        res["methods"][m] = entry
    votes = [e["regime"] for e in res["methods"].values()]
    res["consensus"] = {"regime": int(np.bincount(votes, minlength=k).argmax()),
                        "agreement": float(np.bincount(votes, minlength=k).max() / len(votes))}
    res["consensus"]["name"] = regime_name(res["consensus"]["regime"], k)
    return res


def nowcast_markdown(nc: dict) -> str:
    lines = [f"**As of {nc['as_of']}** (NIFTY 50 close {nc['index_close']:,.0f}, 21-day realised vol "
             f"{nc['features']['realised_vol_21d_ann']:.1%}):", "",
             "| method | regime today | days in regime |", "|---|---|---|"]
    for m, e in nc["methods"].items():
        lines.append(f"| {m} | {e['regime']} ({e['name']}) | {e['days_in_regime']} |")
    h = nc["methods"].get("HMM")
    if h and "probabilities" in h:
        p = ", ".join(f"{n} {v:.0%}" for n, v in h["probabilities"].items())
        p21 = ", ".join(f"{n} {v:.0%}" for n, v in h["probabilities_in_21d"].items())
        lines += ["", f"HMM filtered probabilities today: {p}. Implied by the transition matrix 21 trading days "
                      f"ahead: {p21}. Expected duration of the current HMM regime: "
                      f"{h['expected_duration_days']:.0f} days."]
    c = nc["consensus"]
    lines += ["", f"Consensus: **{c['name']}** ({c['agreement']:.0%} of methods agree)."]
    return "\n".join(lines)

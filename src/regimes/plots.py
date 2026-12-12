"""All figures. Each function returns the matplotlib Figure and saves it if `path` is given."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt  # backend is chosen by the caller (run_pipeline.py uses Agg; notebooks use inline)
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA

# calm -> turbulent. Regime 0 is always the calmest, regime K-1 the most turbulent.
PALETTE = ["#2a9d8f", "#e9c46a", "#e76f51", "#9b2226", "#6a4c93", "#457b9d"]


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
    return fig


def _spans(labels: pd.Series):
    """Yield (start_date, end_date, regime) for each uninterrupted spell."""
    lab = labels.to_numpy()
    idx = labels.index
    i = 0
    while i < len(lab):
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i]:
            j += 1
        yield idx[i], idx[min(j + 1, len(idx) - 1)], lab[i]
        i = j + 1


def plot_regime_price(px: pd.Series, labels: pd.Series, title: str, path=None):
    """Log price with background coloured by regime."""
    labels = labels[labels >= 0]
    px = px.loc[labels.index]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for a, b, r in _spans(labels):
        ax.axvspan(a, b, color=PALETTE[r % len(PALETTE)], alpha=0.30, lw=0)
    ax.plot(px.index, px.values, color="black", lw=0.9)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel("NIFTY 50 (log)")
    k = int(labels.max()) + 1
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[r], alpha=0.5) for r in range(k)]
    ax.legend(handles, [f"Regime {r}" + (" (calm)" if r == 0 else " (turbulent)" if r == k - 1 else "")
                        for r in range(k)], loc="upper left", ncol=k, fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_method_strips(labels: pd.DataFrame, k: int, title: str, path=None):
    """One horizontal colour strip per method: eyeball agreement/disagreement over time."""
    cmap = ListedColormap(PALETTE[:k])
    fig, ax = plt.subplots(figsize=(12, 0.7 * len(labels.columns) + 1.2))
    n = len(labels)
    for i, m in enumerate(labels.columns):
        arr = np.ma.masked_less(labels[m].to_numpy()[None, :], 0)
        ax.imshow(arr, aspect="auto", cmap=cmap, vmin=0, vmax=k - 1, extent=[0, n, i, i + 1],
                  interpolation="nearest")
    ax.set_ylim(len(labels.columns), 0)
    ax.set_yticks(np.arange(len(labels.columns)) + 0.5)
    ax.set_yticklabels(labels.columns)
    yrs = labels.index.year
    first = [np.flatnonzero(yrs == y)[0] for y in sorted(set(yrs)) if y % 2 == 0]
    ax.set_xticks(first)
    ax.set_xticklabels([labels.index[i].year for i in first])
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_transition_diagram(P: np.ndarray, shares: np.ndarray, title: str, path=None):
    """Nodes sized by time share; arrows = switching probabilities; node text shows P(stay)."""
    k = len(P)
    G = nx.DiGraph()
    G.add_nodes_from(range(k))
    pos = nx.circular_layout(G)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sizes = 1500 + 6000 * np.nan_to_num(shares)
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=[PALETTE[i] for i in range(k)],
                           alpha=0.85, ax=ax, edgecolors="black")
    labels = {i: f"R{i}\nstay {P[i, i]:.2f}" for i in range(k)}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
    for i in range(k):
        for j in range(k):
            if i != j and P[i, j] >= 0.003:
                nx.draw_networkx_edges(G, pos, edgelist=[(i, j)], ax=ax, arrows=True, arrowsize=16,
                                       width=0.5 + 25 * P[i, j], connectionstyle="arc3,rad=0.18",
                                       node_size=sizes, edge_color="#555555", alpha=0.8)
                # label at the midpoint of the curved arrow (arc3 control point = mid + rad*(dy, -dx))
                (x1, y1), (x2, y2) = pos[i], pos[j]
                rad = 0.18
                mx = (x1 + x2) / 2 + 0.5 * rad * (y2 - y1)
                my = (y1 + y2) / 2 - 0.5 * rad * (x2 - x1)
                ax.text(mx, my, f"{P[i, j]:.3f}", fontsize=7, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.2)
    fig.tight_layout()
    return _save(fig, path)


def plot_feature_distributions(X: pd.DataFrame, labels: np.ndarray, k: int, title: str, path=None):
    """Box plot of every feature within each regime: what does each regime *look like*?"""
    ok = labels >= 0
    cols = list(X.columns)
    nc = 3
    nr = int(np.ceil(len(cols) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(12, 3.1 * nr))
    for ax, c in zip(np.ravel(axes), cols):
        data = [X.loc[ok, c].to_numpy()[labels[ok] == r] for r in range(k)]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, tick_labels=[f"R{r}" for r in range(k)])
        for patch, r in zip(bp["boxes"], range(k)):
            patch.set_facecolor(PALETTE[r])
            patch.set_alpha(0.7)
        ax.set_title(c, fontsize=10)
    for ax in np.ravel(axes)[len(cols):]:
        ax.axis("off")
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_latent_space(Z: np.ndarray, labels: np.ndarray, dates, title: str, path=None):
    """Autoencoder latent vectors projected to 2-D with PCA: left coloured by regime, right by date."""
    P = PCA(2).fit_transform(Z) if Z.shape[1] > 2 else Z
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for r in sorted(set(labels)):
        m = labels == r
        ax[0].scatter(P[m, 0], P[m, 1], s=6, color=PALETTE[r % len(PALETTE)], alpha=0.6, label=f"Regime {r}")
    ax[0].legend(markerscale=2, fontsize=8)
    ax[0].set_title("coloured by regime")
    sc = ax[1].scatter(P[:, 0], P[:, 1], s=6, c=pd.DatetimeIndex(dates).year, cmap="viridis")
    fig.colorbar(sc, ax=ax[1], label="year")
    ax[1].set_title("coloured by year (does the latent space drift over time?)")
    for a in ax:
        a.set_xlabel("PC1 of latent")
        a.set_ylabel("PC2 of latent")
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_model_selection(sel: pd.DataFrame, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    sel[["BIC_HMM", "BIC_GMM"]].plot(marker="o", ax=ax[0])
    ax[0].set_title("BIC (lower is better)")
    ax[0].set_ylabel("BIC")
    sel[["sil_KMeans", "sil_GMM", "sil_HMM"]].plot(marker="o", ax=ax[1])
    ax[1].set_title("Silhouette (higher is better)")
    for a in ax:
        a.set_xlabel("number of regimes K")
        a.set_xticks(list(sel.index))
    fig.tight_layout()
    return _save(fig, path)


def plot_heatmap(M: pd.DataFrame, title: str, path=None, fmt="{:.2f}", cmap="viridis", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(1.3 * len(M.columns) + 2, 0.55 * len(M.index) + 1.6))
    im = ax.imshow(M.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(M.columns)))
    ax.set_xticklabels(M.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(M.index)))
    ax.set_yticklabels(M.index)
    mid = np.nanmean(M.to_numpy(dtype=float))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iloc[i, j]
            ax.text(j, i, "n/a" if pd.isna(v) else fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if (not pd.isna(v) and v < mid) else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_equity(curves: dict, title: str, path=None):
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for n, df in curves.items():
        eq = (1 + df["ret"]).cumprod()
        lw, col = (2.4, "black") if n == "BuyHold" else (1.1, None)
        ax[0].plot(eq.index, eq.values, label=n, lw=lw, color=col)
        ax[1].plot(eq.index, (eq / eq.cummax() - 1).values, lw=lw, color=col)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("growth of 1 (log)")
    ax[0].legend(ncol=3, fontsize=7)
    ax[0].set_title(title)
    ax[1].set_ylabel("drawdown")
    fig.tight_layout()
    return _save(fig, path)


def plot_forward_outcomes(tbl: pd.DataFrame, k: int, path=None):
    """Next-21-day realised vol and drawdown probability by out-of-sample regime, one group per method."""
    vol_col = [c for c in tbl.columns if c.endswith("_vol")][0]
    dd_col = [c for c in tbl.columns if c.startswith("P(")][0]
    methods = list(dict.fromkeys(tbl.index.get_level_values(0)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    w = 0.8 / k
    x = np.arange(len(methods))
    for ax, col, lab in ((axes[0], vol_col, "mean realised vol, next 21 days"),
                         (axes[1], dd_col, "P(drawdown worse than -5% within 21 days)")):
        for r in range(k):
            vals = [tbl[col].get((m, r), np.nan) for m in methods]
            ax.bar(x + (r - (k - 1) / 2) * w, vals, w, color=PALETTE[r], label=f"Regime {r}")
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_title(lab, fontsize=10)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].legend(fontsize=8)
    fig.suptitle("What happens AFTER each out-of-sample regime label is issued?")
    fig.tight_layout()
    return _save(fig, path)

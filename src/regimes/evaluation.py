"""
Pattern-quality analysis: stability, transitions, agreement between methods,
event alignment, and model selection (BIC / silhouette).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .config import Config
from .models import HMMRegime


# ---------------------------------------------------------------- stability / duration
def run_lengths(labels: np.ndarray) -> pd.DataFrame:
    """Every uninterrupted spell of one regime -> (regime, length_in_days)."""
    labels = np.asarray(labels)
    labels = labels[labels >= 0]
    if len(labels) == 0:
        return pd.DataFrame(columns=["regime", "length"])
    change = np.flatnonzero(np.diff(labels) != 0) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(labels)]
    return pd.DataFrame({"regime": labels[starts], "length": ends - starts})


def stability_table(labels: np.ndarray, k: int) -> pd.DataFrame:
    """Share of time, number of spells, mean/median spell length for each regime."""
    labels = np.asarray(labels)
    valid = labels[labels >= 0]
    runs = run_lengths(valid)
    rows = []
    for r in range(k):
        L = runs.loc[runs.regime == r, "length"]
        rows.append({"regime": r,
                     "share_of_days": float((valid == r).mean()) if len(valid) else np.nan,
                     "n_spells": int(len(L)),
                     "mean_duration_days": float(L.mean()) if len(L) else np.nan,
                     "median_duration_days": float(L.median()) if len(L) else np.nan})
    out = pd.DataFrame(rows).set_index("regime")
    out.attrs["switches_per_year"] = float((len(runs) - 1) / (len(valid) / 252)) if len(valid) > 252 else np.nan
    return out


def transition_matrix(labels: np.ndarray, k: int) -> np.ndarray:
    """Empirical P(regime_{t+1}=j | regime_t=i) from the label sequence."""
    labels = np.asarray(labels)
    labels = labels[labels >= 0]
    C = np.zeros((k, k))
    for a, b in zip(labels[:-1], labels[1:]):
        C[a, b] += 1
    return C / np.maximum(C.sum(axis=1, keepdims=True), 1)


# ---------------------------------------------------------------- agreement
def ari_matrix(labels: pd.DataFrame) -> pd.DataFrame:
    """Pairwise adjusted Rand index (1 = identical partitions, ~0 = chance agreement)."""
    cols = list(labels.columns)
    M = pd.DataFrame(np.nan, index=cols, columns=cols)
    for a in cols:
        for b in cols:
            ok = (labels[a] >= 0) & (labels[b] >= 0)
            M.loc[a, b] = adjusted_rand_score(labels.loc[ok, a], labels.loc[ok, b]) if ok.sum() > 1 else np.nan
    return M


def ari_vs_truth(labels: pd.DataFrame, truth: pd.Series) -> pd.Series:
    out = {}
    for c in labels.columns:
        ok = labels[c] >= 0
        out[c] = adjusted_rand_score(truth.loc[labels.index][ok], labels.loc[ok, c])
    return pd.Series(out, name="ARI_vs_truth")


# ---------------------------------------------------------------- event alignment
def event_alignment(labels: pd.DataFrame, k: int, events: dict) -> pd.DataFrame:
    """
    For each event window and method: % of days labelled with the most turbulent regime (K-1).
    NaN = method has no labels in that window (e.g. 2008 lies inside the first training
    window of the walk-forward run, so there are no out-of-sample labels for it).
    Stress windows should be high; the 'control' window should be low.
    """
    rows = {}
    for name, (a, b, _) in events.items():
        seg = labels.loc[a:b]
        rows[name] = {m: (float((seg[m] == k - 1).mean()) if (seg[m] >= 0).sum() > 5 else np.nan)
                      for m in labels.columns}
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model selection
def select_k(X: pd.DataFrame, cfg: Config, verbose: bool = True) -> pd.DataFrame:
    """
    BIC (lower = better; HMM and GMM) and silhouette (higher = better; K-means, GMM, HMM labels)
    for each K, fit on the full sample. Descriptive only: the walk-forward run uses a K fixed in
    advance so that the backtest is never tuned on information from its own future.
    """
    Xv = X.to_numpy()
    Z = StandardScaler().fit_transform(Xv)
    vol_idx = list(X.columns).index(cfg.vol_col)
    rows = []
    for k in cfg.k_range:
        hmm = HMMRegime(cfg, k, vol_idx, seed=cfg.seed).fit(Xv)
        ll = hmm.score(Xv)
        bic_hmm = -2 * ll + hmm.n_free_params(Xv.shape[1]) * np.log(len(Xv))
        gmm = GaussianMixture(k, covariance_type="diag", n_init=cfg.n_init, reg_covar=1e-4,
                              random_state=cfg.seed).fit(Z)
        km = KMeans(k, n_init=10, random_state=cfg.seed).fit(Z)
        hmm_lab = hmm.predict_smoothed(Xv)
        sil = lambda lab: silhouette_score(Z, lab) if len(np.unique(lab)) > 1 else np.nan
        rows.append({"K": k, "BIC_HMM": bic_hmm, "BIC_GMM": gmm.bic(Z),
                     "sil_KMeans": sil(km.labels_), "sil_GMM": sil(gmm.predict(Z)), "sil_HMM": sil(hmm_lab)})
        if verbose:
            print(f"  K={k}: BIC HMM {bic_hmm:9.0f} | BIC GMM {gmm.bic(Z):9.0f} | "
                  f"sil KM {rows[-1]['sil_KMeans']:.3f}", flush=True)
    return pd.DataFrame(rows).set_index("K")


def feature_profile(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Mean of each feature inside each regime - this is what tells you what a regime *means*."""
    ok = labels >= 0
    return X[ok].groupby(labels[ok]).mean()

"""
Regime models behind one interface:

    model = Model(cfg, k, vol_idx, seed).fit(X_train)        # X: (n_days, n_features) ndarray
    labels = model.predict(X_history)                        # one label per row, CAUSAL

Design rules (each one prevents a specific bug):
  * The scaler is fit on TRAIN rows only, inside fit()            -> no leakage via normalisation.
  * predict() for each row uses only that row and earlier rows    -> no lookahead.
        - GMM / KMeans: pointwise.   - HMM: forward filtering (NOT Viterbi).
        - Autoencoder: a trailing window of `ae_window` days.
  * After fitting, regimes are RE-NUMBERED by their mean realised vol in the
    training window: 0 = calmest ... K-1 = most turbulent. Without this,
    cluster ids are arbitrary and change at every refit ("label switching"),
    which would make walk-forward results meaningless.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .config import Config
from .hmm_numpy import NumpyGaussianHMM, _diag, causal_filter, loglik


# --------------------------------------------------------------------------------------
class BaseRegimeModel:
    name = "base"

    def __init__(self, cfg: Config, k: int, vol_idx: int, seed: int = 0):
        self.cfg, self.k, self.vol_idx, self.seed = cfg, k, vol_idx, seed

    def fit(self, X: np.ndarray, warm_from=None):
        self.scaler = StandardScaler().fit(X)                 # train-only statistics
        Z = self.scaler.transform(X)
        self._fit(Z, warm_from)
        self._set_order(X, self._predict_raw(Z))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self._predict_raw(self.scaler.transform(X))
        return self._apply_order(raw)

    # ---- label ordering by training volatility ----
    def _set_order(self, X, raw):
        vol = X[:, self.vol_idx]
        means = np.full(self.k, vol.mean())                   # unseen cluster -> neutral rank
        for r in range(self.k):
            m = raw == r
            if m.sum() > 0:
                means[r] = vol[m].mean()
        order = np.argsort(means)                             # order[i] = raw id with i-th lowest vol
        self.rank_of_raw = np.empty(self.k, dtype=int)
        self.rank_of_raw[order] = np.arange(self.k)

    def _apply_order(self, raw):
        out = np.full(len(raw), -1, dtype=int)                # -1 = not available (e.g. AE warm-up)
        ok = raw >= 0
        out[ok] = self.rank_of_raw[raw[ok]]
        return out


# --------------------------------------------------------------------------------------
class HMMRegime(BaseRegimeModel):
    """Gaussian HMM, diagonal covariance. hmmlearn if available, else numpy fallback."""
    name = "HMM"

    def _fit(self, Z, warm_from):
        backend = self.cfg.hmm_backend
        if backend in ("auto", "hmmlearn"):
            try:
                from hmmlearn.hmm import GaussianHMM
                backend = "hmmlearn"
            except ImportError:
                if backend == "hmmlearn":
                    raise
                backend = "numpy"
        else:
            backend = "numpy"
        self.backend = backend

        if backend == "hmmlearn":
            best, best_ll = None, -np.inf
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")               # "model is not converging" chatter
                for i in range(self.cfg.n_init):
                    m = GaussianHMM(n_components=self.k, covariance_type="diag",
                                    n_iter=self.cfg.hmm_max_iter, tol=1e-3, min_covar=1e-3,
                                    random_state=self.seed + i)
                    try:
                        m.fit(Z)
                    except Exception:                          # a bad init can occasionally fail
                        continue
                    ll = m.score(Z)
                    if ll > best_ll:
                        best, best_ll = m, ll
            if best is None:
                raise RuntimeError("hmmlearn failed on all restarts")
            self.startprob_, self.transmat_ = best.startprob_.copy(), best.transmat_.copy()
            self.means_, self.var_ = best.means_.copy(), _diag(best.covars_).copy()
        else:
            init = None
            if warm_from is not None and getattr(warm_from, "backend", "") == "numpy" and warm_from.k == self.k:
                # Warm start from the previous window's parameters: speeds up refits and keeps
                # the state identities stable across refits. (Fallback backend only.)
                init = dict(startprob=warm_from.startprob_, transmat=warm_from.transmat_,
                            means=warm_from.means_, var=warm_from.var_)
            if init is not None:
                fit = NumpyGaussianHMM(self.k, n_iter=30, seed=self.seed).fit(Z, init=init)
            else:
                fit = max((NumpyGaussianHMM(self.k, n_iter=self.cfg.hmm_max_iter, seed=self.seed + i).fit(Z)
                           for i in range(min(self.cfg.n_init, 3))), key=lambda m: m.loglik_)
            self.startprob_, self.transmat_, self.means_, self.var_ = fit.startprob_, fit.transmat_, fit.means_, fit.var_

    # NOTE: the *same* causal filter is used for both backends.
    def _predict_raw(self, Z):
        return causal_filter(self.startprob_, self.transmat_, self.means_, self.var_, Z).argmax(axis=1)

    def posterior(self, X):
        """Causal state probabilities with columns in calm->turbulent order."""
        p = causal_filter(self.startprob_, self.transmat_, self.means_, self.var_, self.scaler.transform(X))
        out = np.empty_like(p)
        out[:, self.rank_of_raw] = p
        return out

    def predict_smoothed(self, X):
        """Viterbi path over the WHOLE sample. Descriptive/in-sample analysis only - uses future data."""
        Z = self.scaler.transform(X)
        m = NumpyGaussianHMM(self.k)
        m.set_params(self.startprob_, self.transmat_, self.means_, self.var_)
        return self._apply_order(m.viterbi(Z))

    def score(self, X):
        return loglik(self.startprob_, self.transmat_, self.means_, self.var_, self.scaler.transform(X))

    def n_free_params(self, D):
        return (self.k - 1) + self.k * (self.k - 1) + 2 * self.k * D

    @property
    def ordered_transmat(self):
        """Transition matrix with states re-ordered calm -> turbulent."""
        o = np.argsort(self.rank_of_raw)
        return self.transmat_[np.ix_(o, o)]


class GMMRegime(BaseRegimeModel):
    """Gaussian mixture on the feature vector (no time dependence: each day classified on its own)."""
    name = "GMM"

    def _fit(self, Z, warm_from):
        self.gmm = GaussianMixture(self.k, covariance_type="diag", n_init=self.cfg.n_init,
                                   reg_covar=1e-4, random_state=self.seed).fit(Z)

    def _predict_raw(self, Z):
        return self.gmm.predict(Z)

    def bic(self, X):
        return self.gmm.bic(self.scaler.transform(X))


class KMeansRegime(BaseRegimeModel):
    """Hard-assignment baseline: Euclidean distance to cluster centres."""
    name = "KMeans"

    def _fit(self, Z, warm_from):
        self.km = KMeans(self.k, n_init=10, random_state=self.seed).fit(Z)

    def _predict_raw(self, Z):
        return self.km.predict(Z)


# --------------------------------------------------------------------------------------
def make_windows(Z: np.ndarray, w: int) -> np.ndarray:
    """Row i of the output = Z[i : i+w]  (the w days ending at day i+w-1). Shape (n-w+1, w, D)."""
    n = len(Z)
    return np.stack([Z[i:i + w] for i in range(n - w + 1)])


class AERegime(BaseRegimeModel):
    """
    Sequence autoencoder -> latent vector per trailing window -> K-means in latent space.

    Backends:
      torch   : LSTM encoder/decoder (the "real" sequence model).
      sklearn : MLP autoencoder on the flattened window. Used automatically when torch is
                not installed. Same idea (compress a w-day window to `ae_latent` numbers),
                weaker temporal inductive bias.
    The first (w-1) rows have no full window and get label -1.
    """
    name = "AE"

    def _fit(self, Z, warm_from):
        cfg, w = self.cfg, self.cfg.ae_window
        W = make_windows(Z, w)
        backend = cfg.ae_backend
        if backend in ("auto", "torch"):
            try:
                import torch  # noqa: F401
                backend = "torch"
            except ImportError:
                if backend == "torch":
                    raise
                backend = "sklearn"
        else:
            backend = "sklearn"
        self.backend = backend

        if backend == "torch":
            self._fit_torch(W)
        else:
            flat = W.reshape(len(W), -1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.mlp = MLPRegressor(hidden_layer_sizes=(64, cfg.ae_latent, 64), activation="tanh",
                                        alpha=1e-3, max_iter=300, tol=1e-5, n_iter_no_change=15,
                                        random_state=self.seed).fit(flat, flat)
        lat = self._latent_windows(W)
        self.km = KMeans(self.k, n_init=10, random_state=self.seed).fit(lat)

    # ---- torch LSTM autoencoder (untested in the build sandbox - see README) ----
    def _fit_torch(self, W):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        d, w, hid, lat = W.shape[2], W.shape[1], 16, self.cfg.ae_latent

        class _LSTMAE(nn.Module):
            def __init__(s):
                super().__init__()
                s.enc = nn.LSTM(d, hid, batch_first=True)
                s.to_z = nn.Linear(hid, lat)
                s.from_z = nn.Linear(lat, hid)
                s.dec = nn.LSTM(hid, hid, batch_first=True)
                s.out = nn.Linear(hid, d)

            def encode(s, x):
                _, (h, _) = s.enc(x)          # h: (1, batch, hid) = summary of the whole window
                return s.to_z(h[-1])

            def forward(s, x):
                z = s.encode(x)
                h = torch.tanh(s.from_z(z)).unsqueeze(1).repeat(1, w, 1)   # feed latent at every step
                y, _ = s.dec(h)
                return s.out(y), z

        net = _LSTMAE()
        opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-5)
        X = torch.tensor(W, dtype=torch.float32)
        net.train()
        for _ in range(self.cfg.ae_epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 128):
                xb = X[perm[i:i + 128]]
                opt.zero_grad()
                recon, _ = net(xb)
                loss = ((recon - xb) ** 2).mean()
                loss.backward()
                opt.step()
        net.eval()
        self.net = net

    def _latent_windows(self, W):
        if self.backend == "torch":
            import torch
            with torch.no_grad():
                return self.net.encode(torch.tensor(W, dtype=torch.float32)).numpy()
        flat = W.reshape(len(W), -1)
        h = np.tanh(flat @ self.mlp.coefs_[0] + self.mlp.intercepts_[0])
        return np.tanh(h @ self.mlp.coefs_[1] + self.mlp.intercepts_[1])     # bottleneck layer

    def latent(self, X):
        """Latent vectors, one per day that has a full window (for the latent-space plot)."""
        W = make_windows(self.scaler.transform(X), self.cfg.ae_window)
        return self._latent_windows(W)

    def _predict_raw(self, Z):
        w = self.cfg.ae_window
        out = np.full(len(Z), -1, dtype=int)
        if len(Z) >= w:
            out[w - 1:] = self.km.predict(self._latent_windows(make_windows(Z, w)))
        return out


class VolQuantileRegime(BaseRegimeModel):
    """
    REFERENCE BASELINE, not a "model": equal-frequency bins of realised volatility, with bin
    edges taken from the training window. If a fancy method can't beat this, it hasn't
    found anything that a one-line volatility rule doesn't already capture.
    """
    name = "VolQ"

    def _fit(self, Z, warm_from):
        # Z is standardised, so the vol column's quantiles are in standardised units too.
        self.edges = np.quantile(Z[:, self.vol_idx], np.linspace(0, 1, self.k + 1)[1:-1])

    def _predict_raw(self, Z):
        return np.digitize(Z[:, self.vol_idx], self.edges)


REGISTRY = {"HMM": HMMRegime, "GMM": GMMRegime, "KMeans": KMeansRegime, "AE": AERegime,
            "VolQ": VolQuantileRegime}
MAIN_METHODS = ("HMM", "GMM", "KMeans", "AE")      # the four methods being compared
BASELINE_METHODS = ("VolQ",)                       # reference rule


def spectral_labels(X: np.ndarray, k: int, vol_idx: int, seed: int = 0) -> np.ndarray:
    """
    Spectral clustering baseline. DESCRIPTIVE ONLY: sklearn's SpectralClustering has no
    out-of-sample predict(), so it cannot be used in walk-forward evaluation.
    """
    Z = StandardScaler().fit_transform(X)
    raw = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=15,
                             assign_labels="kmeans", random_state=seed).fit_predict(Z)
    means = np.array([X[raw == r, vol_idx].mean() for r in range(k)])
    rank = np.empty(k, dtype=int)
    rank[np.argsort(means)] = np.arange(k)
    return rank[raw]

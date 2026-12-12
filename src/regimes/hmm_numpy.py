"""
A small, dependency-free Gaussian HMM (diagonal covariance).

Why it exists:
  1. Fallback when hmmlearn isn't installed (hmmlearn is the default backend).
  2. CAUSAL filtering. hmmlearn's predict()/predict_proba() use the whole sequence
     (Viterbi / forward-backward), so the state at day t depends on days AFTER t.
     That is lookahead bias if you use it to trade. causal_filter() below only runs
     the forward recursion, so P(state_t | x_1..x_t) uses data up to t. It works with
     parameters from either backend.

Math cheat-sheet (K states, T observations):
  forward:   alpha_t(j) ∝ [ sum_i alpha_{t-1}(i) A_ij ] * b_j(x_t)
  backward:  beta_t(i)  ∝ sum_j A_ij b_j(x_{t+1}) beta_{t+1}(j)
  E-step:    gamma_t = P(s_t | all x),  xi_t(i,j) = P(s_t=i, s_{t+1}=j | all x)
  M-step:    weighted means / variances / transition counts
"""
import numpy as np
from sklearn.cluster import KMeans


def log_emission(X: np.ndarray, means: np.ndarray, var: np.ndarray) -> np.ndarray:
    """(T, K) log N(x_t | mean_k, diag(var_k))."""
    d2 = ((X[:, None, :] - means[None, :, :]) ** 2 / var[None, :, :]).sum(axis=2)
    return -0.5 * (d2 + np.log(2 * np.pi * var).sum(axis=1)[None, :])


def _forward(startprob, transmat, logB):
    """Scaled forward pass. Returns alpha (filtered probs), scale factors c, log-likelihood, B."""
    mx = logB.max(axis=1, keepdims=True)
    B = np.exp(logB - mx)                       # rescaled emissions (avoids underflow)
    T, K = B.shape
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = startprob * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ transmat) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    ll = float(np.log(c).sum() + mx.sum())
    return alpha, c, ll, B


def causal_filter(startprob, transmat, means, var, X) -> np.ndarray:
    """Filtered state probabilities P(s_t | x_1..x_t) - uses only past + present data."""
    var = _diag(var)
    alpha, _, _, _ = _forward(startprob, transmat, log_emission(X, means, var))
    return alpha


def loglik(startprob, transmat, means, var, X) -> float:
    var = _diag(var)
    return _forward(startprob, transmat, log_emission(X, means, var))[2]


def _diag(var: np.ndarray) -> np.ndarray:
    """hmmlearn returns diag covariances as (K, D, D); we want (K, D)."""
    var = np.asarray(var)
    return np.diagonal(var, axis1=1, axis2=2) if var.ndim == 3 else var


class NumpyGaussianHMM:
    def __init__(self, n_components: int, n_iter: int = 100, tol: float = 1e-3,
                 min_covar: float = 1e-3, seed: int = 0):
        self.K, self.n_iter, self.tol, self.min_covar, self.seed = n_components, n_iter, tol, min_covar, seed

    # ---------- initialisation ----------
    def _init_from_kmeans(self, X):
        km = KMeans(self.K, n_init=3, random_state=self.seed).fit(X)
        self.means_ = km.cluster_centers_.copy()
        self.var_ = np.vstack([
            np.maximum(X[km.labels_ == k].var(axis=0), self.min_covar) if (km.labels_ == k).sum() > 2
            else X.var(axis=0) for k in range(self.K)])
        off = 0.1 / max(self.K - 1, 1)
        self.transmat_ = np.full((self.K, self.K), off) + np.eye(self.K) * (0.9 - off)  # "sticky" start
        self.startprob_ = np.full(self.K, 1.0 / self.K)

    def set_params(self, startprob, transmat, means, var):
        self.startprob_, self.transmat_ = startprob.copy(), transmat.copy()
        self.means_, self.var_ = means.copy(), _diag(var).copy()

    # ---------- EM ----------
    def fit(self, X: np.ndarray, init: dict | None = None):
        if init is None:
            self._init_from_kmeans(X)
        else:
            self.set_params(init["startprob"], init["transmat"], init["means"], init["var"])
        prev = -np.inf
        for _ in range(self.n_iter):
            alpha, c, ll, B = _forward(self.startprob_, self.transmat_, log_emission(X, self.means_, self.var_))
            T = len(X)
            beta = np.empty_like(alpha)
            beta[-1] = 1.0
            for t in range(T - 2, -1, -1):
                beta[t] = (self.transmat_ @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            xi_sum = self.transmat_ * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
            # ---- M-step ----
            self.startprob_ = gamma[0] + 1e-12
            self.startprob_ /= self.startprob_.sum()
            A = xi_sum + 1e-6
            self.transmat_ = A / A.sum(axis=1, keepdims=True)
            g = gamma.sum(axis=0) + 1e-10
            self.means_ = (gamma.T @ X) / g[:, None]
            var = np.vstack([(gamma[:, k, None] * (X - self.means_[k]) ** 2).sum(axis=0) / g[k]
                             for k in range(self.K)])
            self.var_ = np.maximum(var, self.min_covar)
            if ll - prev < self.tol:
                break
            prev = ll
        self.loglik_ = loglik(self.startprob_, self.transmat_, self.means_, self.var_, X)
        return self

    # ---------- inference ----------
    def score(self, X):
        return loglik(self.startprob_, self.transmat_, self.means_, self.var_, X)

    def filter_proba(self, X):
        return causal_filter(self.startprob_, self.transmat_, self.means_, self.var_, X)

    def viterbi(self, X):
        """Most likely FULL path (uses future data - descriptive use only)."""
        logB = log_emission(X, self.means_, self.var_)
        logA, T = np.log(self.transmat_), len(X)
        delta = np.empty((T, self.K))
        psi = np.zeros((T, self.K), dtype=int)
        delta[0] = np.log(self.startprob_) + logB[0]
        for t in range(1, T):
            cand = delta[t - 1][:, None] + logA
            psi[t] = cand.argmax(axis=0)
            delta[t] = cand.max(axis=0) + logB[t]
        path = np.empty(T, dtype=int)
        path[-1] = delta[-1].argmax()
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def n_free_params(self, D):
        K = self.K
        return (K - 1) + K * (K - 1) + 2 * K * D

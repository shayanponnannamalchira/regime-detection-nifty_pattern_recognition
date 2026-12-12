"""
Tests for the properties that make the evaluation HONEST (no lookahead, no leakage),
plus basic correctness. Run with:  python -m unittest discover -s tests -v   (or pytest)
"""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from sklearn.metrics import adjusted_rand_score  # noqa: E402

from regimes.backtest import CostProfile, cost_profiles, regime_exposure, run_backtest  # noqa: E402
from regimes.config import Config  # noqa: E402
from regimes.evaluation import run_lengths, transition_matrix  # noqa: E402
from regimes.features import compute_features  # noqa: E402
from regimes.models import REGISTRY  # noqa: E402
from regimes.synthetic import make_synthetic  # noqa: E402
from regimes.walkforward import Block, walk_forward  # noqa: E402

DATA = make_synthetic(n_days=1500, n_stocks=12, seed=3)
CFG = Config()
CFG.feature_cols = CFG.feature_cols + ("dd_252",)   # include every feature so causality of ALL of them is tested
FEATS = compute_features(DATA, CFG)
VOL_IDX = list(FEATS.columns).index(CFG.vol_col)


class TestFeaturesCausal(unittest.TestCase):
    def test_features_do_not_use_future_data(self):
        """Features computed on truncated data must equal the same rows computed on the full data."""
        full = FEATS
        part = compute_features(DATA.truncate(1000), CFG)
        common = part.index
        pd.testing.assert_frame_equal(part, full.loc[common], check_exact=False, rtol=1e-10, atol=1e-12)


class TestModels(unittest.TestCase):
    def setUp(self):
        self.X = FEATS[list(Config().feature_cols)].to_numpy()
        self.vi = list(Config().feature_cols).index("log_rv_21")

    def test_hmm_prediction_is_causal(self):
        cfg = Config(hmm_backend="numpy", n_init=2)
        m = REGISTRY["HMM"](cfg, 3, self.vi, seed=0).fit(self.X[:800])
        full = m.predict(self.X)
        for t in (850, 1000, 1300):
            np.testing.assert_array_equal(m.predict(self.X[:t]), full[:t])   # label at t unaffected by rows > t

    def test_viterbi_and_causal_filter_are_different_procedures(self):
        """Sanity check of the test above: the full-sample Viterbi path (which sees the future) is NOT the
        same as the causal filter, so choosing the wrong one for trading would change the labels."""
        cfg = Config(hmm_backend="numpy", n_init=2)
        m = REGISTRY["HMM"](cfg, 3, self.vi, seed=0).fit(self.X[:800])
        self.assertFalse(np.array_equal(m.predict_smoothed(self.X), m.predict(self.X)))

    def test_regimes_are_ordered_by_training_volatility(self):
        for name in ("HMM", "GMM", "KMeans", "VolQ"):
            m = REGISTRY[name](Config(hmm_backend="numpy", n_init=2), 3, self.vi, seed=0).fit(self.X[:900])
            lab = m.predict(self.X[:900])
            means = [self.X[:900][lab == r, self.vi].mean() for r in range(3) if (lab == r).any()]
            self.assertEqual(means, sorted(means), msg=name)

    def test_scaler_uses_train_rows_only(self):
        m = REGISTRY["KMeans"](Config(), 3, self.vi, seed=0).fit(self.X[:500])
        np.testing.assert_allclose(m.scaler.mean_, self.X[:500].mean(axis=0))


class TestWalkForwardNoLeak(unittest.TestCase):
    def test_labels_before_q_ignore_everything_after_q(self):
        """Corrupt all rows from q onward; labels for rows < q must not change (for every method)."""
        cfg = Config(hmm_backend="numpy", ae_backend="sklearn", n_init=2, min_train_days=500, refit_every=200)
        X = FEATS[list(cfg.feature_cols)].iloc[:1100]
        q = 900
        X2 = X.copy()
        X2.iloc[q:] = X2.iloc[q:].to_numpy() * 4.0 + 7.0
        meths = ("HMM", "GMM", "KMeans", "AE", "VolQ")
        l1, _ = walk_forward(X, cfg, 3, methods=meths, verbose=False)
        l2, _ = walk_forward(X2, cfg, 3, methods=meths, verbose=False)
        pd.testing.assert_frame_equal(l1.iloc[:q], l2.iloc[:q])


class TestBacktest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2015-01-01", periods=400)
        self.px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 400))), index=idx)

    def test_exposure_at_t_only_affects_returns_from_t_plus_lag(self):
        e1 = pd.Series(1.0, index=self.px.index)
        e2 = e1.copy()
        t0 = 200
        e2.iloc[t0] = 0.0
        for lag in (1, 2):
            a = run_backtest(self.px, e1, cost_profiles()["gross"], 0.05, lag)["ret"]
            b = run_backtest(self.px, e2, cost_profiles()["gross"], 0.05, lag)["ret"]
            before = a.index < self.px.index[t0 + lag]
            np.testing.assert_allclose(a[before], b[before])
            self.assertFalse(np.allclose(a[~before], b[~before]))

    def test_buyhold_gross_equals_index_return(self):
        e = pd.Series(1.0, index=self.px.index)
        df = run_backtest(self.px, e, cost_profiles()["gross"], 0.05, 1)
        np.testing.assert_allclose(df["ret"], self.px.pct_change().loc[df.index])

    def test_cash_only_earns_cash_rate(self):
        e = pd.Series(0.0, index=self.px.index)
        df = run_backtest(self.px, e, cost_profiles()["futures"], 0.05, 1)
        np.testing.assert_allclose(df["ret"], (1.05) ** (1 / 252) - 1)

    def test_round_trip_costs_equal_buy_plus_sell(self):
        cp = CostProfile("t", 3.0, 7.0)
        e = pd.Series(0.0, index=self.px.index)
        e.iloc[100:150] = 1.0                                   # one round trip
        df = run_backtest(self.px, e, cp, 0.0, 1)
        self.assertAlmostEqual(df["cost"].sum() * 1e4, 10.0, places=9)

    def test_costs_never_help(self):
        rng = np.random.default_rng(1)
        e = pd.Series(rng.integers(0, 2, len(self.px)).astype(float), index=self.px.index)
        g = run_backtest(self.px, e, cost_profiles()["gross"], 0.05, 1)["ret"].sum()
        f = run_backtest(self.px, e, cost_profiles()["futures"], 0.05, 1)["ret"].sum()
        self.assertLess(f, g)

    def test_train_mean_rule_never_reads_the_first_test_day(self):
        """The last training row's 'next-day return' is the first TEST day's return: it must be excluded."""
        n, s, e_ = 300, 200, 250
        idx = pd.bdate_range("2015-01-01", periods=n)
        labels = pd.Series(np.r_[np.zeros(s, int), np.ones(e_ - s, int), -np.ones(n - e_, int)], index=idx)
        tl = np.zeros(s, dtype=int)
        tl[-1] = 1                                              # only the last train row is regime 1 ...
        fwd_a = pd.Series(0.001, index=idx)
        fwd_b = fwd_a.copy()
        fwd_b.iloc[s - 1] = -0.5                                # ... and its forward return is the leak
        blk = Block("X", s, e_, tl, 0.0, "-")
        ea = regime_exposure(labels, [blk], fwd_a, 2, "train_mean")
        eb = regime_exposure(labels, [blk], fwd_b, 2, "train_mean")
        pd.testing.assert_series_equal(ea, eb)


class TestEvaluation(unittest.TestCase):
    def test_run_lengths_and_transitions(self):
        lab = np.array([0, 0, 1, 1, 1, 0, 2, 2])
        rl = run_lengths(lab)
        self.assertEqual(list(rl["length"]), [2, 3, 1, 2])
        P = transition_matrix(lab, 3)
        np.testing.assert_allclose(P.sum(axis=1), 1.0)
        self.assertAlmostEqual(P[0, 0], 1 / 3)

    def test_planted_regimes_are_recovered_above_chance(self):
        """Planted-regime sanity check. Thresholds are deliberately modest: with overlapping 21d-window
        features, calm vs choppy is genuinely hard to separate (a pure realised-vol rule scores ~0.25)."""
        d = make_synthetic(seed=0)
        cfg = Config(hmm_backend="numpy", n_init=3)
        F = compute_features(d, cfg)
        truth = d.true_regimes.loc[F.index].to_numpy()
        X, vi = F.to_numpy(), list(F.columns).index(cfg.vol_col)
        for name in ("HMM", "GMM", "KMeans"):
            lab = REGISTRY[name](cfg, 3, vi, seed=1).fit(X).predict(X)
            self.assertGreater(adjusted_rand_score(truth, lab), 0.10, msg=name)
            crisis_recall = ((lab == 2) & (truth == 2)).sum() / (truth == 2).sum()
            self.assertGreater(crisis_recall, 0.5, msg=name)


class TestOptionalBackends(unittest.TestCase):
    """These only run if hmmlearn / torch are installed (they are NOT in the build sandbox)."""

    def test_hmmlearn_backend_matches_numpy_and_filter_consistent(self):
        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            self.skipTest("hmmlearn not installed")
        from regimes.hmm_numpy import causal_filter, loglik
        X = FEATS[list(Config().feature_cols)].to_numpy()
        X = (X - X.mean(0)) / X.std(0)
        h = GaussianHMM(3, covariance_type="diag", n_iter=100, random_state=0).fit(X)
        ll_own = loglik(h.startprob_, h.transmat_, h.means_, h.covars_, X)       # our likelihood code, hmmlearn params
        self.assertAlmostEqual(ll_own, h.score(X), delta=1e-6 * abs(h.score(X)))
        alpha = causal_filter(h.startprob_, h.transmat_, h.means_, h.covars_, X)
        # At the LAST timestep the filtered and smoothed posteriors coincide:
        np.testing.assert_allclose(alpha[-1], h.predict_proba(X)[-1], atol=1e-6)

    def test_torch_lstm_autoencoder_smoke(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        cfg = Config(ae_backend="torch", ae_epochs=3)
        X = FEATS[list(cfg.feature_cols)].to_numpy()[:400]
        m = REGISTRY["AE"](cfg, 3, VOL_IDX if VOL_IDX < X.shape[1] else 0, seed=0).fit(X)
        lab = m.predict(X)
        self.assertEqual(len(lab), len(X))
        self.assertTrue((lab[: cfg.ae_window - 1] == -1).all())
        self.assertTrue(set(lab[cfg.ae_window - 1:]) <= {0, 1, 2})


if __name__ == "__main__":
    unittest.main(verbosity=2)

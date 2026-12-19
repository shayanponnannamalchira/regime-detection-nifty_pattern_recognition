"""Tests for regime-based volatility targeting (src/regimes/sizing.py)."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from regimes.config import Config  # noqa: E402
from regimes.features import compute_features  # noqa: E402
from regimes.sizing import (  # noqa: E402
    apply_band,
    hmm_vol_forecast,
    realised_forward_vol,
    trailing_vol_forecast,
    vol_target_exposure,
)
from regimes.synthetic import make_synthetic  # noqa: E402

DATA = make_synthetic(n_days=1300, n_stocks=10, seed=5)
CFG = Config(hmm_backend="numpy", n_init=2, min_train_days=500, refit_every=200)
X = compute_features(DATA, CFG)[list(CFG.feature_cols)].iloc[:1100]
PX = DATA.index_close


class TestBand(unittest.TestCase):
    def test_small_moves_are_skipped_and_large_ones_taken(self):
        e = pd.Series([np.nan, 1.0, 0.95, 0.85, 0.84, 1.0])
        out = apply_band(e, 0.10)
        np.testing.assert_allclose(out.to_numpy(), [np.nan, 1.0, 1.0, 0.85, 0.85, 1.0])

    def test_exposure_is_capped_and_positive(self):
        fc = pd.Series([0.05, 0.10, 0.40])
        tgt = pd.Series([0.20, 0.20, 0.20])
        out = vol_target_exposure(fc, tgt, cap=1.0, band=0.0)
        np.testing.assert_allclose(out.to_numpy(), [1.0, 1.0, 0.5])


class TestNoLookahead(unittest.TestCase):
    def test_hmm_forecast_before_q_ignores_everything_after_q(self):
        q = 900
        X2 = X.copy()
        X2.iloc[q:] = X2.iloc[q:].to_numpy() * 4.0 + 7.0
        px2 = PX.copy()
        cut = X.index[q]
        px2[px2.index >= cut] = px2[px2.index >= cut] * 1.5
        f1, t1 = hmm_vol_forecast(X, PX, CFG, 3)
        f2, t2 = hmm_vol_forecast(X2, px2, CFG, 3)
        pd.testing.assert_series_equal(f1.iloc[:q], f2.iloc[:q])
        pd.testing.assert_series_equal(t1.iloc[:q], t2.iloc[:q])

    def test_forecast_starts_at_first_out_of_sample_day(self):
        f, t = hmm_vol_forecast(X, PX, CFG, 3)
        self.assertTrue(f.iloc[:CFG.min_train_days].isna().all())
        self.assertTrue(f.iloc[CFG.min_train_days:].notna().all())
        self.assertTrue((f.dropna() > 0).all())

    def test_trailing_baseline_is_causal(self):
        q = 900
        px2 = PX.copy()
        px2[px2.index >= X.index[q]] *= 2.0
        f1, _ = trailing_vol_forecast(PX, X.index, CFG)
        f2, _ = trailing_vol_forecast(px2, X.index, CFG)
        pd.testing.assert_series_equal(f1.iloc[:q], f2.iloc[:q])

    def test_realised_forward_vol_uses_the_next_h_days(self):
        h, t = 21, 400
        r = PX.pct_change()
        exp = r.iloc[t + 1: t + 1 + h].std() * np.sqrt(252)
        self.assertAlmostEqual(realised_forward_vol(PX, h).iloc[t], exp, places=12)


if __name__ == "__main__":
    unittest.main()

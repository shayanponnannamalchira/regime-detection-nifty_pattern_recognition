"""Tests for the volatility forecast comparison (src/regimes/volatility.py) and the reality check."""
import numpy as np
import pandas as pd
import pytest

from regimes.backtest import reality_check
from regimes.config import Config
from regimes.features import compute_features
from regimes.synthetic import make_synthetic
from regimes.volatility import (
    _gjr_path,
    diebold_mariano,
    fit_gjr,
    fit_har,
    forecast_all,
    forward_variance,
    gjr_forecast,
    pooled_dm,
    qlike,
    score_forecasts,
)

H = 21
CFG = Config(hmm_backend="numpy", n_init=2, min_train_days=500, refit_every=200)


@pytest.fixture(scope="module")
def market():
    data = make_synthetic(n_days=1300, n_stocks=10, seed=5)
    X = compute_features(data, CFG)[list(CFG.feature_cols)].iloc[:1100]
    return X, data.index_close


@pytest.fixture(scope="module")
def forecasts(market):
    return forecast_all(*market, CFG, H)


def simulate_gjr(a, g, b, n, seed=0, var0=1e-4):
    z = np.random.default_rng(seed).standard_normal(n)
    r, s2 = np.empty(n), var0
    for t in range(n):
        r[t] = np.sqrt(s2) * z[t]
        s2 = var0 * (1 - a - g / 2 - b) + (a + g * (r[t] < 0)) * r[t] ** 2 + b * s2
    return r


def test_forecasts_before_q_ignore_everything_after_q(market, forecasts):
    X, px = market
    q = 900
    X2, px2 = X.copy(), px.copy()
    X2.iloc[q:] = X2.iloc[q:] * 4 + 7
    later = px2.index >= X.index[q]
    px2[later] *= np.linspace(1.5, 3, later.sum())
    pd.testing.assert_frame_equal(forecasts.iloc[:q], forecast_all(X2, px2, CFG, H).iloc[:q])


def test_forecasts_exist_exactly_on_test_days_and_are_positive(forecasts):
    assert forecasts.iloc[: CFG.min_train_days].isna().all().all()
    assert (forecasts.iloc[CFG.min_train_days:] > 0).all().all()


def test_har_embargo_hides_targets_that_reach_into_the_test_block():
    rng = np.random.default_rng(0)
    F, y = rng.normal(size=(400, 3)), rng.normal(size=400)
    y_leak = y.copy()
    y_leak[300 - H:] = 1e6
    np.testing.assert_array_equal(fit_har(F, y, 300, H)[0], fit_har(F, y_leak, 300, H)[0])


def test_forward_variance_is_the_next_h_days(market):
    r = market[1].pct_change()
    assert forward_variance(r, H).iloc[400] == pytest.approx((r.iloc[401: 401 + H] ** 2).mean())


def test_gjr_filter_matches_the_recursion():
    r, (a, g, b), v = simulate_gjr(0.05, 0.1, 0.85, 200), (0.05, 0.1, 0.85), 1e-4
    s2 = [v]
    for x in r:
        s2.append(v * (1 - a - g / 2 - b) + (a + g * (x < 0)) * x**2 + b * s2[-1])
    np.testing.assert_allclose(_gjr_path((a, g, b), r, v), s2)


def test_gjr_recovers_simulated_parameters():
    (a, g, b), _ = fit_gjr(simulate_gjr(0.04, 0.12, 0.86, 20_000))
    assert a == pytest.approx(0.04, abs=0.02)
    assert g == pytest.approx(0.12, abs=0.03)
    assert b == pytest.approx(0.86, abs=0.03)


def test_gjr_forecast_reverts_to_long_run_variance():
    r = simulate_gjr(0.05, 0.1, 0.85, 500)
    assert gjr_forecast((0.05, 0.1, 0.85), 1e-4, r, 5000)[-1] == pytest.approx(1e-4, rel=0.05)


def test_qlike_is_zero_only_for_a_perfect_forecast():
    assert qlike(2.0, 2.0) == 0
    assert qlike(1.0, 2.0) > qlike(4.0, 2.0) > 0               # under-forecasting risk costs more


def test_diebold_mariano_sign_and_size():
    rng = np.random.default_rng(1)
    base = rng.normal(1, 0.2, 2000)
    better = diebold_mariano(base - 0.1 + rng.normal(0, 0.1, 2000), base, 5)
    assert better["diff"] < 0 and better["p"] < 0.01
    assert diebold_mariano(base + rng.normal(0, 0.1, 2000), base, 5)["p"] > 0.01


def test_score_table_has_no_test_for_the_benchmark(market, forecasts):
    t = score_forecasts(forecasts, forward_variance(market[1].pct_change(), H), H)
    assert np.isnan(t.loc["HAR", "DM_p"]) and t.drop(index="HAR")["DM_p"].between(0, 1).all()


def test_reality_check_separates_skill_from_luck():
    rng = np.random.default_rng(2)
    noise = pd.DataFrame(rng.normal(0.0004, 0.01, (2000, 9)), columns=[f"s{i}" for i in range(8)] + ["B"])
    assert reality_check(noise, "B", 0.0, 300, 21)["p_value"] > 0.05
    skilled = noise.assign(s3=noise["s3"] + 0.002)
    res = reality_check(skilled, "B", 0.0, 300, 21)
    assert res["best"] == "s3" and res["p_value"] < 0.05


def test_vix_models_are_causal_and_use_the_vix(market, forecasts):
    X, px = market
    q = 900
    vix = pd.Series(np.exp(np.random.default_rng(3).normal(3, 0.3, len(px))), index=px.index)
    later = vix.copy()
    later[later.index >= X.index[q]] *= 3
    a, b = forecast_all(X, px, CFG, H, vix=vix), forecast_all(X, px, CFG, H, vix=later)
    pd.testing.assert_frame_equal(a.iloc[:q], b.iloc[:q])
    assert not np.allclose(a["HAR+VIX"].iloc[q:], b["HAR+VIX"].iloc[q:])
    pd.testing.assert_frame_equal(a[forecasts.columns], forecasts)             # VIX changes no other model
    np.testing.assert_allclose(a["Combination"], (a["GJR-GARCH"] + a["HAR+VIX"]) / 2)


def test_pooled_dm_does_not_gain_significance_from_duplicated_markets():
    rng = np.random.default_rng(4)
    loss = pd.DataFrame({"HAR": 1.0, "M": 1 + rng.normal(-0.01, 0.2, 1000)})
    one, many = pooled_dm({"a": loss}, "M", 5), pooled_dm({k: loss for k in "abcdef"}, "M", 5)
    assert one["t"] == pytest.approx(many["t"])

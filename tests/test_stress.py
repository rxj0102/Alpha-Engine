import numpy as np
import pandas as pd

from src import stress as st


def test_delay_moves_dates_and_keeps_weights(prices):
    t = pd.DataFrame(1 / 6, index=prices.index[[300, 320, 1299]], columns=prices.columns)
    out = st.delay_targets(t, prices.index, 5)
    assert list(out.index) == list(prices.index[[305, 325]])  # the last one falls past the end
    np.testing.assert_allclose(out.values, 1 / 6)
    pd.testing.assert_frame_equal(st.delay_targets(t, prices.index, 0), t, check_freq=False)


def test_regime_rule_is_causal(prices):
    dates = prices.index[[400, 700, 900]]
    a = st.turbulent(prices["F"], dates)
    changed = prices["F"].copy()
    changed.iloc[900:] *= np.linspace(1, 9, 400)  # from the last rebalance day onward
    pd.testing.assert_series_equal(a, st.turbulent(changed, dates))


def test_regime_rule_flags_a_volatile_stretch():
    rng = np.random.default_rng(1)
    vol = np.r_[np.full(600, 0.005), np.full(200, 0.03)]
    p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, vol))), index=pd.bdate_range("2015-01-01", periods=800))
    assert st.turbulent(p, p.index[[750]]).all()

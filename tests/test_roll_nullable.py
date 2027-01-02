import pandas as pd
import pytest

import empyrical


@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
@pytest.mark.parametrize(
    "name",
    [
        "roll_annual_volatility",
        "roll_max_drawdown",
        "roll_sharpe_ratio",
        "roll_sortino_ratio",
    ],
)
def test_rolling_metrics_accept_nullable_returns(name, dtype):
    # pct_change on nullable prices leaves <NA>, not NaN, in the first row.
    returns = pd.Series([100, 102, 101, 104, 103, 107], dtype=dtype).pct_change()
    roll = getattr(empyrical, name)
    expected = roll(returns.astype(float), window=3)
    pd.testing.assert_series_equal(roll(returns, window=3), expected)


@pytest.mark.parametrize("name", ["roll_alpha", "roll_beta"])
def test_rolling_factor_metrics_accept_nullable_returns(name):
    returns = pd.Series([100, 102, 101, 104, 103, 107], dtype="Float64").pct_change()
    factor_returns = pd.Series([0.0, 0.01, -0.01, 0.02, 0.0, 0.01])
    roll = getattr(empyrical, name)
    expected = roll(returns.astype(float), factor_returns, window=3)
    pd.testing.assert_series_equal(roll(returns, factor_returns, window=3), expected)

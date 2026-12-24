import numpy as np
import pandas as pd
import pytest

from empyrical.stats import roll_cagr


def test_roll_cagr_matches_compounded_window_growth():
    returns = np.array([0.1, -0.1, 0.2])
    # Two periods per year, so each two-period window spans one year.
    expected = [1.1 * 0.9 - 1, 0.9 * 1.2 - 1]
    np.testing.assert_allclose(roll_cagr(returns, 2, annualization=2), expected)


def test_roll_cagr_counts_missing_periods_and_keeps_dates():
    dates = pd.bdate_range("2024-01-02", periods=4)
    returns = pd.Series([0.01, np.nan, -0.02, 0.03], index=dates)
    # Monthly data: three periods are a quarter year, so the exponent is 4.
    expected = pd.Series(
        [(1.01 * 0.98) ** 4 - 1, (0.98 * 1.03) ** 4 - 1], index=dates[2:]
    )
    pd.testing.assert_series_equal(roll_cagr(returns, 3, period="monthly"), expected)


def test_roll_cagr_writes_to_output_buffer():
    out = np.empty(2)
    returns = np.array([0.1, -0.1, 0.2])
    result = roll_cagr(returns, 2, annualization=2, out=out)
    assert result is out
    np.testing.assert_allclose(out, [-0.01, 0.08])


@pytest.mark.parametrize("as_frame", [False, True])
def test_roll_cagr_rejects_multistrategy_input(as_frame):
    # The unary rolling wrapper transposes all axes of a 2-D input, so it
    # cannot safely calculate a separate return series for each strategy.
    returns = np.array([[0.1, 0.01], [-0.1, 0.02], [0.2, 0.03]])
    if as_frame:
        returns = pd.DataFrame(returns, columns=["a", "b"])
    with pytest.raises(ValueError, match="one-dimensional"):
        roll_cagr(returns, 2, annualization=2)

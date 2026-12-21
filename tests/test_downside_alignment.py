import numpy as np
import pandas as pd
import pytest

import empyrical


def test_downside_risk_aligns_required_return_by_index():
    index = pd.to_datetime(["2020-01-02", "2020-01-01"])
    returns = pd.Series([0.05, -0.04], index=index)
    # Same dates as returns, stored in the opposite order, and not constant.
    required_return = pd.Series([0.01, 0.00], index=index[::-1])
    # 2020-01-01: -0.04 - 0.01 = -0.05; 2020-01-02: 0.05 - 0.00 = 0.05
    expected = np.sqrt(np.mean(np.square([-0.05, 0.0])))
    got = empyrical.downside_risk(
        returns, required_return=required_return, annualization=1
    )
    np.testing.assert_almost_equal(got, expected, 8)


def test_downside_risk_ndarray_accepts_series_thresholds():
    returns = np.array([[0.05, 0.01], [-0.04, -0.03]])
    thresholds = pd.Series([0.0, 0.02], index=["a", "b"])
    actual = empyrical.downside_risk(returns, thresholds, annualization=1)
    np.testing.assert_allclose(actual, [np.sqrt(0.0008), np.sqrt(0.0013)])


def test_downside_risk_omits_dates_without_a_required_return():
    dates = pd.date_range("2020-01-01", periods=3)
    returns = pd.Series([-0.03, 0.04, -0.02], index=dates)
    required_return = pd.Series([0.02, 0.04], index=dates[:2])
    result = empyrical.downside_risk(
        returns, required_return=required_return, annualization=1
    )
    np.testing.assert_allclose(result, np.sqrt(0.0025 / 2))
    control = empyrical.downside_risk(
        np.array([-0.03, 0.04, np.nan]),
        required_return=np.array([0.02, 0.04, np.nan]),
        annualization=1,
    )
    np.testing.assert_allclose(result, control)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("metric", [empyrical.downside_risk, empyrical.sortino_ratio])
def test_dataframe_thresholds_keep_strategy_order(reverse, metric):
    returns = pd.DataFrame(
        {"z": [0.04, -0.02, 0.03, -0.01], "a": [0.02, -0.01, 0.015, -0.005]}
    )
    thresholds = pd.Series([0.0, 0.01], index=returns.columns)
    if reverse:
        thresholds = thresholds.iloc[::-1]
    downside = np.sqrt([0.0005 / 4, 0.000625 / 4])
    expected = (
        downside
        if metric is empyrical.downside_risk
        else np.array([0.01, -0.005]) / downside
    )
    result = metric(returns, thresholds, annualization=1)
    pd.testing.assert_series_equal(result, pd.Series(expected, index=returns.columns))
    out = np.full(2, np.nan)
    result = metric(returns, thresholds, annualization=1, out=out)
    pd.testing.assert_series_equal(result, pd.Series(expected, index=returns.columns))
    np.testing.assert_allclose(out, expected)


def test_dataframe_thresholds_with_missing_returns_and_precomputed_downside():
    columns = pd.MultiIndex.from_tuples(
        [("z", "daily"), ("a", "daily")], names=["strategy", "frequency"]
    )
    returns = pd.DataFrame(
        [[0.04, np.nan], [-0.02, -0.01], [0.03, 0.015], [np.nan, -0.005]],
        columns=columns,
    )
    thresholds = pd.Series([0.01, 0.0], index=columns[::-1])
    # Each strategy has three observed returns, with a different missing day.
    downside = np.sqrt([0.0004 / 3, 0.000625 / 3])
    expected = np.array([0.05 / 3, -0.03 / 3]) / downside
    before = returns.copy()
    thresholds_before = thresholds.copy()
    risk = empyrical.downside_risk(returns, thresholds, annualization=1)
    pd.testing.assert_series_equal(risk, pd.Series(downside, index=columns))
    for supplied in (None, downside):
        out = np.empty(2)
        result = empyrical.sortino_ratio(
            returns, thresholds, annualization=1, out=out, _downside_risk=supplied
        )
        pd.testing.assert_series_equal(result, pd.Series(expected, index=columns))
        np.testing.assert_allclose(out, expected)
    pd.testing.assert_frame_equal(returns, before)
    pd.testing.assert_series_equal(thresholds, thresholds_before)


@pytest.mark.parametrize(
    "metric, expected",
    [(empyrical.downside_risk, 0.0125), (empyrical.sortino_ratio, -0.4)],
)
def test_dataframe_thresholds_keep_missing_value_with_strategy(metric, expected):
    returns = pd.DataFrame(
        {"z": [0.04, -0.02, 0.03, -0.01], "a": [0.02, -0.01, 0.015, -0.005]}
    )
    thresholds = pd.Series([0.01, np.nan], index=["a", "z"])
    result = metric(returns, thresholds, annualization=1)
    pd.testing.assert_series_equal(
        result, pd.Series([np.nan, expected], index=returns.columns)
    )

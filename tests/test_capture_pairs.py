from math import prod

import numpy as np
import pandas as pd
import pytest

import empyrical as ep


def geometric_capture(paired_strategy, paired_benchmark, annualization=1):
    exponent = annualization / len(paired_strategy)
    strategy_gain = prod(1 + value for value in paired_strategy) ** exponent - 1
    benchmark_gain = prod(1 + value for value in paired_benchmark) ** exponent - 1
    return strategy_gain / benchmark_gain


@pytest.mark.parametrize("reverse", [False, True])
def test_capture_uses_shared_dates_when_benchmark_starts_late(reverse):
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    strategy = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, 0.02], index=dates)
    benchmark = pd.Series([0.02, -0.01, 0.01, 0.01], index=dates[2:])
    if reverse:
        benchmark = benchmark.iloc[::-1]
    expected = geometric_capture([0.03, -0.02, 0.01, 0.02], [0.02, -0.01, 0.01, 0.01])
    assert ep.capture(strategy, benchmark, period=ep.YEARLY) == pytest.approx(expected)


@pytest.mark.parametrize("representation", ["series", "array", "mixed"])
def test_capture_excludes_price_gaps_from_both_annualization_horizons(representation):
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    strategy = pd.Series([100.0, 110.0, np.nan, 100.0, 120.0, 132.0], index=dates)
    benchmark = pd.Series([100.0, 102.0, 104.0, 100.0, 105.0, np.nan], index=dates)
    strategy = strategy.pct_change(fill_method=None)
    benchmark = benchmark.pct_change(fill_method=None)
    if representation != "series":
        strategy = strategy.to_numpy()
    if representation == "array":
        benchmark = benchmark.to_numpy()
    expected = geometric_capture([0.10, 0.20], [0.02, 0.05])
    assert ep.capture(strategy, benchmark, period=ep.YEARLY) == pytest.approx(expected)


@pytest.mark.parametrize("disjoint_dates", [False, True])
def test_capture_returns_nan_when_there_are_no_present_pairs(disjoint_dates):
    if disjoint_dates:
        left = pd.Series([0.02, -0.01], index=pd.date_range("2024-01-01", periods=2))
        right = pd.Series([0.01, -0.03], index=pd.date_range("2024-02-01", periods=2))
    else:
        left = np.array([0.02, np.nan])
        right = np.array([np.nan, 0.01])
    assert np.isnan(ep.capture(left, right, period=ep.YEARLY))


def test_capture_preserves_occurrences_in_identical_duplicate_indexes():
    dates = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])
    strategy = pd.Series([0.10, np.nan, -0.02], index=dates)
    benchmark = pd.Series([0.05, -0.50, 0.01], index=dates)
    expected = geometric_capture([0.10, -0.02], [0.05, 0.01])
    assert ep.capture(strategy, benchmark, period=ep.YEARLY) == pytest.approx(expected)


@pytest.mark.parametrize(
    "kwargs, factor",
    [
        ({}, 252),
        ({"period": ep.MONTHLY}, 12),
        ({"annualization": 2}, 2),
        ({"period": "hourly", "annualization": 8760}, 8760),
    ],
    ids=["daily-default", "monthly", "custom", "custom-overrides-period"],
)
@pytest.mark.parametrize(
    "metric", [ep.capture, ep.up_capture, ep.down_capture, ep.up_down_capture]
)
def test_capture_uses_same_annualization_for_strategy_and_benchmark(
    metric, kwargs, factor
):
    strategy = np.array([0.002, -0.003, 0.004, -0.001])
    benchmark = np.array([0.001, -0.002, 0.002, -0.0005])
    up = geometric_capture(strategy[::2], benchmark[::2], factor)
    down = geometric_capture(strategy[1::2], benchmark[1::2], factor)
    expected = {
        ep.capture: geometric_capture(strategy, benchmark, factor),
        ep.up_capture: up,
        ep.down_capture: down,
        ep.up_down_capture: up / down,
    }

    assert metric(strategy, benchmark, **kwargs) == pytest.approx(expected[metric])


@pytest.mark.parametrize(
    "metric", [ep.roll_up_capture, ep.roll_down_capture, ep.roll_up_down_capture]
)
def test_rolling_capture_uses_custom_annualization_in_each_window(metric):
    dates = pd.date_range("2024-01-01", periods=3, freq="h")
    strategy = pd.Series([0.02, -0.03, 0.04], index=dates)
    benchmark = pd.Series([0.01, -0.02, 0.02], index=dates)
    first_up = geometric_capture([0.02], [0.01], 2)
    second_up = geometric_capture([0.04], [0.02], 2)
    down = geometric_capture([-0.03], [-0.02], 2)
    expected = {
        ep.roll_up_capture: [first_up, second_up],
        ep.roll_down_capture: [down, down],
        ep.roll_up_down_capture: [first_up / down, second_up / down],
    }

    result = metric(strategy, benchmark, window=2, period="hourly", annualization=2)
    pd.testing.assert_index_equal(result.index, dates[1:])
    np.testing.assert_allclose(result.to_numpy(), expected[metric])

from math import prod

import numpy as np
import pandas as pd
import pytest

import empyrical as ep


def yearly_capture(paired_strategy, paired_benchmark):
    years = len(paired_strategy)
    strategy_gain = prod(1 + value for value in paired_strategy) ** (1 / years) - 1
    benchmark_gain = prod(1 + value for value in paired_benchmark) ** (1 / years) - 1
    return strategy_gain / benchmark_gain


@pytest.mark.parametrize("reverse", [False, True])
def test_capture_uses_shared_dates_when_benchmark_starts_late(reverse):
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    strategy = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, 0.02], index=dates)
    benchmark = pd.Series([0.02, -0.01, 0.01, 0.01], index=dates[2:])
    if reverse:
        benchmark = benchmark.iloc[::-1]
    expected = yearly_capture([0.03, -0.02, 0.01, 0.02], [0.02, -0.01, 0.01, 0.01])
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
    expected = yearly_capture([0.10, 0.20], [0.02, 0.05])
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
    expected = yearly_capture([0.10, -0.02], [0.05, 0.01])
    assert ep.capture(strategy, benchmark, period=ep.YEARLY) == pytest.approx(expected)

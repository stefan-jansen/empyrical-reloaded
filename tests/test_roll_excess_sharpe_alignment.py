from statistics import mean, stdev

import numpy as np
import pandas as pd
import pytest

from empyrical.stats import roll_excess_sharpe


def _expected_windows(active, window):
    width = min(len(active), window)
    return [
        mean(sample) / stdev(sample) if len(sample) >= 2 else np.nan
        for end in range(width, len(active) + 1)
        for sample in [[v for v in active[end - width : end] if not np.isnan(v)]]
    ]


@pytest.mark.parametrize(
    "order", [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [2, 0, 5, 1, 4, 3]]
)
def test_reordering_benchmark_dates_cannot_change_rolling_excess_sharpe(order):
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    returns = pd.Series([0.04, -0.02, 0.03, 0.01, -0.01, 0.05], index=dates)
    factor = pd.Series([0.01, 0.01, -0.01, 0.02, -0.02, 0.0], index=dates)
    expected = pd.Series(
        _expected_windows([0.03, -0.03, 0.04, -0.01, 0.01, 0.05], 3), index=dates[2:]
    )
    actual = roll_excess_sharpe(returns, factor.iloc[order], window=3)
    pd.testing.assert_series_equal(actual, expected, atol=1e-15, rtol=1e-12)


def test_unequal_shifted_series_keep_missing_rows_in_union_windows():
    dates = pd.date_range("2024-01-01", periods=7, tz="UTC")
    returns = pd.Series([0.04, -0.02, np.nan, 0.01, -0.01], index=dates[:5])
    factor = pd.Series([0.01, 0.01, -0.01, 0.02, -0.02, 0.03], index=dates[1:])
    expected = pd.Series(
        _expected_windows([np.nan, -0.03, np.nan, 0.02, -0.03, np.nan, np.nan], 3),
        index=dates[2:],
    )
    actual = roll_excess_sharpe(returns, factor.iloc[::-1], window=3)
    pd.testing.assert_series_equal(actual, expected, atol=1e-15, rtol=1e-12)


def test_non_date_labels_keep_observed_union_order_and_endpoint_labels():
    returns = pd.Series([0.04, -0.02, 0.03, 0.01], index=[3, 1, 4, 2])
    factor = pd.Series([0.01, 0.01, -0.01, 0.02], index=[1, 2, 3, 5])
    expected = pd.Series(
        _expected_windows([0.05, -0.03, np.nan, 0.0, np.nan], 3), index=[4, 2, 5]
    )
    pd.testing.assert_series_equal(
        roll_excess_sharpe(returns, factor, 3), expected, atol=1e-15, rtol=1e-12
    )


def test_price_pct_change_and_dropped_missing_returns_keep_date_pairing():
    dates = pd.date_range("2024-01-01", periods=7)
    a = np.array([100, 104, 102, 105, 106, 105, 110])
    b = np.array([100, 101, 102, 101, 103, 101, 101])
    returns = pd.Series(a, index=dates).pct_change(fill_method=None).dropna()
    factor = pd.Series(b, index=dates).pct_change(fill_method=None)
    active = np.r_[np.nan, a[1:] / a[:-1] - b[1:] / b[:-1]]
    expected = pd.Series(_expected_windows(active, 3), index=dates[2:])
    pd.testing.assert_series_equal(
        roll_excess_sharpe(returns, factor.iloc[::-1], 3),
        expected,
        atol=1e-13,
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "left_empty,right_empty", [(True, False), (False, True), (True, True)]
)
def test_empty_series_align_to_other_stream_without_losing_union_rows(
    left_empty, right_empty
):
    left = pd.Series([], dtype=float) if left_empty else pd.Series([0.01, 0.02])
    right = pd.Series([], dtype=float) if right_empty else pd.Series([0.0, 0.01])
    expected = (
        pd.Series([], dtype=float)
        if left_empty and right_empty
        else pd.Series([np.nan], index=[1])
    )
    pd.testing.assert_series_equal(roll_excess_sharpe(left, right, 3), expected)


def test_disjoint_series_produce_missing_pairs_in_union_windows():
    a = pd.Series([0.02, -0.02], index=[1, 2])
    b = pd.Series([0.01, -0.01], index=[3, 4])
    pd.testing.assert_series_equal(
        roll_excess_sharpe(a, b, 2), pd.Series([np.nan] * 3, index=[2, 3, 4])
    )


def test_identical_duplicate_indexes_preserve_individual_observations():
    a = pd.Series([0.02, 0.04, -0.02, -0.04], index=[1, 1, 2, 2])
    b = pd.Series([0.01, 0.02, -0.01, -0.02], index=[1, 1, 2, 2])
    expected = pd.Series(
        _expected_windows([0.01, 0.02, -0.01, -0.02], 2), index=[1, 2, 2]
    )
    pd.testing.assert_series_equal(
        roll_excess_sharpe(a, b, 2), expected, atol=1e-15, rtol=1e-12
    )


def test_incompatible_duplicate_indexes_reject_ambiguous_observation_pairs():
    with pytest.raises(ValueError, match="duplicate"):
        roll_excess_sharpe(
            pd.Series([0.02, 0.04, -0.02], index=[1, 1, 2]),
            pd.Series([0.01, -0.01, -0.02], index=[1, 2, 2]),
            2,
        )


@pytest.mark.parametrize("representation", ["ndarray", "series_array", "array_series"])
def test_ndarray_and_mixed_inputs_retain_positional_pairing(representation):
    dates = pd.date_range("2024-01-01", periods=6)
    a = np.array([0.04, -0.02, 0.03, 0.01, -0.01, 0.05])
    b = np.array([0.0, -0.02, 0.02, -0.01, 0.01, 0.01])
    lhs = pd.Series(a, index=dates) if representation == "series_array" else a
    rhs = pd.Series(b, index=dates[::-1]) if representation == "array_series" else b
    expected = np.array(_expected_windows([0.04, 0.0, 0.01, 0.02, -0.02, 0.04], 3))
    result = roll_excess_sharpe(lhs=lhs, rhs=rhs, window=3)
    np.testing.assert_allclose(result, expected, atol=1e-15, rtol=1e-12)
    if representation == "series_array":
        pd.testing.assert_index_equal(result.index, dates[2:])
    else:
        assert isinstance(result, np.ndarray)


@pytest.mark.parametrize("positional_out", [False, True])
def test_aligned_series_write_into_original_output_buffer(positional_out):
    a = pd.Series([0.04, -0.02, 0.03, 0.02], index=[0, 1, 2, 3])
    b = pd.Series([0.01, 0.01, -0.01, 0.02], index=[1, 2, 3, 4])
    expected = _expected_windows([np.nan, -0.03, 0.02, 0.03, np.nan], 3)
    buf = np.full(3, 123.0)
    result = (
        roll_excess_sharpe(a, b, 3, buf)
        if positional_out
        else roll_excess_sharpe(a, b, window=3, out=buf)
    )
    assert result is buf
    np.testing.assert_allclose(buf, expected, atol=1e-15, rtol=1e-12)


@pytest.mark.parametrize("window", [1, 2, 20])
def test_short_and_overlong_aligned_windows_preserve_warmup_contract(window):
    dates = pd.date_range("2024-01-01", periods=4)
    a = pd.Series([0.04, -0.02, 0.03, 0.01], index=dates)
    b = pd.Series([0.01, 0.01, -0.01, 0.02], index=dates)
    expected = pd.Series(
        _expected_windows([0.03, -0.03, 0.04, -0.01], window),
        index=dates[min(window, 4) - 1 :],
    )
    pd.testing.assert_series_equal(
        roll_excess_sharpe(a, b.iloc[::-1], window), expected, atol=1e-15, rtol=1e-12
    )


def test_empty_ndarray_output_buffer_is_filled_in_place():
    out = np.full(2, 3.0)
    result = roll_excess_sharpe(np.array([]), np.array([]), 2, out)
    assert result is out
    assert np.isnan(out).all()
    assert roll_excess_sharpe(np.array([]), np.array([]), 2).size == 0


def test_window_remains_required_and_min_periods_is_not_added():
    a = pd.Series([0.02, 0.03, -0.01])
    b = pd.Series([0.01, 0.0, 0.02])
    with pytest.raises(TypeError):
        roll_excess_sharpe(a, b)
    with pytest.raises(TypeError, match="min_periods"):
        roll_excess_sharpe(a, b, 2, min_periods=2)


@pytest.mark.parametrize("active", [0.0, 0.125, -0.125, np.nan])
def test_alignment_preserves_zero_dispersion_and_all_missing_results(active):
    benchmark = pd.Series([0.25, -0.25, 0.5, -0.5])
    returns = benchmark + active
    expected = (
        np.nan if np.isnan(active) or active == 0 else np.copysign(np.inf, active)
    )
    result = roll_excess_sharpe(returns, benchmark.iloc[::-1], 3)
    np.testing.assert_equal(result.to_numpy(), [expected, expected])

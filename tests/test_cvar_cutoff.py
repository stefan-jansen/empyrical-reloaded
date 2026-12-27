import numpy as np
import pandas as pd
import pytest

import empyrical

RETURNS = np.linspace(-0.05, 0.05, 21)


@pytest.mark.parametrize("cutoff", [-1.0, -0.05, -0.01, 1.01, 2.0, np.nan])
def test_conditional_value_at_risk_rejects_cutoff_outside_unit_interval(cutoff):
    with pytest.raises(ValueError, match="cutoff must be in the interval"):
        empyrical.conditional_value_at_risk(RETURNS, cutoff)


@pytest.mark.parametrize("cutoff", [-0.01, 1.01])
def test_conditional_value_at_risk_validates_cutoff_for_all_nan_sample(cutoff):
    with pytest.raises(ValueError, match="cutoff must be in the interval"):
        empyrical.conditional_value_at_risk(np.array([np.nan]), cutoff)


@pytest.mark.parametrize("cutoff", [-1.0, 2.0, np.nan])
def test_conditional_value_at_risk_empty_input_is_nan(cutoff):
    # Mirrors value_at_risk: an empty sample returns NaN without
    # validating the cutoff.
    assert np.isnan(empyrical.conditional_value_at_risk(np.array([]), cutoff))
    assert np.isnan(
        empyrical.conditional_value_at_risk(pd.Series([], dtype=float), cutoff)
    )


@pytest.mark.parametrize(
    "cutoff, expected", [(0.0, -0.25), (0.05, -0.25), (0.5, -0.1875), (1.0, 0.125 / 3)]
)
def test_conditional_value_at_risk_keeps_rank_based_tail(cutoff, expected):
    returns = np.array([-0.125, 0.5, -0.25])
    assert empyrical.conditional_value_at_risk(returns, cutoff) == expected


@pytest.mark.parametrize("dtype", ["Float32", "Float64"])
def test_conditional_value_at_risk_omits_nullable_pct_change_missing_value(dtype):
    returns = pd.Series([128, 112, 168, 126], dtype=dtype).pct_change()

    assert pd.isna(returns.iloc[0])
    assert empyrical.conditional_value_at_risk(returns, cutoff=0.5) == -0.1875


def test_conditional_value_at_risk_validates_cutoff_for_nullable_all_missing():
    returns = pd.Series([128], dtype="Float64").pct_change()

    assert np.isnan(empyrical.conditional_value_at_risk(returns, cutoff=0.5))
    with pytest.raises(ValueError, match="cutoff must be in the interval"):
        empyrical.conditional_value_at_risk(returns, cutoff=-0.01)

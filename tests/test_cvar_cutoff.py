import numpy as np
import pandas as pd
import pytest

import empyrical

RETURNS = np.linspace(-0.05, 0.05, 21)


@pytest.mark.parametrize("cutoff", [-1.0, -0.05, -0.01, 1.01, 2.0, np.nan])
def test_conditional_value_at_risk_rejects_cutoff_outside_unit_interval(cutoff):
    # value_at_risk raises for a cutoff outside [0, 1]; CVaR used to turn
    # the same cutoff into a negative partition index, silently returning
    # the mean of almost the whole sample (cutoff=-1) or NaN (cutoff=-0.05).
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


@pytest.mark.parametrize("cutoff", [0.0, 0.05, 0.5, 1.0])
def test_conditional_value_at_risk_accepts_unit_interval_endpoints(cutoff):
    assert np.isfinite(empyrical.conditional_value_at_risk(RETURNS, cutoff))

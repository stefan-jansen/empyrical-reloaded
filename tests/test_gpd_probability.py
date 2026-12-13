import numpy as np
import pandas as pd
import pytest
from scipy.stats import expon, genpareto

import empyrical
from empyrical.stats import gpd_var_calculator


@pytest.fixture
def threshold_returns():
    rng = np.random.default_rng(11)
    tail = 0.20 + genpareto.rvs(0.30, scale=0.03, size=400, random_state=rng)
    ordinary_losses = rng.uniform(0.001, 0.05, size=3600)
    return np.r_[-tail, -ordinary_losses, np.full(6000, 0.01)]


@pytest.mark.parametrize("input_type", [np.asarray, pd.Series])
def test_gpd_fits_threshold_excesses_instead_of_raw_losses(
    threshold_returns, input_type
):
    returns = input_type(threshold_returns)
    result = empyrical.gpd_risk_estimates(returns, var_p=0.01)
    assert type(result) is type(returns)
    threshold, scale, shape, var, es = result
    assert threshold == 0.20
    excesses = -threshold_returns[:400] - 0.20
    reference_shape, _, reference_scale = genpareto.fit(excesses, floc=0)
    conditional_p = 0.01 * len(returns) / len(excesses)
    reference_var = genpareto.isf(conditional_p, reference_shape, scale=reference_scale)
    reference_es = genpareto.expect(
        args=(reference_shape,),
        scale=reference_scale,
        lb=reference_var,
        conditional=True,
    )
    assert scale == pytest.approx(reference_scale, rel=0.01)
    assert shape == pytest.approx(reference_shape, rel=0.005)
    assert var == pytest.approx(threshold + reference_var, abs=0.0005)
    assert es == pytest.approx(threshold + reference_es, abs=0.0005)


def test_gpd_tail_probability_counts_flat_and_profitable_days(threshold_returns):
    threshold, scale, shape, var, es = empyrical.gpd_risk_estimates(threshold_returns)
    longer = np.r_[threshold_returns, np.tile([0.0, 0.01], 5000)]
    np.testing.assert_allclose(
        empyrical.gpd_risk_estimates(longer, var_p=0.005),
        [threshold, scale, shape, var, es],
    )
    same_probability = empyrical.gpd_risk_estimates(longer, var_p=0.01)
    assert threshold <= same_probability[3] < var
    assert same_probability[4] < es


def test_gpd_uses_strict_exceedances_and_excludes_nonfinite_rows(threshold_returns):
    with_ties = np.r_[threshold_returns[:9000], np.full(1000, -0.20)]
    with_nonfinite = pd.Series(
        np.r_[with_ties, np.nan, -np.inf, np.inf], dtype="Float64"
    )
    boundary_probability = 0.04
    expected = empyrical.gpd_risk_estimates(
        threshold_returns, var_p=boundary_probability
    )
    assert expected[0] == expected[3] == 0.20
    np.testing.assert_allclose(
        empyrical.gpd_risk_estimates(with_nonfinite, var_p=boundary_probability),
        expected,
    )


def test_gpd_returns_no_estimate_when_probability_exceeds_all_loss_fractions(
    threshold_returns,
):
    np.testing.assert_array_equal(
        empyrical.gpd_risk_estimates(threshold_returns, var_p=0.41), np.zeros(5)
    )


@pytest.mark.parametrize("shape", [0.0, 1e-20])
def test_gpd_var_calculator_matches_exponential_limit_at_small_shapes(shape):
    reference = expon.isf(0.25, loc=0.20, scale=0.03)
    assert gpd_var_calculator(0.20, 0.03, shape, 0.01, 10000, 400) == pytest.approx(
        reference
    )


@pytest.mark.parametrize("labelled", [False, True])
def test_gpd_risk_estimates_forwards_nondefault_scalar_tail_probability(labelled):
    returns = np.array(
        [0.01, -0.02, 0.03, -0.04, 0.02, -0.01, -0.03, 0.015, 0.005, -0.025]
    )
    if labelled:
        returns = pd.Series(returns)
    rare_tail = np.asarray(empyrical.gpd_risk_estimates(returns, var_p=0.01))
    common_tail = np.asarray(empyrical.gpd_risk_estimates(returns, var_p=0.05))
    assert rare_tail.shape == common_tail.shape == (5,)
    assert np.isfinite(rare_tail).all() and np.isfinite(common_tail).all()
    assert rare_tail[3] > common_tail[3]
    assert rare_tail[4] > common_tail[4]

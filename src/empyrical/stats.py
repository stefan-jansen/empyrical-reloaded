#
# Copyright 2016 Quantopian, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections import OrderedDict
from sys import float_info
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from numpy.typing import ArrayLike

from .periods import (
    ANNUALIZATION_FACTORS,
    APPROX_BDAYS_PER_YEAR,
    DAILY,
    MONTHLY,
    QUARTERLY,
    WEEKLY,
    YEARLY,
)
from .utils import (
    _adjust_returns,
    _align_filter_inputs,
    _aligned_series,
    _create_binary_vectorized_roll_function,
    _create_unary_vectorized_roll_function,
    _paired_mask,
    down,
    nanmax,
    nanmean,
    nanmin,
    nanstd,
    roll,
    up,
)


def annualization_factor(period, annualization):
    """
    Return annualization factor from period entered or if a custom
    value is passed in.

    Parameters
    ----------
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.

    Returns
    -------
    annualization_factor : float
    """
    if annualization is None:
        try:
            factor = ANNUALIZATION_FACTORS[period]
        except KeyError:
            raise ValueError(
                "Period cannot be '{}'. "
                "Can be '{}'.".format(period, "', '".join(ANNUALIZATION_FACTORS.keys()))
            )
    else:
        factor = annualization
    return factor


def simple_returns(prices):
    """
    Compute simple returns from a timeseries of prices.

    Parameters
    ----------
    prices : pd.Series, pd.DataFrame or np.ndarray
        Prices of assets in wide-format, with assets as columns,
        and indexed by datetimes. Integer ndarray prices are supported;
        their differences are computed exactly before conversion to floating point.

    Returns
    -------
    returns : array-like
        Returns of assets in wide-format, with assets as columns,
        and index coerced to be tz-aware. For integer ndarray prices,
        the result is a floating-point array with one fewer row.
    """
    if isinstance(prices, (pd.DataFrame, pd.Series)):
        out = prices.pct_change().iloc[1:]
    else:
        # Assume np.ndarray
        if isinstance(prices, np.ndarray) and np.issubdtype(prices.dtype, np.integer):
            out = np.diff(prices.astype(object), axis=0).astype(np.float64)
        else:
            out = np.diff(prices, axis=0)

        # Silence divide error warnings
        with np.errstate(divide="ignore", invalid="ignore"):
            np.divide(out, prices[:-1], out=out)

    return out


def _compounding_inputs(returns):
    """Small returns can round away when adding one in their original dtype."""
    narrow = (np.float16, np.float32, pd.Float32Dtype())
    if isinstance(returns, pd.DataFrame):
        wide = any(dtype in narrow for dtype in returns.dtypes)
        if wide:
            # Promote by position so duplicate labels and other dtypes survive.
            def promote(column):
                if column.dtype == pd.Float32Dtype():
                    return column.astype("Float64")
                if column.dtype in narrow:
                    return column.astype(np.float64)
                return column

            returns = returns.apply(promote)
        return returns, wide
    return returns, getattr(returns, "dtype", None) in narrow


def cum_returns(returns, starting_value=0, out=None) -> ArrayLike:
    """
    Compute cumulative returns from simple returns.

    A missing return leaves cumulative wealth at its previous value.

    Parameters
    ----------
    returns : pd.Series, np.ndarray, or pd.DataFrame
        Returns of the strategy as a percentage, noncumulative.
         - Time series with decimal returns.
         - Example::

            2015-07-16   -0.012143
            2015-07-17    0.045350
            2015-07-20    0.030957
            2015-07-21    0.004902

         - Also accepts two dimensional data. In this case, each column is
           cumulated.

    starting_value : float, optional
       The starting returns.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    cumulative_returns : array-like
        Series of cumulative returns.
    """
    if len(returns) < 1:
        return returns.copy()

    nanmask = np.isnan(returns)
    if isinstance(nanmask, (pd.Series, pd.DataFrame)):
        # Treat pd.NA propagated by isnan as missing in a plain Boolean mask.
        nanmask = nanmask.to_numpy(dtype=bool, na_value=True)
    if np.any(nanmask):
        returns = returns.copy()
        returns[nanmask] = 0

    allocated_output = out is None
    if allocated_output:
        out = np.empty_like(returns)

    # For narrow inputs, round only when writing the final result.
    returns, wide = _compounding_inputs(returns)
    wealth = out
    if wide and out.dtype in (np.float16, np.float32):
        wealth = np.empty_like(out, dtype=np.float64)
    dtype = np.float64 if wide and not isinstance(returns, pd.DataFrame) else None
    np.add(returns, 1, out=wealth, dtype=dtype)
    wealth.cumprod(axis=0, out=wealth)

    if starting_value == 0:
        np.subtract(wealth, 1, out=out)
    else:
        np.multiply(wealth, starting_value, out=out)

    if allocated_output:
        if returns.ndim == 1 and isinstance(returns, pd.Series):
            out = pd.Series(out, index=returns.index)
        elif isinstance(returns, pd.DataFrame):
            out = pd.DataFrame(
                out,
                index=returns.index,
                columns=returns.columns,
            )

    return out


def cum_returns_final(returns, starting_value=0):
    """
    Compute total returns from simple returns.

    Missing observations leave terminal wealth unchanged.

    Parameters
    ----------
    returns : pd.DataFrame, pd.Series, or np.ndarray
       Noncumulative simple returns of one or more timeseries.
    starting_value : float, optional
       The starting returns.

    Returns
    -------
    total_returns : pd.Series, np.ndarray, or float
        If input is 1-dimensional (a Series or 1D numpy array), the result is a
        scalar.

        If input is 2-dimensional (a DataFrame or 2D numpy array), the result
        is a 1D array containing cumulative returns for each column of input.
    """
    if len(returns) == 0:
        return np.nan

    returns, wide = _compounding_inputs(returns)
    if isinstance(returns, pd.DataFrame):
        result = (returns + 1).prod()
    else:
        gross = np.add(returns, 1, dtype=np.float64) if wide else returns + 1
        if (
            isinstance(gross, pd.Series)
            and isinstance(gross.dtype, pd.api.extensions.ExtensionDtype)
            and gross.hasnans
        ):
            gross = gross.to_numpy(na_value=np.nan)
        result = np.nanprod(gross, axis=0)

    if starting_value == 0:
        result -= 1
    else:
        result *= starting_value

    return result


def aggregate_returns(returns, convert_to):
    """
    Aggregates returns by week, month, or year.

    Parameters
    ----------
    returns : pd.Series
       Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    convert_to : str
        Can be 'weekly', 'monthly', or 'yearly'.

    Returns
    -------
    aggregated_returns : pd.Series
        Weekly result keys are (ISO year, ISO week), including weeks that
        cross a calendar-year boundary.
    """

    def cumulate_returns(x):
        return cum_returns(x).iloc[-1]

    if convert_to == WEEKLY:
        # ISO week numbers restart at the calendar year boundary, so pair
        # them with the ISO year. Calendar year splits the week that
        # contains 1 January.
        grouping = [lambda x: x.isocalendar()[0], lambda x: x.isocalendar()[1]]
    elif convert_to == MONTHLY:
        grouping = [lambda x: x.year, lambda x: x.month]
    elif convert_to == QUARTERLY:
        grouping = [lambda x: x.year, lambda x: int(math.ceil(x.month / 3.0))]
    elif convert_to == YEARLY:
        grouping = [lambda x: x.year]
    else:
        raise ValueError(
            "convert_to must be {}, {} or {}".format(WEEKLY, MONTHLY, YEARLY)
        )

    return returns.groupby(grouping).apply(cumulate_returns)


def drawdown_series(returns, out=None):
    """
    Computes the series of drawdowns of a strategy.

    Parameters
    ----------
    returns : pd.Series, pd.DataFrame or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    out : array-like, optional
        Array with shape (len(returns) + 1,) + returns.shape[1:]. The first
        row stores the initial anchor; the returned series omits that row.
        If not passed, a new array will be created.

    Returns
    -------
    drawdown_series :  pd.Series, pd.DataFrame or np.ndarray

    Note
    -----
    See https://en.wikipedia.org/wiki/Drawdown_(economics) for more details.
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(
            (returns.shape[0] + 1,) + returns.shape[1:],
            dtype="float64",
        )

    returns_1d = returns.ndim == 1

    if len(returns) < 1:
        out[()] = np.nan
        if returns_1d:
            out = out.item()
        return out

    values = np.asanyarray(returns)
    if values.dtype == object and isinstance(returns, (pd.Series, pd.DataFrame)):
        # Preserve nullable pandas dtypes when conversion produces an object array.
        values = returns

    out[0] = start = 100
    cum_returns(values, starting_value=start, out=out[1:])

    max_return = np.fmax.accumulate(out, axis=0)

    np.divide((out - max_return), max_return, out=out)

    # out[0] is the starting point used to anchor the running peak. The
    # drawdown series itself has one value per return. Series and DataFrame
    # inputs already dropped that anchor; ndarray inputs returned it too.
    if returns.ndim == 1 and isinstance(returns, pd.Series):
        out = pd.Series(out[1:], index=returns.index)
    elif isinstance(returns, pd.DataFrame):
        out = pd.DataFrame(
            out[1:],
            index=returns.index,
            columns=returns.columns,
        )
    else:
        out = out[1:]

    return out


def max_drawdown(returns, out=None):
    """
    Determines the maximum drawdown of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    max_drawdown : float, np.array or pd.Series

    Note
    -----
    See https://en.wikipedia.org/wiki/Drawdown_(economics) for more details.
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    returns_1d = returns.ndim == 1

    if len(returns) < 1:
        out[()] = np.nan
        if returns_1d:
            out = out.item()
        return out

    nanmin(drawdown_series(returns), axis=0, out=out)
    if returns_1d:
        out = out.item()
    elif allocated_output and isinstance(returns, pd.DataFrame):
        out = pd.Series(out, index=returns.columns)

    return out


roll_max_drawdown = _create_unary_vectorized_roll_function(max_drawdown)


def annual_return(returns, period=DAILY, annualization=None):
    """
    Compute the compound annual growth rate of periodic returns.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Periodic returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.

    Returns
    -------
    annual_return : float
        Compound annual growth rate.

    Notes
    -----
    Each input row counts as one period, including rows with NaN returns.
    NaNs contribute no growth to the compounded ending value. The calculation
    uses the number of rows and the annualization factor to determine the
    elapsed years. It does not inspect timestamps or count dates absent
    from the input.

    Keep NaN rows for periods that should count toward the elapsed time.
    Drop rows that are not part of the measurement period, such as the
    first row from a price series' ``pct_change()`` when it only marks the
    starting price. Dropping a row shortens the annualization horizon.

    A nonempty series of only NaNs returns 0.0 by this convention. An
    empty series returns NaN.

    """

    if len(returns) < 1:
        return np.nan

    ann_factor = annualization_factor(period, annualization)
    num_years = len(returns) / ann_factor
    # Pass array to ensure index -1 looks up successfully.
    ending_value = cum_returns_final(returns, starting_value=1)

    return ending_value ** (1 / num_years) - 1


def cagr(returns, period=DAILY, annualization=None, out=None):
    """
    Compute compound annual growth rate, as in
    :func:`~empyrical.stats.annual_return`.

    NaN returns count as elapsed periods and contribute no growth.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Periodic returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
        - See full explanation in :func:`~empyrical.stats.annual_return`.
    out : np.ndarray, optional
        Output buffer for the calculated growth rates.

    Returns
    -------
    cagr : float
        The CAGR value.

    """
    result = annual_return(returns, period, annualization)
    if out is None:
        return result
    out[...] = result
    return out


_roll_cagr = _create_unary_vectorized_roll_function(cagr)


def roll_cagr(
    arr: ArrayLike, window: int, out: np.ndarray | None = None, **kwargs
) -> np.ndarray | pd.Series:
    """Compute CAGR over rolling windows of one return series.

    For multiple strategies, apply this function separately to each column.

    Parameters
    ----------
    arr : pd.Series or np.ndarray
        Periodic returns of one strategy, noncumulative.
    window : int
        Number of periods per rolling window.
    out : np.ndarray, optional
        Output buffer for the calculated growth rates.
    **kwargs
        Forwarded to :func:`cagr`, including period and annualization.

    Returns
    -------
    np.ndarray or pd.Series
        One CAGR per window, labeled by window-end dates for a Series input
        when no output buffer is supplied.
    """
    if len(arr) and np.ndim(arr) != 1:
        raise ValueError("roll_cagr requires one-dimensional returns")
    return _roll_cagr(arr, window, out=out, **kwargs)


def annual_volatility(returns, period=DAILY, alpha=2.0, annualization=None, out=None):
    """
    Determines the annual volatility of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Periodic returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    alpha : float, optional
        Scaling relation (Levy stability exponent).
    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    annual_volatility : float
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    returns_1d = returns.ndim == 1

    if len(returns) < 2:
        out[()] = np.nan
        if returns_1d:
            out = out.item()
        return out

    ann_factor = annualization_factor(period, annualization)
    nanstd(returns, ddof=1, axis=0, out=out)
    out = np.multiply(out, ann_factor ** (1.0 / alpha), out=out)
    if returns_1d:
        out = out.item()
    return out


roll_annual_volatility = _create_unary_vectorized_roll_function(
    annual_volatility,
)


def calmar_ratio(returns, period=DAILY, annualization=None):
    """
    Determines the Calmar ratio, or drawdown ratio, of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.


    Returns
    -------
    calmar_ratio : float
        Calmar ratio (drawdown ratio) as float. Returns np.nan if there is no
        calmar ratio.

    Note
    -----
    See https://en.wikipedia.org/wiki/Calmar_ratio for more details.
    """

    max_dd = max_drawdown(returns=returns)
    if max_dd < 0:
        temp = annual_return(
            returns=returns, period=period, annualization=annualization
        ) / abs(max_dd)
    else:
        return np.nan

    if np.isinf(temp):
        return np.nan

    return temp


def omega_ratio(
    returns,
    risk_free=0.0,
    required_return=0.0,
    annualization=APPROX_BDAYS_PER_YEAR,
):
    """Determines the Omega ratio of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    risk_free : int, float
        Constant risk-free return per observation, subtracted without
        annualization.
    required_return : float, optional
        Minimum acceptance return of the investor. Threshold over which to
        consider positive vs negative returns. It will be converted to a
        value appropriate for the period of the returns. E.g. An annual minimum
        acceptable return of 100 will translate to a minimum acceptable
        return of 0.018.
    annualization : int, optional
        Factor used to convert the required_return into a daily
        value. Enter 1 if no time period conversion is necessary.

    Returns
    -------
    omega_ratio : float
        Ratio of summed gains to summed shortfalls relative to the adjusted
        threshold. Returns positive infinity when upside is positive, downside
        is zero and all nonmissing adjusted returns are finite. Returns nan
        when both sums are zero or there are fewer than two input observations.
        Missing adjusted returns are omitted from both sums.

    .. versionchanged:: 0.7.2
       Positive finite upside without downside returns positive infinity
       instead of nan. Zero-upside/zero-downside inputs still return nan.

    Note
    -----
    See https://en.wikipedia.org/wiki/Omega_ratio for more details.

    """

    if len(returns) < 2:
        return np.nan

    if annualization == 1:
        return_threshold = required_return
    elif required_return <= -1:
        return np.nan
    else:
        return_threshold = (1 + required_return) ** (1.0 / annualization) - 1

    returns_less_thresh = returns - risk_free - return_threshold

    gains = returns_less_thresh[returns_less_thresh > 0.0]
    numer = sum(gains)
    denom = -1.0 * sum(returns_less_thresh[returns_less_thresh < 0.0])

    if denom > 0.0:
        return numer / denom
    elif numer > 0.0 and all(np.isfinite(gain) for gain in gains):
        return np.inf
    else:
        return np.nan


def _zero_dispersion_std(values, std):
    """Return ``std`` with 0 where every present value of a column is equal.

    The sample standard deviation of identical values is exactly zero, but
    the floating-point mean they are centred on can differ from them in the
    last bit, leaving a residue of about 1e-18. Dividing by that residue
    turns an infinite ratio into an arbitrary finite number near 1e15.
    Columns with fewer than two present values keep their undefined (NaN)
    deviation.
    """
    values = np.asanyarray(values)
    with np.errstate(invalid="ignore"):
        constant = (nanmax(values, axis=0) == nanmin(values, axis=0)) & np.isfinite(std)
    return np.where(constant, 0.0, std)


def sharpe_ratio(returns, risk_free=0, period=DAILY, annualization=None, out=None):
    """
    Determines the Sharpe ratio of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    risk_free : int, float
        Constant daily risk-free return throughout the period.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    sharpe_ratio : float
        nan if insufficient length of returns or if if adjusted returns are 0.

    Note
    -----
    See https://en.wikipedia.org/wiki/Sharpe_ratio for more details.

    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    return_1d = returns.ndim == 1

    if len(returns) < 2:
        out[()] = np.nan
        if return_1d:
            out = out.item()
        return out

    returns_risk_adj = np.asanyarray(_adjust_returns(returns, risk_free))
    ann_factor = annualization_factor(period, annualization)

    std = _zero_dispersion_std(
        returns_risk_adj, nanstd(returns_risk_adj, ddof=1, axis=0)
    )

    # Silence divide error warnings
    with np.errstate(divide="ignore", invalid="ignore"):
        np.multiply(
            np.divide(
                nanmean(returns_risk_adj, axis=0),
                std,
                out=out,
            ),
            np.sqrt(ann_factor),
            out=out,
        )

    if return_1d:
        out = out.item()

    return out


roll_sharpe_ratio = _create_unary_vectorized_roll_function(sharpe_ratio)


def _adjust_required_returns(returns, required_return):
    adjusted = _adjust_returns(returns, required_return)
    if isinstance(returns, pd.DataFrame) and isinstance(required_return, pd.Series):
        columns = returns.columns
        thresholds = required_return.index
        # Pandas may reorder columns during subtraction. Preserve the input
        # order when each strategy has exactly one matching threshold.
        if (
            not adjusted.columns.equals(columns)
            and columns.is_unique
            and thresholds.is_unique
            and adjusted.columns.is_unique
            and len(columns) == len(thresholds) == len(adjusted.columns)
            and columns.nlevels == thresholds.nlevels == adjusted.columns.nlevels
            and columns.isin(thresholds).all()
            and columns.isin(adjusted.columns).all()
        ):
            adjusted = adjusted.reindex(columns=columns)
    return np.asanyarray(adjusted)


def sortino_ratio(
    returns,
    required_return=0,
    period=DAILY,
    annualization=None,
    out=None,
    _downside_risk=None,
):
    """
    Determines the Sortino ratio of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray or pd.DataFrame
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    required_return: float / series
        minimum acceptable return
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
    _downside_risk : float, optional
        The downside risk of the given inputs, if known. Will be calculated if
        not provided.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    sortino_ratio : float or pd.Series

        depends on input type
        series ==> float
        DataFrame ==> pd.Series

    Note
    -----
    See `<https://www.sunrisecapital.com/wp-content/uploads/2014/06/Futures_
    Mag_Sortino_0213.pdf>`__ for more details.

    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    return_1d = returns.ndim == 1

    if len(returns) < 2:
        out[()] = np.nan
        if return_1d:
            out = out.item()
        return out

    adj_returns = _adjust_required_returns(returns, required_return)

    ann_factor = annualization_factor(period, annualization)

    average_annual_return = nanmean(adj_returns, axis=0) * ann_factor
    annualized_downside_risk = (
        _downside_risk
        if _downside_risk is not None
        else downside_risk(returns, required_return, period, annualization)
    )

    # Silence divide error warnings
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(average_annual_return, annualized_downside_risk, out=out)

    if return_1d:
        out = out.item()
    elif isinstance(returns, pd.DataFrame):
        out = pd.Series(out, index=returns.columns)

    return out


roll_sortino_ratio = _create_unary_vectorized_roll_function(sortino_ratio)


def downside_risk(
    returns, required_return=0, period=DAILY, annualization=None, out=None
):
    """
    Determines the downside deviation below a threshold

    Parameters
    ----------
    returns : pd.Series or np.ndarray or pd.DataFrame
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    required_return: float / series
        Minimum acceptable return. For Series returns, a Series threshold
        aligns by date. Dates missing from either series are omitted, as
        with other missing observations.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    downside_deviation : float or pd.Series
        depends on input type
        series ==> float
        DataFrame ==> pd.Series

    Note
    -----
    See `<https://www.sunrisecapital.com/wp-content/uploads/2014/06/Futures_
    Mag_Sortino_0213.pdf>`__ for more details, specifically why using the
    standard deviation of the negative returns is not correct.
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    returns_1d = returns.ndim == 1

    if len(returns) < 1:
        out[()] = np.nan
        if returns_1d:
            out = out.item()
        return out

    ann_factor = annualization_factor(period, annualization)

    if isinstance(returns, np.ndarray):
        required_return = np.asanyarray(required_return)

    # Align a required-return series to the returns index before converting
    # to an array. Converting first subtracts by position, so a differently
    # ordered index silently pairs the wrong days. Sortino's numerator
    # already aligns; the denominator has to use the same days.
    downside_diff = np.clip(
        _adjust_required_returns(returns, required_return),
        -np.inf,
        0,
    )

    np.square(downside_diff, out=downside_diff)
    nanmean(downside_diff, axis=0, out=out)
    np.sqrt(out, out=out)
    np.multiply(out, np.sqrt(ann_factor), out=out)

    if returns_1d:
        out = out.item()
    elif isinstance(returns, pd.DataFrame):
        out = pd.Series(out, index=returns.columns)
    return out


roll_downside_risk = _create_unary_vectorized_roll_function(downside_risk)


# Deprecated typo version
def roll_downsize_risk(*args, **kwargs):
    warnings.warn(
        "roll_downsize_risk is deprecated; use roll_downside_risk instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return roll_downside_risk(*args, **kwargs)


def excess_sharpe(returns, factor_returns, out=None):
    """
    Determines the Excess Sharpe of a strategy.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns: float / series
        Benchmark return to compare returns against.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    excess_sharpe : float

    Note
    -----
    The excess Sharpe is a simplified Information Ratio that uses
    tracking error rather than "active risk" as the denominator.
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:])

    returns_1d = returns.ndim == 1

    if len(returns) < 2:
        out[()] = np.nan
        if returns_1d:
            out = out.item()
        return out

    active_return = _adjust_returns(returns, factor_returns)
    tracking_error = _zero_dispersion_std(
        active_return, nanstd(active_return, ddof=1, axis=0)
    )

    # Leave an undefined (NaN) tracking error as NaN. Replacing it with 0
    # turns "not enough observations" into infinity.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.divide(
            nanmean(active_return, axis=0, out=out),
            tracking_error,
            out=out,
        )

    if returns_1d:
        out = out.item()
    return out


_roll_excess_sharpe_aligned = _create_binary_vectorized_roll_function(excess_sharpe)


def roll_excess_sharpe(
    lhs: pd.Series | np.ndarray,
    rhs: pd.Series | np.ndarray,
    window: int,
    out: np.ndarray | None = None,
    **kwargs,
) -> pd.Series | np.ndarray:
    """Compute excess Sharpe over rolling windows of paired returns.

    Parameters
    ----------
    lhs, rhs : pd.Series or np.ndarray
        Noncumulative strategy and benchmark returns, respectively.
    window : int
        Number of observed rows per window. If it exceeds the aligned input
        length, compute one result over all rows. There is no ``min_periods``
        parameter; fewer than two nonmissing pairs produce NaN.
    out : np.ndarray, optional
        Output buffer, returned unchanged by identity when supplied.
    **kwargs
        Forwarded to :func:`excess_sharpe`.

    Returns
    -------
    pd.Series or np.ndarray
        Mean active return divided by its sample standard deviation, without
        annualization. Without an output buffer, a Series lhs gives a Series
        indexed by each window's final row; otherwise return an ndarray.

    Notes
    -----
    Two Series are aligned on the union of their labels before forming windows,
    using the same pandas concatenation order as :func:`roll_alpha_beta`.
    Unmatched or missing observations occupy rows but are excluded from the
    active-return calculation. Identical duplicate indexes retain their paired
    observations; incompatible duplicate indexes follow pandas alignment errors.
    Ndarray inputs and mixed Series/ndarray inputs retain positional pairing.
    """
    if isinstance(lhs, pd.Series) and isinstance(rhs, pd.Series):
        lhs, rhs = _aligned_series(lhs, rhs)
    return _roll_excess_sharpe_aligned(lhs, rhs, window, out=out, **kwargs)


def alpha_beta(
    returns,
    factor_returns,
    risk_free=0.0,
    period=DAILY,
    annualization=None,
    out=None,
):
    """Calculates annualized alpha and beta.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series
         Daily noncumulative returns of the factor to which beta is
         computed. Usually a benchmark such as the market.
         - This is in the same style as returns.
    risk_free : int, float, optional
        Constant risk-free return throughout the period. For example, the
        interest rate on a three month us treasury bill.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    alpha : float
    beta : float
    """
    returns, factor_returns = _aligned_series(returns, factor_returns)

    return alpha_beta_aligned(
        returns,
        factor_returns,
        risk_free=risk_free,
        period=period,
        annualization=annualization,
        out=out,
    )


def roll_alpha_beta(returns, factor_returns, window=10, **kwargs):
    """
    Computes alpha and beta over a rolling window.

    Parameters
    ----------
    lhs : array-like
        The first array to pass to the rolling alpha-beta.
    rhs : array-like
        The second array to pass to the rolling alpha-beta.
    window : int
        Size of the rolling window in terms of the periodicity of the data.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.
    **kwargs
        Forwarded to :func:`~empyrical.alpha_beta`.
    """
    returns, factor_returns = _aligned_series(returns, factor_returns)

    return roll_alpha_beta_aligned(returns, factor_returns, window=window, **kwargs)


def alpha_beta_aligned(
    returns,
    factor_returns,
    risk_free=0.0,
    period=DAILY,
    annualization=None,
    out=None,
):
    """Calculates annualized alpha and beta.

    If they are pd.Series, expects returns and factor_returns have already
    been aligned on their labels.  If np.ndarray, these arguments should have
    the same shape.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
         Daily noncumulative returns of the factor to which beta is
         computed. Usually a benchmark such as the market.
         - This is in the same style as returns.
    risk_free : int, float, optional
        Constant risk-free return throughout the period. For example, the
        interest rate on a three month us treasury bill.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    alpha : float
    beta : float
    """
    if out is None:
        out = np.empty(returns.shape[1:] + (2,), dtype="float64")

    b = beta_aligned(returns, factor_returns, risk_free, out=out[..., 1])
    alpha_aligned(
        returns,
        factor_returns,
        risk_free,
        period,
        annualization,
        out=out[..., 0],
        _beta=b,
    )

    return out


roll_alpha_beta_aligned = _create_binary_vectorized_roll_function(
    alpha_beta_aligned,
)


def alpha(
    returns,
    factor_returns,
    risk_free=0.0,
    period=DAILY,
    annualization=None,
    out=None,
    _beta=None,
):
    """Calculates annualized alpha.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series
        Daily noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    risk_free : int, float, optional
        Constant risk-free return throughout the period. For example, the
        interest rate on a three month us treasury bill.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
        - See full explanation in :func:`~empyrical.stats.annual_return`.
    _beta : float, optional
        The beta for the given inputs, if already known. Will be calculated
        internally if not provided.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    float
        Alpha.
    """
    if not (isinstance(returns, np.ndarray) and isinstance(factor_returns, np.ndarray)):
        returns, factor_returns = _aligned_series(returns, factor_returns)

    return alpha_aligned(
        returns,
        factor_returns,
        risk_free=risk_free,
        period=period,
        annualization=annualization,
        out=out,
        _beta=_beta,
    )


def roll_alpha(lhs, rhs, window=10, out=None, **kwargs):
    """
    Computes annualized alpha over a rolling window.

    Parameters
    ----------
    lhs : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    rhs : pd.Series or np.ndarray
        Daily noncumulative returns of the factor to which alpha is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    window : int, optional
        Size of the rolling window in terms of the periodicity of the data.
        Defaults to 10.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.
    **kwargs
        Forwarded to :func:`~empyrical.alpha`.

    Returns
    -------
    roll_alpha : pd.Series or np.ndarray
        Rolling annualized alpha.

    Notes
    -----
    Series are aligned on the union of their labels before windows are formed,
    using the same pandas concatenation order as :func:`roll_alpha_beta`.
    Each result is indexed by the final row of its aligned window. Unmatched
    labels remain missing and still occupy a row in the window.

    A window contains at most `window` aligned rows. If fewer rows exist, the
    entire aligned input forms one window. Estimates use paired non-missing
    observations and require at least two pairs with nonzero factor variance.
    There is no `min_periods` parameter. Identical duplicate indexes retain
    their row order. Other duplicate-label handling follows the installed
    pandas version, as in :func:`alpha_beta`; inputs that pandas cannot
    reindex raise ValueError.
    Same-length ndarray inputs retain positional pairing and ndarray output.
    """
    returns, factor_returns = _aligned_series(lhs, rhs)

    return roll_alpha_aligned(
        returns,
        factor_returns,
        window=window,
        out=out,
        **kwargs,
    )


def alpha_aligned(
    returns,
    factor_returns,
    risk_free=0.0,
    period=DAILY,
    annualization=None,
    out=None,
    _beta=None,
):
    """Calculates annualized alpha.

    If they are pd.Series, expects returns and factor_returns have already
    been aligned on their labels.  If np.ndarray, these arguments should have
    the same shape.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
        Daily noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    risk_free : int, float, optional
        Constant risk-free return throughout the period. For example, the
        interest rate on a three month us treasury bill.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Used to suppress default values available in `period` to convert
        returns into annual returns. Value should be the annual frequency of
        `returns`.
        - See full explanation in :func:`~empyrical.stats.annual_return`.
    _beta : float, optional
        The beta for the given inputs, if already known. Will be calculated
        internally if not provided.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    alpha : float
    """
    allocated_output = out is None
    if allocated_output:
        out = np.empty(returns.shape[1:], dtype="float64")

    if len(returns) < 2:
        out[()] = np.nan
        if returns.ndim == 1:
            out = out.item()
        return out

    ann_factor = annualization_factor(period, annualization)

    if _beta is None:
        _beta = beta_aligned(returns, factor_returns, risk_free)

    adj_returns = _adjust_returns(returns, risk_free)
    adj_factor_returns = _adjust_returns(factor_returns, risk_free)
    alpha_series = adj_returns - (_beta * adj_factor_returns)

    out = np.subtract(
        np.power(
            np.add(nanmean(alpha_series, axis=0, out=out), 1, out=out),
            ann_factor,
            out=out,
        ),
        1,
        out=out,
    )

    if allocated_output and isinstance(returns, pd.DataFrame):
        out = pd.Series(out, index=returns.columns)

    if returns.ndim == 1:
        out = out.item()

    return out


roll_alpha_aligned = _create_binary_vectorized_roll_function(alpha_aligned)


def beta(returns, factor_returns, risk_free=0.0, out=None):
    """Calculates beta.

    Parameters
    ----------
    returns : pd.Series
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series
         Daily noncumulative returns of the factor to which beta is
         computed. Usually a benchmark such as the market.
         - This is in the same style as returns.
    risk_free : int, float, optional
        Constant risk-free return throughout the period. For example, the
        interest rate on a three month us treasury bill.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    beta : float
    """
    if not (isinstance(returns, np.ndarray) and isinstance(factor_returns, np.ndarray)):
        returns, factor_returns = _aligned_series(returns, factor_returns)

    return beta_aligned(
        returns,
        factor_returns,
        risk_free=risk_free,
        out=out,
    )


def roll_beta(lhs, rhs, window=10, out=None, **kwargs):
    """
    Computes beta over a rolling window.

    Parameters
    ----------
    lhs : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    rhs : pd.Series or np.ndarray
        Daily noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    window : int, optional
        Size of the rolling window in terms of the periodicity of the data.
        Defaults to 10.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.
    **kwargs
        Forwarded to :func:`~empyrical.beta`.

    Returns
    -------
    roll_beta : pd.Series or np.ndarray
        Rolling beta.

    Notes
    -----
    Series are aligned on the union of their labels before windows are formed,
    using the same pandas concatenation order as :func:`roll_alpha_beta`.
    Each result is indexed by the final row of its aligned window. Unmatched
    labels remain missing and still occupy a row in the window.

    A window contains at most `window` aligned rows. If fewer rows exist, the
    entire aligned input forms one window. Estimates use paired non-missing
    observations and require at least two pairs with nonzero factor variance.
    There is no `min_periods` parameter. Identical duplicate indexes retain
    their row order. Other duplicate-label handling follows the installed
    pandas version, as in :func:`alpha_beta`; inputs that pandas cannot
    reindex raise ValueError.
    Same-length ndarray inputs retain positional pairing and ndarray output.
    """
    returns, factor_returns = _aligned_series(lhs, rhs)

    return roll_beta_aligned(
        returns,
        factor_returns,
        window=window,
        out=out,
        **kwargs,
    )


def beta_aligned(returns, factor_returns, risk_free=0.0, out=None):
    """Calculates beta.

    If they are pd.Series, expects returns and factor_returns have already
    been aligned on their labels.  If np.ndarray, these arguments should have
    the same shape.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
         Daily noncumulative returns of the factor to which beta is
         computed. Usually a benchmark such as the market.
         - This is in the same style as returns.
    risk_free : int, float, optional
        Constant risk-free return throughout the period. For example, the
        interest rate on a three month us treasury bill.
    out : array-like, optional
        Array to use as output buffer.
        If not passed, a new array will be created.

    Returns
    -------
    beta : float
        Beta.
    """
    # Cache these as locals since we're going to call them multiple times.
    nan = np.nan
    isnan = np.isnan

    returns_1d = returns.ndim == 1
    if returns_1d:
        returns = np.asanyarray(returns)[:, np.newaxis]

    if factor_returns.ndim == 1:
        factor_returns = np.asanyarray(factor_returns)[:, np.newaxis]

    N, M = returns.shape

    if out is None:
        out = np.full(M, nan)
    elif out.ndim == 0:
        out = out[np.newaxis]

    if len(returns) < 1 or len(factor_returns) < 2:
        out[()] = nan
        if returns_1d:
            out = out.item()
        return out

    # Copy N times as a column vector and fill with nans to have the same
    # missing value pattern as the dependent variable.
    #
    # PERF_TODO: We could probably avoid the space blowup by doing this in
    # Cython.

    # shape: (N, M)
    independent = np.where(
        isnan(returns),
        nan,
        factor_returns,
    )

    # Calculate beta as Cov(X, Y) / Cov(X, X).
    # https://en.wikipedia.org/wiki/Simple_linear_regression#Fitting_the_regression_line  # noqa
    #
    # NOTE: The usual formula for covariance is::
    #
    #    mean((X - mean(X)) * (Y - mean(Y)))
    #
    # However, we don't actually need to take the mean of both sides of the
    # product, because of the folllowing equivalence::
    #
    # Let X_res = (X - mean(X)).
    # We have:
    #
    #     mean(X_res * (Y - mean(Y))) = mean(X_res * (Y - mean(Y)))
    #                             (1) = mean((X_res * Y) - (X_res * mean(Y)))
    #                             (2) = mean(X_res * Y) - mean(X_res * mean(Y))
    #                             (3) = mean(X_res * Y) - mean(X_res) * mean(Y)
    #                             (4) = mean(X_res * Y) - 0 * mean(Y)
    #                             (5) = mean(X_res * Y)
    #
    #
    # The tricky step in the above derivation is step (4). We know that
    # mean(X_res) is zero because, for any X:
    #
    #     mean(X - mean(X)) = mean(X) - mean(X) = 0.
    #
    # The upshot of this is that we only have to center one of `independent`
    # and `dependent` when calculating covariances. Since we need the centered
    # `independent` to calculate its variance in the next step, we choose to
    # center `independent`.

    ind_residual = independent - nanmean(independent, axis=0)

    covariances = nanmean(ind_residual * returns, axis=0)

    # We end up with different variances in each column here because each
    # column may have a different subset of the data dropped due to missing
    # data in the corresponding dependent column.
    # shape: (M,)
    np.square(ind_residual, out=ind_residual)
    independent_variances = nanmean(ind_residual, axis=0)
    independent_variances[independent_variances < 1.0e-30] = np.nan

    np.divide(covariances, independent_variances, out=out)

    if returns_1d:
        out = out.item()

    return out


roll_beta_aligned = _create_binary_vectorized_roll_function(beta_aligned)


def stability_of_timeseries(returns):
    """Determines R-squared of a linear fit to the cumulative
    log returns. Computes an ordinary least squares linear fit,
    and returns R-squared.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.

    Returns
    -------
    float
        R-squared.

    """
    if len(returns) < 2:
        return np.nan

    returns = np.asanyarray(returns)
    returns = returns[~np.isnan(returns)]

    cum_log_returns = np.log1p(returns).cumsum()
    rhat = stats.linregress(np.arange(len(cum_log_returns)), cum_log_returns)[2]

    return rhat**2


def tail_ratio(returns):
    """Determines the ratio between the right (95%) and left tail (5%).

    For example, a ratio of 0.25 means that losses are four times
    as bad as profits.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
         - See full explanation in :func:`~empyrical.stats.cum_returns`.

    Returns
    -------
    tail_ratio : float
    """

    if len(returns) < 1:
        return np.nan

    returns = np.asanyarray(returns)
    # Be tolerant of nan's
    returns = returns[~np.isnan(returns)]
    if len(returns) < 1:
        return np.nan

    return np.abs(np.percentile(returns, 95)) / np.abs(np.percentile(returns, 5))


def capture(
    returns: pd.Series | pd.DataFrame | np.ndarray,
    factor_returns: pd.Series | pd.DataFrame | np.ndarray,
    period: str = DAILY,
    annualization: int | None = None,
) -> float | np.floating | pd.Series | np.ndarray:
    """Compute capture ratio.

    Parameters
    ----------
    returns : pd.Series, pd.DataFrame or np.ndarray
        Returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series, pd.DataFrame or np.ndarray
        Noncumulative returns of the benchmark.
    period : str, optional
        Periodicity used for annualization. Defaults to daily.
    annualization : int, optional
        Number of return periods per year. Overrides ``period``.

    Returns
    -------
    capture_ratio : float, pd.Series or np.ndarray

    Notes
    -----
    Two Series are aligned by index. For equal-length one-dimensional inputs
    after alignment, rows missing either return are excluded from both
    annualization horizons. Array and mixed inputs pair by position. No
    present pairs yield NaN. Multicolumn inputs and unequal-length positional
    inputs retain independent annualization of each stream.
    """
    if np.ndim(returns) == np.ndim(factor_returns) == 1:
        if (
            isinstance(returns, pd.Series)
            and isinstance(factor_returns, pd.Series)
            and not returns.index.equals(factor_returns.index)
        ):
            returns, factor_returns = _align_filter_inputs(returns, factor_returns)
        if len(returns) == len(factor_returns):
            paired = np.asarray(_paired_mask(returns, factor_returns))
            if not paired.all():
                returns = returns[paired]
                factor_returns = factor_returns[paired]
    return _capture_ratio(returns, factor_returns, period, annualization)


def _capture_ratio(returns, factor_returns, period=DAILY, annualization=None):
    return annual_return(
        returns, period=period, annualization=annualization
    ) / annual_return(factor_returns, period=period, annualization=annualization)


def beta_fragility_heuristic(returns, factor_returns):
    """Estimate fragility to drops in beta.

        Parameters
        ----------
        returns : pd.Series or np.ndarray
            Daily returns of the strategy, noncumulative.
            - See full explanation in :func:`~empyrical.stats.cum_returns`.
        factor_returns : pd.Series or np.ndarray
             Daily noncumulative returns of the factor to which beta is
             computed. Usually a benchmark such as the market.
             - This is in the same style as returns.

        Returns
        -------
        float, np.nan
            The beta fragility of the strategy.

        Note
        ----
        A negative return value indicates potential losses
        could follow volatility in beta.
        The magnitude of the negative value indicates the size of
        the potential loss.
        seealso::
        `A New Heuristic Measure of Fragility and
    Tail Risks: Application to Stress Testing`
            https://www.imf.org/external/pubs/ft/wp/2012/wp12216.pdf
            An IMF Working Paper describing the heuristic
    """
    if len(returns) < 3 or len(factor_returns) < 3:
        return np.nan

    return beta_fragility_heuristic_aligned(*_aligned_series(returns, factor_returns))


def beta_fragility_heuristic_aligned(returns, factor_returns):
    """Estimate fragility to drops in beta

        Parameters
        ----------
        returns : pd.Series or np.ndarray
            Daily returns of the strategy, noncumulative.
            - See full explanation in :func:`~empyrical.stats.cum_returns`.
        factor_returns : pd.Series or np.ndarray
             Daily noncumulative returns of the factor to which beta is
             computed. Usually a benchmark such as the market.
             - This is in the same style as returns.

        Returns
        -------
        float, np.nan
            The beta fragility of the strategy.

        Note
        ----
        If they are pd.Series, expects returns and factor_returns have already
        been aligned on their labels.  If np.ndarray, these arguments should
        have the same shape.
        seealso::
        `A New Heuristic Measure of Fragility and
    Tail Risks: Application to Stress Testing`
            https://www.imf.org/external/pubs/ft/wp/2012/wp12216.pdf
            An IMF Working Paper describing the heuristic
    """
    if len(returns) < 3 or len(factor_returns) < 3:
        return np.nan

    # combine returns and factor returns into pairs
    returns_series = pd.Series(returns)
    factor_returns_series = pd.Series(factor_returns)
    pairs = pd.concat([returns_series, factor_returns_series], axis=1)
    pairs.columns = ["returns", "factor_returns"]

    # exclude any rows where returns are nan
    pairs = pairs.dropna()
    if len(pairs) < 3:
        return np.nan
    # sort by beta
    pairs = pairs.sort_values(by="factor_returns")

    # find the three vectors, using median of 3
    start_index = 0
    mid_index = len(pairs) // 2
    end_index = len(pairs) - 1

    (start_returns, start_factor_returns) = pairs.iloc[start_index]
    (mid_returns, mid_factor_returns) = pairs.iloc[mid_index]
    (end_returns, end_factor_returns) = pairs.iloc[end_index]

    factor_returns_range = end_factor_returns - start_factor_returns
    start_returns_weight = 0.5
    end_returns_weight = 0.5

    # find weights for the start and end returns
    # using a convex combination
    if not factor_returns_range == 0:
        start_returns_weight = (
            end_factor_returns - mid_factor_returns
        ) / factor_returns_range
        end_returns_weight = (
            mid_factor_returns - start_factor_returns
        ) / factor_returns_range

    # calculate fragility heuristic
    heuristic = (
        (start_returns_weight * start_returns)
        + (end_returns_weight * end_returns)
        - mid_returns
    )

    return heuristic


def gpd_risk_estimates(returns, var_p=0.01):
    """Estimate VaR and ES using the Generalized Pareto Distribution (GPD)

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    var_p : float
        Upper-tail loss probability over all finite returns, including zero
        and positive returns.

    Returns
    -------
    estimates : numpy.ndarray or pandas.Series
        Values in order: threshold, scale_param, shape_param, var_estimate,
        es_estimate.

        * threshold - cutoff for selecting losses strictly above it
        * scale_param - scale of the fitted excesses above the threshold
        * shape_param - nonnegative shape of the fitted distribution
        * var_estimate - estimated loss at the requested tail probability
        * es_estimate - estimated mean loss in that tail.
          Positive infinity when the fitted shape is at least one, because
          the fitted tail has no finite mean.

    Notes
    -----
    Uses a threshold of 0.2 initially and halves it until a fitted tail covers
    the requested probability. Returns five zeros when no estimate is available.

    `An Application of Extreme Value Theory for Measuring Risk
    <https://link.springer.com/article/10.1007/s10614-006-9025-7>`_
    describes how to use the Generalized Pareto Distribution to estimate
    VaR and ES.
    """
    return gpd_risk_estimates_aligned(returns, var_p)


def gpd_risk_estimates_aligned(returns, var_p=0.01):
    """Estimate VaR and ES as in :func:`gpd_risk_estimates`."""
    result = np.zeros(5)
    returns_array = pd.Series(returns).to_numpy(dtype=float, na_value=np.nan)
    finite = returns_array[np.isfinite(returns_array)]
    total_n = len(finite)
    losses = -finite[finite < 0]
    if total_n >= 3 and 0 < var_p <= len(losses) / total_n:
        threshold = 0.2
        while threshold > 1e-9:
            excesses = losses[losses > threshold] - threshold
            if var_p <= len(excesses) / total_n:
                scale, shape = gpd_loglikelihood_minimizer_aligned(excesses)
                if scale > 0 and shape >= 0 and np.isfinite([scale, shape]).all():
                    var = gpd_var_calculator(
                        threshold, scale, shape, var_p, total_n, len(excesses)
                    )
                    es = gpd_es_calculator(var, threshold, scale, shape)
                    result = np.array([threshold, scale, shape, var, es])
                    break
            threshold /= 2
    if isinstance(returns, pd.Series):
        result = pd.Series(result)
    return result


def gpd_es_calculator(var_estimate, threshold, scale_param, shape_param):
    """Compute positive tail loss, which is infinite for shape at least one."""
    if shape_param >= 1:
        return np.inf
    # this formula is from Gilli and Kellezi pg. 8
    var_ratio = var_estimate / (1 - shape_param)
    param_ratio = (scale_param - (shape_param * threshold)) / (1 - shape_param)
    return var_ratio + param_ratio


def gpd_var_calculator(
    threshold, scale_param, shape_param, probability, total_n, exceedance_n
):
    """Compute the fitted tail quantile, with the exponential limit at shape zero."""
    if exceedance_n <= 0 or shape_param < 0:
        return 0
    log_probability = math.log(probability / (exceedance_n / total_n))
    if shape_param == 0:
        return threshold - scale_param * log_probability
    excess = math.expm1(-shape_param * log_probability) / shape_param
    return threshold + scale_param * excess


def gpd_loglikelihood_minimizer_aligned(price_data):
    result = [False, False]
    DEFAULT_SCALE_PARAM = 1
    DEFAULT_SHAPE_PARAM = 1
    if len(price_data) > 0:
        gpd_loglikelihood_lambda = gpd_loglikelihood_factory(price_data)
        optimization_results = optimize.minimize(
            gpd_loglikelihood_lambda,
            [DEFAULT_SCALE_PARAM, DEFAULT_SHAPE_PARAM],
            method="Nelder-Mead",
        )
        if optimization_results.success:
            result = optimization_results.x.tolist()
            exponential_scale = price_data.mean()
            if (
                exponential_scale > 0
                and -gpd_loglikelihood_scale_only(exponential_scale, price_data)
                <= optimization_results.fun
            ):
                result = [exponential_scale, 0.0]
    return result


def gpd_loglikelihood_factory(price_data):
    return lambda params: gpd_loglikelihood(params, price_data)


def gpd_loglikelihood(params, price_data):
    if params[1] != 0:
        return -gpd_loglikelihood_scale_and_shape(params[0], params[1], price_data)
    else:
        return -gpd_loglikelihood_scale_only(params[0], price_data)


def gpd_loglikelihood_scale_and_shape_factory(price_data):
    # minimize a function of two variables requires a list of params
    # we are expecting the lambda below to be called as follows:
    # parameters = [scale, shape]
    # the final outer negative is added because scipy only minimizes
    return lambda params: -gpd_loglikelihood_scale_and_shape(
        params[0], params[1], price_data
    )


def gpd_loglikelihood_scale_and_shape(scale, shape, price_data):
    n = len(price_data)
    result = -1 * float_info.max
    if scale != 0:
        param_factor = shape / scale
        if shape != 0 and param_factor >= 0 and scale >= 0:
            result = (-n * np.log(scale)) - (
                ((1 / shape) + 1) * np.log1p(shape / scale * price_data).sum()
            )
    return result


def gpd_loglikelihood_scale_only_factory(price_data):
    # the negative is added because scipy only minimizes
    return lambda scale: -gpd_loglikelihood_scale_only(scale, price_data)


def gpd_loglikelihood_scale_only(scale, price_data):
    n = len(price_data)
    data_sum = price_data.sum()
    result = -1 * float_info.max
    if scale > 0:
        result = (-n * np.log(scale)) - (data_sum / scale)
    return result


def up_capture(returns, factor_returns, **kwargs):
    """
    Compute the capture ratio for periods when the benchmark return is positive

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Number of return periods per year. Overrides ``period``.

    Returns
    -------
    up_capture : float

    Note
    ----
    See http://www.investopedia.com/terms/u/up-market-capture-ratio.asp for
    more information.
    """
    return up(returns, factor_returns, function=_capture_ratio, **kwargs)


def down_capture(returns, factor_returns, **kwargs):
    """
    Compute the capture ratio for periods when the benchmark return is negative

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Number of return periods per year. Overrides ``period``.

    Returns
    -------
    down_capture : float

    Note
    ----
    See http://www.investopedia.com/terms/d/down-market-capture-ratio.asp for
    more information.
    """
    return down(returns, factor_returns, function=_capture_ratio, **kwargs)


def up_down_capture(returns, factor_returns, **kwargs):
    """
    Computes the ratio of up_capture to down_capture.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.
    period : str, optional
        Defines the periodicity of the 'returns' data for purposes of
        annualizing. Value ignored if `annualization` parameter is specified.
        Defaults are::

            'monthly':12
            'weekly': 52
            'daily': 252

    annualization : int, optional
        Number of return periods per year. Overrides ``period``.

    Returns
    -------
    up_down_capture : float
        the updown capture ratio
    """
    return up_capture(returns, factor_returns, **kwargs) / down_capture(
        returns, factor_returns, **kwargs
    )


def batting_average(returns, factor_returns):
    """
    Computes the batting average.

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.
    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.

    Returns
    -------
    batting_average : pd.Series
        batting average, up market, down market

    Note
    ----
    Observations with nonfinite active or benchmark returns are omitted.
    Series are aligned by date. An empty subset produces NaN.

    See https://www.investopedia.com/terms/b/batting-average.asp for
    more information.
    """
    results = OrderedDict(
        {
            "batting average": np.nan,
            "up market": np.nan,
            "down market": np.nan,
        }
    )
    active_return = _adjust_returns(returns, factor_returns)
    if isinstance(active_return, pd.Series) and isinstance(factor_returns, pd.Series):
        factor_returns = factor_returns.reindex(active_return.index)
    valid = np.isfinite(active_return) & np.isfinite(factor_returns)
    active_return = active_return[valid]
    factor_returns = factor_returns[valid]
    bt = active_return > 0
    up = active_return[factor_returns >= 0.0] > 0
    down = active_return[factor_returns < 0.0] > 0
    if len(bt) > 0:
        results["batting average"] = bt.mean()
    if len(up) > 0:
        results["up market"] = up.mean()
    if len(down) > 0:
        results["down market"] = down.mean()

    return pd.Series(results, index=results.keys())


def up_alpha_beta(returns, factor_returns, **kwargs):
    """
    Computes alpha and beta for periods when the benchmark return is positive.

    Parameters
    ----------
    see documentation for `alpha_beta`.

    Returns
    -------
    float
        Alpha.
    float
        Beta.
    """
    return up(returns, factor_returns, function=alpha_beta_aligned, **kwargs)


def down_alpha_beta(returns, factor_returns, **kwargs):
    """
    Computes alpha and beta for periods when the benchmark return is negative.

    Parameters
    ----------
    see documentation for `alpha_beta`.

    Returns
    -------
    alpha : float
    beta : float
    """
    return down(returns, factor_returns, function=alpha_beta_aligned, **kwargs)


def roll_up_capture(returns, factor_returns, window=10, **kwargs):
    """
    Computes the up capture measure over a rolling window.
    see documentation for :func:`~empyrical.stats.up_capture`.
    (pass all args, kwargs required)

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.

    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.

    window : int, required
        Size of the rolling window in terms of the periodicity of the data.
        - eg window = 60, periodicity=DAILY, represents a rolling 60 day window
    """
    returns, factor_returns = _aligned_series(returns, factor_returns)
    return roll(returns, factor_returns, window=window, function=up_capture, **kwargs)


def roll_down_capture(returns, factor_returns, window=10, **kwargs):
    """
    Computes the down capture measure over a rolling window.
    see documentation for :func:`~empyrical.stats.down_capture`.
    (pass all args, kwargs required)

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.

    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.

    window : int, required
        Size of the rolling window in terms of the periodicity of the data.
        - eg window = 60, periodicity=DAILY, represents a rolling 60 day window
    """
    returns, factor_returns = _aligned_series(returns, factor_returns)
    return roll(returns, factor_returns, window=window, function=down_capture, **kwargs)


def roll_up_down_capture(returns, factor_returns, window=10, **kwargs):
    """
    Computes the up/down capture measure over a rolling window.
    see documentation for :func:`~empyrical.stats.up_down_capture`.
    (pass all args, kwargs required)

    Parameters
    ----------
    returns : pd.Series or np.ndarray
        Daily returns of the strategy, noncumulative.
        - See full explanation in :func:`~empyrical.stats.cum_returns`.

    factor_returns : pd.Series or np.ndarray
        Noncumulative returns of the factor to which beta is
        computed. Usually a benchmark such as the market.
        - This is in the same style as returns.

    window : int, required
        Size of the rolling window in terms of the periodicity of the data.
        - eg window = 60, periodicity=DAILY, represents a rolling 60 day window
    """
    returns, factor_returns = _aligned_series(returns, factor_returns)
    return roll(
        returns,
        factor_returns,
        window=window,
        function=up_down_capture,
        **kwargs,
    )


def value_at_risk(returns, cutoff=0.05):
    """
    Value at risk (VaR) of a returns stream.

    Parameters
    ----------
    returns : pandas.Series or 1-D numpy.array
        Non-cumulative daily returns. NaNs are omitted, as in
        :func:`conditional_value_at_risk`. Missing values in pandas nullable
        Series are also omitted. The percentile uses NumPy's usual dtype rules.
    cutoff : float, optional
        Decimal representing the percentage cutoff for the bottom percentile of
        returns. Defaults to 0.05. For a nonempty sample, the cutoff must be in
        the interval [0, 1].

    Returns
    -------
    VaR : float
        The VaR value. NaN if ``returns`` is empty or all observations are
        missing.
    """
    if (
        isinstance(returns, pd.Series)
        and isinstance(returns.dtype, pd.api.extensions.ExtensionDtype)
        and returns.hasnans
    ):
        values = returns.to_numpy(na_value=np.nan)
    else:
        values = np.asarray(returns)
    if not values.size:
        return np.nan
    # NaNs compare unequal to themselves, including in numeric object arrays.
    observed = values[values == values]
    # Keep NumPy's cutoff validation for nonempty samples with no observations.
    return np.percentile(observed if observed.size else values, 100 * cutoff)


def conditional_value_at_risk(returns, cutoff=0.05):
    """
    Conditional value at risk (CVaR) of a returns stream.

    CVaR measures the expected single-day returns of an asset on that asset's
    worst performing days, where "worst-performing" is defined as falling below
    ``cutoff`` as a percentile of all daily returns.

    Parameters
    ----------
    returns : pandas.Series or 1-D numpy.array
        Non-cumulative daily returns. Missing observations (NaN and pandas
        nullable numeric missing values) are omitted before sizing the tail.
    cutoff : float, optional
        Decimal representing the percentage cutoff for the bottom percentile of
        returns. Defaults to 0.05. For a nonempty sample, the cutoff must be in
        the interval [0, 1], as in :func:`value_at_risk`.

    Returns
    -------
    CVaR : float
        The CVaR value. NaN if ``returns`` is empty or all observations are missing.
    """
    if isinstance(returns, pd.Series) and isinstance(
        returns.dtype, pd.api.extensions.ExtensionDtype
    ):
        values = returns.to_numpy(dtype=float, na_value=np.nan)
    else:
        values = np.asarray(returns, dtype=float)
    if len(values) == 0:
        return np.nan
    # Validate the cutoff for all nonempty samples, even if all values are missing.
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be in the interval [0, 1]")
    observed = values[~np.isnan(values)]
    if len(observed) == 0:
        return np.nan

    # PERF: Instead of using the 'value_at_risk' function to find the cutoff
    # value, which requires a call to numpy.percentile, determine the cutoff
    # index manually and partition out the lowest returns values. The value at
    # the cutoff index should be included in the partition.
    cutoff_index = int((len(observed) - 1) * cutoff)
    return np.mean(np.partition(observed, cutoff_index)[: cutoff_index + 1])


SIMPLE_STAT_FUNCS = [
    cum_returns_final,
    annual_return,
    annual_volatility,
    sharpe_ratio,
    calmar_ratio,
    stability_of_timeseries,
    max_drawdown,
    omega_ratio,
    sortino_ratio,
    stats.skew,
    stats.kurtosis,
    tail_ratio,
    cagr,
    value_at_risk,
    conditional_value_at_risk,
]

FACTOR_STAT_FUNCS = [
    excess_sharpe,
    alpha,
    beta,
    beta_fragility_heuristic,
    gpd_risk_estimates,
    capture,
    up_capture,
    down_capture,
]

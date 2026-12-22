import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from packaging.version import Version
from empyrical.perf_attrib import perf_attrib

TEST_DATA = Path(__file__).parent / "test_data"


@pytest.mark.filterwarnings("error:Sorting by default when concatenating")
class TestPerfAttrib:
    @pytest.mark.parametrize(
        "position_days", [(1, 2), (0, 1, 2), (1, 2, 3), (0, 1, 2, 3)]
    )
    def test_perf_attrib_ignores_positions_outside_report(self, position_days):
        """Holdings outside the report cannot affect exposure or tilt."""
        dates = pd.date_range("2025-01-06", periods=4, name="dt")
        index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "asset"])
        positions = pd.Series([0.75, 0.25] * 4, index=index)
        positions = positions.loc[dates[list(position_days)]].iloc[::-1]
        original_positions = positions.copy()
        original_names = list(positions.index.names)
        factor_loadings = pd.DataFrame({"value": [0.2, 0.6] * 4}, index=index)
        factor_returns = pd.DataFrame(
            {"value": [0.04, 0.02, -0.01, 0.015]}, index=dates
        )
        report_dates = dates[1:3]
        returns = pd.Series([0.02, -0.01], index=report_dates)

        exposures, attribution = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        # Both days have exposure 0.75 * 0.2 + 0.25 * 0.6 = 0.3.
        # Average exposure is also 0.3, so common returns equal tilt returns.
        expected_exposures = pd.DataFrame({"value": [0.3, 0.3]}, index=report_dates)
        expected_attribution = pd.DataFrame(
            {
                "value": [0.006, -0.003],
                "total_returns": [0.02, -0.01],
                "common_returns": [0.006, -0.003],
                "specific_returns": [0.014, -0.007],
                "tilt_returns": [0.006, -0.003],
                "timing_returns": [0.0, 0.0],
            },
            index=report_dates,
        )
        pd.testing.assert_frame_equal(exposures, expected_exposures)
        pd.testing.assert_frame_equal(attribution, expected_attribution)
        pd.testing.assert_series_equal(positions, original_positions)
        assert list(positions.index.names) == original_names

    def test_perf_attrib_report_bounds_preserve_in_period_asset_alignment(self):
        """Preserve a missing holding and the return frequency inside the bounds."""
        dates = pd.date_range("2025-01-06", periods=5, tz="UTC", name="dt")
        report_dates = dates[1:4:2]
        factor_dates = dates[[0, 1, 3, 4]]
        index = pd.MultiIndex.from_product(
            [factor_dates, ["A", "B"]], names=["dt", "ticker"]
        )
        positions = pd.Series([0.75, 0.25] * 2 + [1.0, 0.0, 0.75, 0.25], index=index)
        positions = positions.drop((report_dates[1], "B")).iloc[::-1]
        factor_loadings = pd.DataFrame(
            {"value": [0.2, 0.6] * 4, "momentum": [-0.1, 0.3] * 4}, index=index
        )
        factor_returns = pd.DataFrame(
            {"value": [0.04, 0.02, -0.01, 0.015], "momentum": [0.01, 0.05, 0.03, 0.01]},
            index=factor_dates,
        )
        returns = pd.Series([0.02, -0.01], index=report_dates)

        exposures, attribution = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        # The second report day holds only A. Mean exposures are 0.25 and -0.05.
        expected_exposures = pd.DataFrame(
            {"value": [0.3, 0.2], "momentum": [0.0, -0.1]}, index=report_dates
        )
        expected_attribution = pd.DataFrame(
            {
                "value": [0.006, -0.002],
                "momentum": [0.0, -0.003],
                "total_returns": [0.02, -0.01],
                "common_returns": [0.006, -0.005],
                "specific_returns": [0.014, -0.005],
                "tilt_returns": [0.0025, -0.004],
                "timing_returns": [0.0035, -0.001],
            },
            index=report_dates,
        )
        pd.testing.assert_frame_equal(exposures, expected_exposures)
        pd.testing.assert_frame_equal(attribution, expected_attribution)

    @pytest.mark.parametrize(
        "factor_order",
        [(0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 1, 4, 3, 0)],
        ids=["chronological", "reversed", "shuffled"],
    )
    def test_perf_attrib_factor_return_date_order(self, factor_order):
        """Factor row order must preserve the daily attribution and report bounds."""
        dates = pd.date_range("2025-01-06", periods=5, tz="UTC", name="dt")
        report_dates = dates[1:4]
        index = pd.MultiIndex.from_product(
            [report_dates, ["A"]], names=["dt", "ticker"]
        )
        positions = pd.Series([1.0, 1.0, 1.0], index=index)
        factor_loadings = pd.DataFrame({"market": [0.5, 1.0, 1.5]}, index=index)
        returns = pd.Series([0.03, -0.01, 0.01], index=report_dates)
        factor_returns = pd.DataFrame(
            {"market": [0.5, 0.04, -0.02, 0.01, -0.6]}, index=dates
        ).iloc[list(factor_order)]
        original_factor_returns = factor_returns.copy()

        exposures, attribution = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        # Unit holdings give the listed exposures. Their mean is 1.0, so tilt
        # equals each day's factor return and timing is common minus tilt.
        expected_exposures = pd.DataFrame(
            {"market": [0.5, 1.0, 1.5]}, index=report_dates
        )
        expected_attribution = pd.DataFrame(
            {
                "market": [0.02, -0.02, 0.015],
                "total_returns": [0.03, -0.01, 0.01],
                "common_returns": [0.02, -0.02, 0.015],
                "specific_returns": [0.01, 0.01, -0.005],
                "tilt_returns": [0.04, -0.02, 0.01],
                "timing_returns": [-0.02, 0.0, 0.005],
            },
            index=report_dates,
        )
        pd.testing.assert_frame_equal(exposures, expected_exposures)
        pd.testing.assert_frame_equal(attribution, expected_attribution)
        pd.testing.assert_frame_equal(factor_returns, original_factor_returns)

    def test_perf_attrib_factor_dates_with_sparse_portfolio_returns(self):
        """Keep an in-range factor-only date and the native output index metadata."""
        dates = pd.date_range("2025-01-06", periods=5, name="dt")
        report_dates = pd.DatetimeIndex(dates[[1, 3]].tolist(), name="dt")
        index = pd.MultiIndex.from_product(
            [report_dates, ["A"]], names=["dt", "ticker"]
        )
        returns = pd.Series([0.03, -0.01], index=report_dates)
        positions = pd.Series([1.0, 1.0], index=index)
        factor_loadings = pd.DataFrame({"market": [0.5, 1.0]}, index=index)
        factor_returns = pd.DataFrame(
            {"market": [0.9, 0.04, 0.06, -0.02, -0.9]}, index=dates
        ).iloc[[2, 1, 4, 3, 0]]

        exposures, attribution = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        # The intervening factor observation has no exposure or portfolio return.
        # Mean market exposure is 0.75, so the middle day's tilt is 0.045.
        expected_exposures = pd.DataFrame({"market": [0.5, 1.0]}, index=report_dates)
        expected_attribution = pd.DataFrame(
            {
                "market": [0.02, np.nan, -0.02],
                "total_returns": [0.03, np.nan, -0.01],
                "common_returns": [0.02, 0.0, -0.02],
                "specific_returns": [0.01, np.nan, 0.01],
                "tilt_returns": [0.03, 0.045, -0.015],
                "timing_returns": [-0.01, -0.045, -0.005],
            },
            index=pd.DatetimeIndex(dates[1:4].tolist(), name="dt"),
        )
        pd.testing.assert_frame_equal(exposures, expected_exposures)
        pd.testing.assert_frame_equal(attribution, expected_attribution)

    def test_perf_attrib_simple(self):
        start_date = "2017-01-01"
        periods = 2
        dts = pd.date_range(start_date, periods=periods, name="dt")

        tickers = ["stock1", "stock2"]
        styles = ["risk_factor1", "risk_factor2"]

        returns = pd.Series(data=[0.1, 0.1], index=dts)

        factor_returns = pd.DataFrame(
            columns=styles,
            index=dts,
            data={"risk_factor1": [0.1, 0.1], "risk_factor2": [0.1, 0.1]},
        )

        index = pd.MultiIndex.from_product([dts, tickers], names=["dt", "ticker"])

        positions = pd.Series(
            [
                0.2857142857142857,
                0.7142857142857143,
                0.2857142857142857,
                0.7142857142857143,
            ],
            index=index,
        )

        factor_loadings = pd.DataFrame(
            columns=styles,
            index=index,
            data={
                "risk_factor1": [0.25, 0.25, 0.25, 0.25],
                "risk_factor2": [0.25, 0.25, 0.25, 0.25],
            },
        )

        expected_perf_attrib_output = pd.DataFrame(
            index=dts,
            columns=[
                "risk_factor1",
                "risk_factor2",
                "total_returns",
                "common_returns",
                "specific_returns",
                "tilt_returns",
                "timing_returns",
            ],
            data={
                "risk_factor1": [0.025, 0.025],
                "risk_factor2": [0.025, 0.025],
                "common_returns": [0.05, 0.05],
                "specific_returns": [0.05, 0.05],
                "tilt_returns": [0.05, 0.05],
                "timing_returns": [0.0, 0.0],
                "total_returns": returns,
            },
        )

        expected_exposures_portfolio = pd.DataFrame(
            index=dts,
            columns=["risk_factor1", "risk_factor2"],
            data={"risk_factor1": [0.25, 0.25], "risk_factor2": [0.25, 0.25]},
        )

        exposures_portfolio, perf_attrib_output = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        pd.testing.assert_frame_equal(expected_perf_attrib_output, perf_attrib_output)

        pd.testing.assert_frame_equal(expected_exposures_portfolio, exposures_portfolio)

        # test long and short positions
        positions = pd.Series([0.5, -0.5, 0.5, -0.5], index=index)

        exposures_portfolio, perf_attrib_output = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        expected_perf_attrib_output = pd.DataFrame(
            index=dts,
            columns=[
                "risk_factor1",
                "risk_factor2",
                "total_returns",
                "common_returns",
                "specific_returns",
                "tilt_returns",
                "timing_returns",
            ],
            data={
                "risk_factor1": [0.0, 0.0],
                "risk_factor2": [0.0, 0.0],
                "common_returns": [0.0, 0.0],
                "specific_returns": [0.1, 0.1],
                "tilt_returns": [0.0, 0.0],
                "timing_returns": [0.0, 0.0],
                "total_returns": returns,
            },
        )

        expected_exposures_portfolio = pd.DataFrame(
            index=dts,
            columns=["risk_factor1", "risk_factor2"],
            data={"risk_factor1": [0.0, 0.0], "risk_factor2": [0.0, 0.0]},
        )

        pd.testing.assert_frame_equal(expected_perf_attrib_output, perf_attrib_output)

        pd.testing.assert_frame_equal(expected_exposures_portfolio, exposures_portfolio)

        # test long and short positions with tilt exposure
        positions = pd.Series([1.0, -0.5, 1.0, -0.5], index=index)

        exposures_portfolio, perf_attrib_output = perf_attrib(
            returns, positions, factor_returns, factor_loadings
        )

        expected_perf_attrib_output = pd.DataFrame(
            index=dts,
            columns=[
                "risk_factor1",
                "risk_factor2",
                "total_returns",
                "common_returns",
                "specific_returns",
                "tilt_returns",
                "timing_returns",
            ],
            data={
                "risk_factor1": [0.0125, 0.0125],
                "risk_factor2": [0.0125, 0.0125],
                "common_returns": [0.025, 0.025],
                "specific_returns": [0.075, 0.075],
                "tilt_returns": [0.025, 0.025],
                "timing_returns": [0.0, 0.0],
                "total_returns": returns,
            },
        )

        expected_exposures_portfolio = pd.DataFrame(
            index=dts,
            columns=["risk_factor1", "risk_factor2"],
            data={
                "risk_factor1": [0.125, 0.125],
                "risk_factor2": [0.125, 0.125],
            },
        )

        pd.testing.assert_frame_equal(expected_perf_attrib_output, perf_attrib_output)

        pd.testing.assert_frame_equal(expected_exposures_portfolio, exposures_portfolio)

    def test_perf_attrib_preserves_alignment_without_implicit_sorting(self):
        positions = pd.read_csv(
            TEST_DATA / "positions.csv",
            index_col=0,
            parse_dates=True,
        )

        positions.columns = [
            int(col) if col != "cash" else col for col in positions.columns
        ]

        positions = positions.divide(positions.sum(axis="columns"), axis="rows")
        positions = positions.drop("cash", axis="columns").stack()

        returns = pd.read_csv(
            TEST_DATA / "returns.csv",
            index_col=0,
            parse_dates=True,
            header=None,
        ).squeeze("columns")

        if Version(pd.__version__) >= Version("2.0.0"):
            factor_loadings = pd.read_csv(
                TEST_DATA / "factor_loadings.csv",
                index_col=[0, 1],
                parse_dates=True,
                date_format="%Y-%m-%d",
            )
        else:
            factor_loadings = pd.read_csv(
                TEST_DATA / "factor_loadings.csv",
                index_col=[0, 1],
                parse_dates=True,
            )

        factor_returns = pd.read_csv(
            TEST_DATA / "factor_returns.csv",
            index_col=0,
            parse_dates=True,
        )

        residuals = pd.read_csv(
            TEST_DATA / "residuals.csv",
            index_col=0,
            parse_dates=True,
        )

        residuals.columns = [int(col) for col in residuals.columns]

        intercepts = pd.read_csv(
            TEST_DATA / "intercepts.csv",
            index_col=0,
            header=None,
        ).squeeze("columns")

        risk_exposures_portfolio, perf_attrib_output = perf_attrib(
            returns,
            positions,
            factor_returns,
            factor_loadings,
        )

        specific_returns = perf_attrib_output["specific_returns"]
        common_returns = perf_attrib_output["common_returns"]
        combined_returns = specific_returns + common_returns

        # since all returns are factor returns, common returns should be
        # equivalent to total returns, and specific returns should be 0
        pd.testing.assert_series_equal(returns, common_returns, check_names=False)

        assert np.isclose(specific_returns, 0).all()

        # specific and common returns combined should equal total returns
        pd.testing.assert_series_equal(returns, combined_returns, check_names=False)

        # check that residuals + intercepts = specific returns
        assert np.isclose((residuals + intercepts), 0).all()

        # check that exposure * factor returns = common returns
        expected_common_returns = risk_exposures_portfolio.multiply(
            factor_returns, axis="rows"
        ).sum(axis="columns")

        pd.testing.assert_series_equal(
            expected_common_returns, common_returns, check_names=False
        )

        # since factor loadings are ones, portfolio risk exposures
        # should be ones
        pd.testing.assert_frame_equal(
            risk_exposures_portfolio,
            pd.DataFrame(
                np.ones_like(risk_exposures_portfolio),
                index=risk_exposures_portfolio.index,
                columns=risk_exposures_portfolio.columns,
            ),
        )

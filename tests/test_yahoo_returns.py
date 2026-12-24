import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from empyrical import utils


@pytest.mark.parametrize(
    "end, exclusive_end",
    [
        (pd.Timestamp("2024-01-05", tz="UTC"), "2024-01-06"),
        ("2024-01-06", "2024-01-07"),
        (None, "2024-01-06"),
    ],
    ids=["trading-day", "saturday", "default-business-day"],
)
def test_default_returns_func_includes_last_day(
    monkeypatch, tmp_path, end, exclusive_end
):
    """Explicit and default bounds retain the last available return for either symbol."""
    dates = pd.bdate_range("2024-01-02", periods=5, tz="UTC", name="Date")
    prices = pd.DataFrame(
        {"Adj Close": [100.0, 110.0, 99.0, 108.9, 120.0]}, index=dates
    )
    requests = []

    def download(symbol, start, end, **kwargs):
        assert kwargs["auto_adjust"] is False
        requests.append((symbol, start, end))
        # Model the provider's inclusive start and exclusive end.
        first = pd.to_datetime(start, utc=True)
        stop = pd.to_datetime(end, utc=True)
        return prices.loc[(dates >= first) & (dates < stop)].tz_localize(None)

    monkeypatch.setattr(utils, "yf", SimpleNamespace(download=download))
    monkeypatch.setattr(utils, "_1_bday_ago", lambda: pd.Timestamp("2024-01-05"))
    monkeypatch.setenv("EMPYRICAL_CACHE_DIR", str(tmp_path))
    for symbol in ("QQQ", "SPY", "SPY"):
        result = utils.default_returns_func(symbol, dates[0], end)
        expected = pd.Series([0.1, -0.1, 0.1], index=dates[1:4], name=symbol)
        pd.testing.assert_series_equal(result, expected, check_freq=False)
        assert (1 + result).prod() - 1 == pytest.approx(0.089)

    # The repeated SPY call should read the cache. Only QQQ needs the adapted bound.
    assert [request[0] for request in requests] == ["QQQ", "SPY"]
    assert requests[0][1] == dates[0]
    assert pd.Timestamp(requests[0][2]).date() == pd.Timestamp(exclusive_end).date()


def test_default_returns_func_caps_late_provider_rows(monkeypatch):
    """A late price cannot extend a report past the UTC date of its end timestamp."""
    dates = pd.date_range("2024-01-02", periods=5, name="Date")

    def download(symbol, start, end, **kwargs):
        # The provider may return an extra row despite the requested exclusive bound.
        return pd.DataFrame(
            {"Adj Close": [100.0, 110.0, 99.0, 108.9, 120.0]}, index=dates
        )

    monkeypatch.setattr(utils, "yf", SimpleNamespace(download=download))
    end = pd.Timestamp("2024-01-04 20:00", tz="America/New_York")
    result = utils.default_returns_func("QQQ", "2024-01-02", end)
    expected = pd.Series(
        [0.1, -0.1, 0.1], index=dates[1:4].tz_localize("UTC"), name="QQQ"
    )
    pd.testing.assert_series_equal(result, expected)


def test_yahoo_returns_request_adjusted_close_from_current_provider(monkeypatch):
    record = json.loads(
        (Path(__file__).parent / "test_data/yahoo-adjustment-provider.json").read_text()
    )

    def download(symbol, start, end, **kwargs):
        assert {"symbol": symbol, "start": start, "end": end} == record["request"]
        response = record["records"][
            "explicit" if kwargs.get("auto_adjust") is False else "default"
        ]
        return pd.DataFrame(
            response["data"],
            columns=pd.MultiIndex.from_tuples(
                [tuple(column) for column in response["columns"]],
                names=["Price", "Ticker"],
            ),
            index=pd.DatetimeIndex(response["index"], name="Date"),
        )

    monkeypatch.setattr(utils, "yf", SimpleNamespace(download=download))
    result = utils.get_symbol_returns_from_yahoo(
        "SPY", start="2024-01-02", end="2024-01-06"
    )
    assert result.columns.tolist() == ["SPY"]
    pd.testing.assert_index_equal(
        result.index,
        pd.date_range("2024-01-03", periods=3, tz="UTC", name="Date"),
        check_names=True,
    )
    np.testing.assert_allclose(
        result["SPY"].to_numpy(),
        [-0.008166490164911507, -0.0032212077747587145, 0.0013696300933097464],
        rtol=1e-12,
        atol=1e-15,
    )

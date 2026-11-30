import pandas as pd
import pytest

from src.ohlcv_resampler import audit_ohlcv_bars, export_ohlcv, resample_ticks_to_ohlcv
from src.tick_cleaner import load_and_clean_ticks


@pytest.fixture
def ticks():
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-01-01 00:00:45",
            "2024-01-01 00:00:05",
            "2024-01-01 00:03:15",
            "2024-01-01 00:05:00",
        ], utc=True),
        "bid": [12.0, 10.0, 8.0, 14.0],
        "ask": [14.0, 12.0, 10.0, 18.0],
        "volume": ["2", "1", "3", "4"],
    })


@pytest.mark.parametrize(
    "timeframe,price_source,expected",
    [
        ("m1", "mid", [(11, 13, 11, 13, 2, 3, 2), (9, 9, 9, 9, 1, 3, 2),
                       (16, 16, 16, 16, 1, 4, 4)]),
        ("M5", "bid", [(10, 12, 8, 8, 3, 6, 2), (14, 14, 14, 14, 1, 4, 4)]),
        ("H1", "ask", [(12, 18, 10, 18, 4, 10, 2.5)]),
    ],
)
def test_resampling_aggregations(ticks, timeframe, price_source, expected):
    bars = resample_ticks_to_ohlcv(ticks, timeframe, price_source)

    assert list(bars) == [
        "timestamp", "open", "high", "low", "close", "tick_count", "volume", "avg_spread"
    ]
    assert str(bars["timestamp"].dt.tz) == "UTC"
    assert list(bars.iloc[:, 1:].itertuples(index=False, name=None)) == expected
    expected_minutes = {"m1": [0, 3, 5], "M5": [0, 5], "H1": [0]}
    assert bars["timestamp"].dt.minute.tolist() == expected_minutes[timeframe]


@pytest.mark.parametrize("timeframe", ["M15", "M30", "h4", "D1"])
def test_additional_timeframes_accept_datetime_index(ticks, timeframe):
    bars = resample_ticks_to_ohlcv(ticks.set_index("timestamp"), timeframe)

    assert bars["timestamp"].tolist() == [pd.Timestamp("2024-01-01T00:00:00Z")]
    assert bars["tick_count"].tolist() == [4]


def test_invalid_timeframe_and_price_source(ticks):
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        resample_ticks_to_ohlcv(ticks, "M2")
    with pytest.raises(ValueError, match="Unsupported timeframe"):
        audit_ohlcv_bars(pd.DataFrame(), "M2")
    with pytest.raises(ValueError, match="Unsupported price_source"):
        resample_ticks_to_ohlcv(ticks, price_source="last")


def test_invalid_tick_input(ticks):
    naive = ticks.assign(timestamp=ticks["timestamp"].dt.tz_localize(None))
    non_utc = ticks.assign(timestamp=ticks["timestamp"].dt.tz_convert("UTC+02:00"))
    for frame in [ticks.drop(columns="timestamp"), naive, non_utc]:
        with pytest.raises(ValueError, match="UTC-aware"):
            resample_ticks_to_ohlcv(frame)
    for frame in [ticks.iloc[:0], ticks.drop(columns="ask")]:
        with pytest.raises(ValueError, match="rows and both bid and ask"):
            resample_ticks_to_ohlcv(frame)


def test_empty_bar_policy(ticks):
    dropped = resample_ticks_to_ohlcv(ticks, drop_empty_bars=True)
    kept = resample_ticks_to_ohlcv(ticks, drop_empty_bars=False)

    assert dropped["tick_count"].tolist() == [2, 1, 1]
    assert kept["tick_count"].tolist() == [2, 0, 0, 1, 0, 1]
    gap_bars = kept.loc[kept["tick_count"].eq(0)]
    assert gap_bars[["open", "high", "low", "close"]].values.tolist() == [
        [11, 13, 11, 13], [11, 13, 11, 13], [9, 9, 9, 9]
    ]
    assert gap_bars["volume"].eq(0).all()
    assert gap_bars["avg_spread"].isna().all()
    pd.testing.assert_frame_equal(kept.loc[kept["tick_count"].gt(0)].reset_index(drop=True), dropped)


def test_audit_valid_bars_and_anomalies(ticks):
    bars = resample_ticks_to_ohlcv(ticks, "M5")
    assert audit_ohlcv_bars(bars.iloc[::-1], "m5") == {
        "timeframe": "M5",
        "bar_count": 2,
        "start_time": "2024-01-01T00:00:00+00:00",
        "end_time": "2024-01-01T00:05:00+00:00",
        "total_ticks_represented": 4,
        "invalid_ohlc_count": 0,
        "zero_or_negative_price_count": 0,
        "avg_ticks_per_bar": 2.0,
        "avg_spread": 3.0,
    }

    bars.loc[0, "high"] = 8.0
    bars.loc[1, "low"] = 0.0
    report = audit_ohlcv_bars(bars.drop(columns="avg_spread"), "M5")
    assert report["invalid_ohlc_count"] == 1
    assert report["zero_or_negative_price_count"] == 1
    assert report["avg_spread"] is None


def test_audit_empty_bars():
    assert audit_ohlcv_bars(pd.DataFrame(), "m1") == {
        "timeframe": "M1",
        "bar_count": 0,
        "start_time": None,
        "end_time": None,
        "total_ticks_represented": 0,
        "invalid_ohlc_count": 0,
        "zero_or_negative_price_count": 0,
        "avg_ticks_per_bar": 0.0,
        "avg_spread": None,
    }


def test_cleaner_to_resampler_csv_export(tmp_path):
    source = tmp_path / "ticks.csv"
    source.write_text(
        "Timestamp,Bid,Ask,Volume\n"
        "2024-01-01T00:00:05Z,1,2,3\n"
        "2024-01-01T00:00:10Z,2,3,4\n",
        encoding="utf-8",
    )
    cleaned, _ = load_and_clean_ticks(source)
    bars = resample_ticks_to_ohlcv(cleaned)
    destination = tmp_path / "bars.csv"

    assert export_ohlcv(bars, destination) == str(destination)
    exported = pd.read_csv(destination)
    exported["timestamp"] = pd.to_datetime(exported["timestamp"], utc=True)
    pd.testing.assert_frame_equal(exported, bars, check_dtype=False)
    assert exported.loc[0, "volume"] == 7

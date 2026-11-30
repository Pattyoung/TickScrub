from zipfile import ZipFile

import pandas as pd
import pytest

from src.tick_cleaner import export_cleaned_ticks, load_and_clean_ticks


def write_ticks(tmp_path, content, filename="ticks.csv", encoding="utf-8"):
    path = tmp_path / filename
    path.write_text(content, encoding=encoding)
    return path


def test_dukascopy_epoch_milliseconds_and_reversed_prices(tmp_path):
    path = write_ticks(
        tmp_path,
        "timestamp,askPrice,bidPrice,askVolume,bidVolume\n"
        "1704067200123,1.25,1.125,7,5\n"
        "1704067200000,1.5,1.25,9,6\n",
    )

    cleaned, audit = load_and_clean_ticks(path)

    assert list(cleaned) == ["timestamp", "bid", "ask", "spread", "bid_volume", "ask_volume"]
    assert str(cleaned["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert cleaned["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01T00:00:00Z"),
        pd.Timestamp("2024-01-01T00:00:00.123Z"),
    ]
    assert cleaned["spread"].tolist() == [0.25, 0.125]
    assert cleaned["bid_volume"].astype(int).tolist() == [6, 5]
    assert audit["min_spread"] == 0.125
    assert audit["max_spread"] == 0.25
    assert audit["mean_spread"] == 0.1875


def test_exness_zip_uses_first_csv(tmp_path):
    path = tmp_path / "exness.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("README.txt", "Monthly export")
        archive.writestr(
            "exports/TICKS.CSV",
            "Exness,Symbol,Timestamp,Bid,Ask\nExness,EURUSD,2024-01-01T03:00:00+03:00,1,2\n",
        )
        archive.writestr("other.csv", "invalid")

    cleaned, audit = load_and_clean_ticks(path)

    assert cleaned.loc[0, "symbol"] == "EURUSD"
    assert audit["start_time"] == audit["end_time"] == pd.Timestamp("2024-01-01T00:00:00Z")
    assert audit["raw_rows"] == audit["clean_rows"] == 1


def test_split_date_and_time_with_semicolon_and_fractional_offset(tmp_path):
    path = write_ticks(
        tmp_path,
        "Date;Time; BID_PRICE ;Ask Price;Volume\n"
        "2024.01.02;01:02:03.456;1;2;10\n"
        "2024.01.02;02:02:03.456Z;2;3;11\n",
    )

    cleaned, _ = load_and_clean_ticks(path, timezone_offset_hours=2.5)

    assert cleaned["timestamp"].tolist() == [
        pd.Timestamp("2024-01-01T22:32:03.456Z"),
        pd.Timestamp("2024-01-02T02:02:03.456Z"),
    ]
    assert cleaned["volume"].astype(int).tolist() == [10, 11]


def test_metatrader_tab_export_with_utf16_and_angle_brackets(tmp_path):
    path = write_ticks(
        tmp_path,
        "<DATE>\t<TIME>\t<BID>\t<ASK>\t<VOLUME>\t<FLAGS>\n"
        "2024.01.02\t12:00:00.001\t1\t1\t10\t6\n",
        filename="mt5.tsv",
        encoding="utf-16",
    )

    cleaned, _ = load_and_clean_ticks(path)

    assert cleaned.loc[0, "timestamp"] == pd.Timestamp("2024-01-02T12:00:00.001Z")
    assert cleaned.loc[0, "spread"] == 0
    assert int(cleaned.loc[0, "flags"]) == 6


def test_tickstory_comma_export_with_split_date_and_time(tmp_path):
    path = write_ticks(
        tmp_path, 'Date,Time,Bid,Ask,Volume\n"01.02.2024","12:00:00.125",1,2,3\n'
    )

    cleaned, _ = load_and_clean_ticks(path)

    assert cleaned.loc[0, "timestamp"] == pd.Timestamp("2024-02-01T12:00:00.125Z")
    assert int(cleaned.loc[0, "volume"]) == 3


@pytest.mark.parametrize("epoch", ["1704067200", "1704067200000000"])
def test_epoch_units_and_explicit_columns(tmp_path, epoch):
    path = write_ticks(tmp_path, f"When,Buy,Sell\n{epoch},1,2\n")

    cleaned, _ = load_and_clean_ticks(path, "when", "buy", "sell", timezone_offset_hours=3)

    assert cleaned.loc[0, "timestamp"] == pd.Timestamp("2024-01-01T00:00:00Z")


def test_invalid_rows_and_duplicate_timestamp_keep_first_valid_quote(tmp_path):
    path = write_ticks(
        tmp_path,
        "time,bid,ask\n"
        "2024-01-02T00:00:01Z,2,3\n"
        "not-a-time,0,2\n"
        "2024-01-02T00:00:00Z,0,2\n"
        "2024-01-02T00:00:00Z,1,2\n"
        "2024-01-02T00:00:00Z,2,4\n"
        "2024-01-02T00:00:02Z,3,2\n"
        "2024-01-02T00:00:03Z,1,missing\n"
        "2024-01-02T00:00:04Z,1,inf\n",
    )

    cleaned, audit = load_and_clean_ticks(path)

    assert cleaned["bid"].tolist() == [1.0, 2.0]
    assert cleaned["ask"].tolist() == [2.0, 3.0]
    assert audit["raw_rows"] == 8
    assert audit["clean_rows"] == 2
    assert audit["dropped_invalid_rows"] == 5
    assert audit["dropped_duplicate_rows"] == 1


def test_midweek_gap_flagged_and_weekend_closure_excluded(tmp_path):
    wednesday = pd.Timestamp("2024-01-03T12:00:00Z")
    friday = pd.Timestamp("2024-01-05T21:00:00Z")
    sunday = pd.Timestamp("2024-01-07T21:00:00Z")
    times = list(pd.date_range(wednesday, friday, freq="5min"))
    times.remove(wednesday + pd.Timedelta(minutes=5))
    times.append(sunday)
    path = write_ticks(tmp_path, "datetime,bid,ask\n" + "".join(f"{tick},1,2\n" for tick in times))

    _, audit = load_and_clean_ticks(path)

    assert audit["unexpected_gaps_count"] == 1
    assert audit["largest_gaps"] == [{
        "start": wednesday,
        "end": wednesday + pd.Timedelta(minutes=10),
        "duration_seconds": 600,
    }]


def test_weekend_gap_with_missing_open_market_time(tmp_path):
    path = write_ticks(
        tmp_path, "time,bid,ask\n2024-01-05T20:57:00Z,1,2\n2024-01-07T21:03:00Z,1,2\n"
    )

    _, audit = load_and_clean_ticks(path)

    assert audit["unexpected_gaps_count"] == 1
    assert audit["largest_gaps"][0]["duration_seconds"] == 48 * 3600 + 360


def test_largest_gaps_are_sorted_and_limited_to_five(tmp_path):
    start = pd.Timestamp("2024-01-01T12:00:00Z")
    times = [start]
    for minutes in [6, 8, 7, 12, 9, 10]:
        times.append(times[-1] + pd.Timedelta(minutes=minutes))
    path = write_ticks(tmp_path, "timestamp,bid,ask\n" + "".join(f"{tick},1,2\n" for tick in times))

    _, audit = load_and_clean_ticks(path)

    assert audit["unexpected_gaps_count"] == 6
    assert [gap["duration_seconds"] for gap in audit["largest_gaps"]] == [720, 600, 540, 480, 420]


def test_no_valid_ticks(tmp_path):
    path = write_ticks(tmp_path, "time,bid,ask\nbad,1,2\n")

    cleaned, audit = load_and_clean_ticks(path)

    assert cleaned.empty
    assert str(cleaned["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert audit == {
        "raw_rows": 1, "clean_rows": 0, "dropped_invalid_rows": 1, "dropped_duplicate_rows": 0,
        "start_time": None, "end_time": None, "min_spread": None, "max_spread": None,
        "mean_spread": None, "unexpected_gaps_count": 0, "largest_gaps": [],
    }


def test_export_clean_csv_round_trip(tmp_path):
    source = write_ticks(tmp_path, "time,bid,ask,symbol\n2024-01-01T00:00:00Z,1,1.25,EURUSD\n")
    cleaned, _ = load_and_clean_ticks(source)
    destination = tmp_path / "cleaned.csv"

    assert export_cleaned_ticks(cleaned, str(destination)) == str(destination)
    exported = pd.read_csv(destination)
    assert list(exported) == ["timestamp", "bid", "ask", "spread", "symbol"]
    assert exported.loc[0, "spread"] == 0.25
    reloaded, _ = load_and_clean_ticks(destination)
    pd.testing.assert_frame_equal(reloaded, cleaned)

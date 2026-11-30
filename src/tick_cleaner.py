"""Import, clean, and audit tick exports."""

import csv
from datetime import timedelta, timezone
from io import TextIOWrapper
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd


_DELIMITERS = ",;\t"
_METADATA = ("symbol", "volume", "bid_volume", "ask_volume", "flags")
_SECOND_NS = 10**9
_WEEK_NS = 7 * 86400 * _SECOND_NS
_WEEKEND_NS = 2 * 86400 * _SECOND_NS
_FRIDAY_CLOSE_NS = pd.Timestamp("1970-01-02 21:00:00", tz="UTC").value


def _read_table(binary_file):
    bom = binary_file.read(2)
    binary_file.seek(0)
    encoding = "utf-16" if bom in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with TextIOWrapper(binary_file, encoding=encoding, newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=_DELIMITERS).delimiter
        except csv.Error:
            # A partial or irregular data record can defeat sniffing the full sample.
            header = next((line for line in sample.splitlines() if line.strip()), "")
            delimiter = max(
                _DELIMITERS,
                key=lambda candidate: len(next(csv.reader([header], delimiter=candidate))),
            )
        return pd.read_csv(stream, sep=delimiter, dtype=str)


def _read_ticks(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if not member.is_dir() and Path(member.filename).suffix.lower() == ".csv":
                    with archive.open(member) as stream:
                        return _read_table(stream)
        raise ValueError(f"No CSV file found in {path}")
    with path.open("rb") as stream:
        return _read_table(stream)


def _normalize_column(name):
    return re.sub(r"[\s_<>]+", "", name.casefold())


def _find_column(columns, explicit, *aliases):
    if explicit is not None:
        name = columns.get(_normalize_column(explicit))
        if name is None:
            raise ValueError(f"Column {explicit!r} was not found")
        return name
    return next((columns[alias] for alias in aliases if alias in columns), None)


def _parse_timestamps(values, offset_hours):
    values = values.str.strip()
    numeric = pd.to_numeric(values, errors="coerce")
    numeric_mask = np.isfinite(numeric)
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    if numeric_mask.any():
        epoch = numeric.loc[numeric_mask]
        magnitude = epoch.abs().median()
        unit = "us" if magnitude >= 1e14 else "ms" if magnitude >= 1e11 else "s"
        result.loc[numeric_mask] = pd.to_datetime(epoch, unit=unit, utc=True, errors="coerce")

    dates = values.loc[~numeric_mask].str.replace(
        r"^(\d{2})\.(\d{2})\.(\d{4})(?=\s|T|$)", r"\3-\2-\1", regex=True
    )
    if offset_hours:
        local_zone = timezone(timedelta(hours=offset_hours))

        def parse_local(value):
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.isna(parsed):
                return pd.NaT
            if parsed.tzinfo is None:
                parsed = parsed.tz_localize(local_zone)
            return parsed.tz_convert("UTC")

        dates = dates.map(parse_local)
    # In pandas versions supporting coarser datetime resolution, filter out
    # values outside the nanosecond range before assigning to the result.
    parsed = pd.to_datetime(dates, format="mixed", utc=True, errors="coerce")
    lower = pd.Timestamp.min.tz_localize("UTC")
    upper = pd.Timestamp.max.tz_localize("UTC")
    result.loc[parsed.index] = parsed.where(parsed.between(lower, upper))
    return result


def _closed_time(timestamp_ns):
    weeks, remainder = divmod(timestamp_ns - _FRIDAY_CLOSE_NS, _WEEK_NS)
    return weeks * _WEEKEND_NS + min(remainder, _WEEKEND_NS)


def _find_gaps(timestamps, threshold_seconds):
    gaps = []
    threshold_ns = threshold_seconds * _SECOND_NS
    for start, end in zip(timestamps.iloc[:-1], timestamps.iloc[1:]):
        start_ns, end_ns = start.value, end.value
        elapsed_ns = end_ns - start_ns
        if elapsed_ns <= threshold_ns:
            continue
        closed_ns = _closed_time(end_ns) - _closed_time(start_ns)
        if elapsed_ns - closed_ns > threshold_ns:
            gaps.append({
                "start": start,
                "end": end,
                "duration_seconds": elapsed_ns / _SECOND_NS,
            })
    gaps.sort(key=lambda gap: gap["duration_seconds"], reverse=True)
    return len(gaps), gaps[:5]


def load_and_clean_ticks(
    file_path: str,
    timestamp_col: str = None,
    bid_col: str = None,
    ask_col: str = None,
    timezone_offset_hours: float = 0.0,
    gap_threshold_seconds: int = 300,
) -> tuple[pd.DataFrame, dict]:
    """Clean one tick export and report rejected rows, spreads, and gaps.

    Naive timestamps use a fixed UTC offset. Gap detection subtracts weekend
    closure time before applying the threshold. Reported durations are elapsed
    seconds between the original tick timestamps.
    """
    raw = _read_ticks(Path(file_path))
    columns = {_normalize_column(name): name for name in raw.columns}
    bid = _find_column(columns, bid_col, "bid", "bidprice")
    ask = _find_column(columns, ask_col, "ask", "askprice")
    if bid is None or ask is None:
        raise ValueError("Tick data requires both bid and ask columns")

    timestamp = _find_column(
        columns, timestamp_col, "timestamp", "datetime", "gmttime", "utctime", "utc"
    )
    if timestamp is not None:
        values = raw[timestamp]
    elif "date" in columns and "time" in columns:
        values = raw[columns["date"]].str.strip() + " " + raw[columns["time"]].str.strip()
    elif "time" in columns:
        values = raw[columns["time"]]
    else:
        raise ValueError("Tick data requires a timestamp column or split date and time columns")

    cleaned = pd.DataFrame({
        "timestamp": _parse_timestamps(values, timezone_offset_hours),
        "bid": pd.to_numeric(raw[bid], errors="coerce").astype(float),
        "ask": pd.to_numeric(raw[ask], errors="coerce").astype(float),
    })
    valid = (
        cleaned["timestamp"].notna()
        & np.isfinite(cleaned["bid"])
        & np.isfinite(cleaned["ask"])
        & (cleaned["bid"] > 0)
        & (cleaned["ask"] >= cleaned["bid"])
    )
    cleaned = cleaned.loc[valid].sort_values("timestamp", kind="stable")
    valid_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates("timestamp", keep="first")
    cleaned["spread"] = cleaned["ask"] - cleaned["bid"]
    for field in _METADATA:
        source = columns.get(_normalize_column(field))
        if source is not None:
            cleaned[field] = raw.loc[cleaned.index, source]
    cleaned = cleaned.reset_index(drop=True)

    gap_count, largest_gaps = _find_gaps(cleaned["timestamp"], gap_threshold_seconds)
    spread = cleaned["spread"]
    audit = {
        "raw_rows": len(raw),
        "clean_rows": len(cleaned),
        "dropped_invalid_rows": len(raw) - valid_rows,
        "dropped_duplicate_rows": valid_rows - len(cleaned),
        "start_time": cleaned["timestamp"].iloc[0] if len(cleaned) else None,
        "end_time": cleaned["timestamp"].iloc[-1] if len(cleaned) else None,
        "min_spread": float(spread.min()) if len(cleaned) else None,
        "max_spread": float(spread.max()) if len(cleaned) else None,
        "mean_spread": float(spread.mean()) if len(cleaned) else None,
        "unexpected_gaps_count": gap_count,
        "largest_gaps": largest_gaps,
    }
    return cleaned, audit


def export_cleaned_ticks(df: pd.DataFrame, output_path: str) -> str:
    """Write cleaned ticks to CSV and return the destination path."""
    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Cleaned ticks can only be exported to CSV")
    df.to_csv(path, index=False)
    return str(output_path)

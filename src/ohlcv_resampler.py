"""Build and audit UTC OHLCV bars from cleaned ticks."""

from pathlib import Path

import pandas as pd


_TIMEFRAMES = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
}
_OHLC = ["open", "high", "low", "close"]


def _normalize_timeframe(timeframe: str) -> str:
    code = timeframe.strip().upper() if isinstance(timeframe, str) else None
    if code not in _TIMEFRAMES:
        supported = ", ".join(_TIMEFRAMES)
        raise ValueError(f"Unsupported timeframe {timeframe!r}. Choose from {supported}.")
    return code


def resample_ticks_to_ohlcv(
    df: pd.DataFrame,
    timeframe: str = "M1",
    price_source: str = "mid",
    drop_empty_bars: bool = True,
) -> pd.DataFrame:
    """Aggregate cleaned ticks into left-labeled UTC bars."""
    rule = _TIMEFRAMES[_normalize_timeframe(timeframe)]
    if price_source not in ("mid", "bid", "ask"):
        raise ValueError(f"Unsupported price_source {price_source!r}. Choose mid, bid, or ask.")
    if df.empty or not {"bid", "ask"}.issubset(df.columns):
        raise ValueError("Tick data must contain rows and both bid and ask columns.")

    timestamps = df["timestamp"] if "timestamp" in df.columns else df.index
    dtype = timestamps.dtype
    if (
        not isinstance(dtype, pd.DatetimeTZDtype)
        or str(dtype.tz) not in {"UTC", "Etc/UTC", "GMT", "Etc/GMT", "UTC+00:00"}
        or timestamps.isna().any()
    ):
        raise ValueError("Tick data requires a UTC-aware timestamp column or DatetimeIndex without NaT.")

    ticks = df.set_axis(pd.DatetimeIndex(timestamps, name="timestamp").tz_convert("UTC"))
    ticks = ticks.sort_index(kind="stable")
    prices = (ticks["bid"] + ticks["ask"]) / 2.0 if price_source == "mid" else ticks[price_source]
    spread = ticks["spread"] if "spread" in ticks.columns else ticks["ask"] - ticks["bid"]

    price_bars = prices.resample(rule, closed="left", label="left")
    bars = price_bars.ohlc()
    bars["tick_count"] = price_bars.size()
    if "volume" in ticks.columns:
        volume = pd.to_numeric(ticks["volume"], errors="coerce")
        bars["volume"] = volume.resample(rule, closed="left", label="left").sum()
    bars["avg_spread"] = spread.resample(rule, closed="left", label="left").mean()

    empty = bars["tick_count"].eq(0)
    if drop_empty_bars:
        bars = bars.loc[~empty]
    else:
        bars.loc[empty, _OHLC] = bars[_OHLC].ffill().loc[empty]
    return bars.reset_index()


def audit_ohlcv_bars(ohlcv_df: pd.DataFrame, timeframe: str) -> dict:
    """Summarize coverage, tick counts, and invalid price relationships."""
    code = _normalize_timeframe(timeframe)
    bar_count = len(ohlcv_df)
    report = {
        "timeframe": code,
        "bar_count": bar_count,
        "start_time": None,
        "end_time": None,
        "total_ticks_represented": 0,
        "invalid_ohlc_count": 0,
        "zero_or_negative_price_count": 0,
        "avg_ticks_per_bar": 0.0,
        "avg_spread": None,
    }
    if not bar_count:
        return report

    timestamps = pd.to_datetime(ohlcv_df["timestamp"], utc=True)
    high = ohlcv_df["high"]
    low = ohlcv_df["low"]
    endpoints = ohlcv_df[["open", "close"]]
    invalid = (high < endpoints.max(axis=1)) | (low > endpoints.min(axis=1)) | (high < low)
    total_ticks = int(ohlcv_df["tick_count"].sum())
    report.update(
        start_time=timestamps.min().isoformat(),
        end_time=timestamps.max().isoformat(),
        total_ticks_represented=total_ticks,
        invalid_ohlc_count=int(invalid.sum()),
        zero_or_negative_price_count=int(ohlcv_df[_OHLC].le(0).any(axis=1).sum()),
        avg_ticks_per_bar=total_ticks / bar_count,
    )
    if "avg_spread" in ohlcv_df:
        avg_spread = ohlcv_df["avg_spread"].mean()
        if pd.notna(avg_spread):
            report["avg_spread"] = float(avg_spread)
    return report


def export_ohlcv(ohlcv_df: pd.DataFrame, output_path: str) -> str:
    """Write OHLCV bars to CSV and return the destination path."""
    path = Path(output_path)
    if path.suffix.lower() != ".csv":
        raise ValueError("OHLCV bars can only be exported to CSV.")
    ohlcv_df.to_csv(path, index=False)
    return str(output_path)

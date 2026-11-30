"""Local FastAPI dashboard for TickScrub."""

from contextlib import contextmanager
from lzma import LZMAError
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from shutil import copyfileobj
import tempfile
from uuid import UUID, uuid4
from zipfile import BadZipFile
from zlib import error as ZlibError

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
import pandas as pd

from .backtest_parser import analyze_backtest_file
from .ohlcv_resampler import audit_ohlcv_bars, resample_ticks_to_ohlcv
from .tick_cleaner import export_cleaned_ticks, load_and_clean_ticks


app = FastAPI(title="TickScrub", version="0.4.0")
_INDEX = Path(__file__).with_name("templates") / "index.html"


@contextmanager
def _temporary_upload(upload: UploadFile):
    path = None
    try:
        suffix = Path(upload.filename or "").suffix.lower()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as destination:
            path = Path(destination.name)
            copyfileobj(upload.file, destination)
        yield path
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _download_path(download_id: str) -> Path:
    return Path(tempfile.gettempdir()) / f"tickscrub-{download_id}.csv"


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value) if isfinite(value) else None
    return value


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(_INDEX.read_text(encoding="utf-8"))


@app.post("/api/clean-ticks")
def clean_ticks(
    file: UploadFile = File(...),
    timezone_offset_hours: float = Form(0.0),
    gap_threshold_seconds: int = Form(300),
    timeframe: str = Form("M1"),
    price_source: str = Form("mid"),
    drop_empty_bars: bool = Form(True),
):
    try:
        if not -24 < timezone_offset_hours < 24:
            raise ValueError("Timezone offset must be between -24 and 24 hours, exclusive.")
        if gap_threshold_seconds < 0:
            raise ValueError("Gap threshold must be zero or greater.")
        with _temporary_upload(file) as path:
            try:
                ticks, tick_audit = load_and_clean_ticks(
                    path,
                    timezone_offset_hours=timezone_offset_hours,
                    gap_threshold_seconds=gap_threshold_seconds,
                )
            except (BadZipFile, RuntimeError, EOFError, OSError, LZMAError, ZlibError) as exc:
                if path.suffix != ".zip":
                    raise
                raise ValueError(f"Could not read the tick archive: {exc}") from exc
        if ticks.empty:
            raise ValueError("No valid ticks were found in the uploaded file.")
        bars = resample_ticks_to_ohlcv(ticks, timeframe, price_source, drop_empty_bars)
        ohlcv_audit = audit_ohlcv_bars(bars, timeframe)
        download_id = uuid4().hex
        download_path = _download_path(download_id)
        try:
            export_cleaned_ticks(ticks, download_path)
        except Exception:
            download_path.unlink(missing_ok=True)
            raise
    except pd.errors.EmptyDataError as exc:
        raise HTTPException(400, "The tick file is empty or has no readable columns.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    return _json_safe({
        "tick_audit": tick_audit,
        "ohlcv_audit": ohlcv_audit,
        "ohlcv_preview": bars.tail(100).to_dict("records"),
        "download_url": f"/api/download/{download_id}",
    })


@app.get("/api/download/{download_id}")
def download_ticks(download_id: str):
    try:
        valid = UUID(download_id).hex == download_id
    except ValueError:
        valid = False
    if not valid:
        raise HTTPException(404, "Cleaned CSV not found.")
    path = _download_path(download_id)
    if not path.is_file():
        raise HTTPException(404, "Cleaned CSV not found.")
    return FileResponse(path, media_type="text/csv", filename="tickscrub_cleaned_ticks.csv")


@app.post("/api/analyze-backtest")
def analyze_backtest(
    file: UploadFile = File(...),
    initial_balance: float = Form(10000.0),
    include_commission_and_swap: bool = Form(False),
):
    try:
        if not isfinite(initial_balance):
            raise ValueError("Initial balance must be a finite number.")
        with _temporary_upload(file) as path:
            summary = analyze_backtest_file(path, initial_balance, include_commission_and_swap)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _json_safe(summary)

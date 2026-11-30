import csv
from io import BytesIO, StringIO
import struct
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi.testclient import TestClient
import pytest

from src.app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("src.app.tempfile.tempdir", str(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_index_serves_dashboard(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "TickScrub" in response.text
    assert "Backtest Inspector" in response.text


def test_clean_ticks_and_download(client, tmp_path):
    source = b"Date;Time;Bid;Ask\n2024-01-01;02:00:05;1;2\n2024-01-01;02:12:00;2;3\n"
    response = client.post(
        "/api/clean-ticks",
        files={"file": ("quotes.csv", source, "text/csv")},
        data={
            "timezone_offset_hours": "2",
            "gap_threshold_seconds": "300",
            "timeframe": "M5",
            "price_source": "bid",
            "drop_empty_bars": "false",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["tick_audit"]["clean_rows"] == 2
    assert data["tick_audit"]["start_time"] == "2024-01-01T00:00:05+00:00"
    assert data["tick_audit"]["largest_gaps"][0]["end"] == "2024-01-01T00:12:00+00:00"
    assert data["ohlcv_audit"]["timeframe"] == "M5"
    assert data["ohlcv_audit"]["bar_count"] == 3
    bars = data["ohlcv_preview"]
    assert bars[0]["open"] == 1
    assert bars[1]["timestamp"] == "2024-01-01T00:05:00+00:00"
    assert bars[1]["tick_count"] == 0
    assert bars[1]["avg_spread"] is None

    download = client.get(data["download_url"])
    assert download.status_code == 200
    assert download.headers["content-type"].startswith("text/csv")
    assert 'filename="tickscrub_cleaned_ticks.csv"' in download.headers["content-disposition"]
    rows = list(csv.DictReader(StringIO(download.text)))
    assert len(rows) == 2
    assert list(rows[0]) == ["timestamp", "bid", "ask", "spread"]
    assert float(rows[1]["bid"]) == 2.0
    assert [path.name for path in tmp_path.iterdir()] == [
        "tickscrub-" + data["download_url"].rsplit("/", 1)[-1] + ".csv"
    ]


def test_clean_ticks_preview_is_limited_to_latest_100(client):
    rows = [f"{1704067200 + index * 60},1,2" for index in range(102)]
    content = ("time,bid,ask\n" + "\n".join(rows)).encode()
    response = client.post("/api/clean-ticks", files={"file": ("quotes.csv", content, "text/csv")})

    assert response.status_code == 200
    data = response.json()
    assert data["ohlcv_audit"]["bar_count"] == 102
    assert len(data["ohlcv_preview"]) == 100
    assert data["ohlcv_preview"][0]["timestamp"] == "2024-01-01T00:02:00+00:00"


def test_analyze_backtest_with_signed_costs(client, tmp_path):
    source = b"Exit Time,Profit,Commission,Side\n2024-01-01T00:00:00Z,25,-2,Buy\n"
    response = client.post(
        "/api/analyze-backtest",
        files={"file": ("trades.csv", source, "text/csv")},
        data={"initial_balance": "100", "include_commission_and_swap": "true"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["metrics"]["net_profit"] == 23.0
    assert result["metrics"]["final_balance"] == 123.0
    assert result["metrics"]["profit_factor"] is None
    assert result["trade_count"] == 1
    assert result["equity_curve"][0]["timestamp"] == "2024-01-01T00:00:00+00:00"
    assert result["side_breakdown"]["long"]["trade_count"] == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "endpoint,filename,content,detail",
    [
        ("clean-ticks", "ticks.csv", b"", "empty"),
        ("clean-ticks", "ticks.csv", b"time,bid,ask\nbad,1,2", "No valid ticks"),
        ("clean-ticks", "ticks.zip", b"invalid archive", "Could not read the tick archive"),
        ("analyze-backtest", "trades.html", b"<html></html>", "No readable trade rows"),
    ],
)
def test_malformed_upload_is_400_and_removed(client, tmp_path, endpoint, filename, content, detail):
    response = client.post(f"/api/{endpoint}", files={"file": (filename, content)})

    assert response.status_code == 400
    assert detail in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_corrupt_zip_member_is_400_and_removed(client, tmp_path):
    archive = BytesIO()
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
        zipped.writestr("quotes.csv", "time,bid,ask\n1704067200,1,2\n")
    content = bytearray(archive.getvalue())
    filename_size, extra_size = struct.unpack_from("<HH", content, 26)
    content[30 + filename_size + extra_size] = 7  # Reserved DEFLATE block type.

    response = client.post("/api/clean-ticks", files={"file": ("quotes.zip", bytes(content))})

    assert response.status_code == 400
    assert "Could not read the tick archive" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("download_id", ["not-a-uuid", "..%2Frequirements.txt", uuid4().hex])
def test_bad_or_missing_download_is_404(client, download_id):
    assert client.get(f"/api/download/{download_id}").status_code == 404

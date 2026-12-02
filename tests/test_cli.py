import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from src.cli import main


def test_clean_ticks_command_exports_ticks_and_bars(tmp_path, capsys):
    source = tmp_path / "quotes.csv"
    source.write_text(
        "Time,Bid,Ask\n"
        "2024-01-01 02:00:00,1,2\n"
        "2024-01-01 02:06:00,3,4\n",
        encoding="utf-8",
    )
    cleaned = tmp_path / "cleaned.csv"
    ohlcv = tmp_path / "bars.csv"

    assert main([
        "clean-ticks", str(source), "-o", str(cleaned), "--ohlcv-output", str(ohlcv),
        "--timeframe", "m5", "--price-source", "bid", "--timezone-offset", "2",
        "--gap-threshold", "60", "--json",
    ]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    summary = json.loads(captured.out)
    assert summary["tick_audit"]["clean_rows"] == 2
    assert summary["tick_audit"]["largest_gaps"][0]["start"] == "2024-01-01T00:00:00+00:00"
    assert summary["ohlcv_audit"]["timeframe"] == "M5"
    assert summary["ohlcv_audit"]["bar_count"] == 2
    assert summary["output"] == str(cleaned)
    assert summary["ohlcv_output"] == str(ohlcv)
    assert pd.read_csv(cleaned)["spread"].tolist() == [1.0, 1.0]
    assert pd.read_csv(ohlcv)["open"].tolist() == [1.0, 3.0]


def test_clean_ticks_command_without_outputs(tmp_path, capsys):
    source = tmp_path / "quotes.csv"
    source.write_text("Time,Bid,Ask\n1704067200,1,2\n", encoding="utf-8")

    assert main(["clean-ticks", str(source)]) == 0

    assert "Kept 1 of 1 ticks" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [source]


def test_analyze_backtest_module_json(tmp_path):
    source = tmp_path / "trades.csv"
    source.write_text("Profit,Commission,Side\n20,-2,Buy\n-5,-1,Sell\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "analyze-backtest", str(source),
         "--initial-balance", "100", "--include-costs", "--json"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )

    summary = json.loads(result.stdout)
    assert summary["trade_count"] == 2
    assert summary["metrics"]["net_profit"] == 12.0
    assert summary["metrics"]["final_balance"] == 112.0
    assert summary["equity_curve"][1]["drawdown"] == 6.0
    assert summary["side_breakdown"]["long"]["net_profit"] == 18.0


@pytest.mark.parametrize("command", ["clean-ticks", "analyze-backtest"])
def test_missing_input_returns_one(tmp_path, capsys, command):
    source = tmp_path / "missing.csv"

    assert main([command, str(source), "--json"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "TickScrub error:" in captured.err
    assert source.name in captured.err


def test_serve_passes_options_to_uvicorn(monkeypatch):
    calls = []

    def run(application, **options):
        calls.append((application, options))

    monkeypatch.setattr("src.cli.uvicorn.run", run)

    assert main(["serve"]) == 0
    assert main(["serve", "--host", "localhost", "--port", "9000"]) == 0
    assert calls == [
        ("src.app:app", {"host": "127.0.0.1", "port": 8000, "reload": False}),
        ("src.app:app", {"host": "localhost", "port": 9000, "reload": False}),
    ]

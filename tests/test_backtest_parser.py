import json
from math import sqrt

import pandas as pd
import pytest

from src.backtest_parser import analyze_backtest_file, compute_backtest_metrics, load_trade_log


@pytest.mark.parametrize("delimiter,extension", [(",", "csv"), (";", "csv"), ("\t", "tsv")])
def test_delimited_aliases_sorting_and_signed_costs(tmp_path, delimiter, extension):
    path = tmp_path / f"trades.{extension}"
    rows = [
        ["Net Profit", "Closed_AT", "Opened At", "Action", "Lots", "COMM", "RollOver"],
        ["25", "2024-04-02T12:00:00Z", "2024-04-02T10:00:00Z", " Buy ", "0.5", "-2", "-1"],
        ["-10", "2024-04-01T12:00:00Z", "2024-04-01T10:00:00Z", "SELL", "1", "-3", ""],
        ["5", "2024-04-01T14:00:00+02:00", "", "long", "2", "", "1"],
        ["invalid", "2024-04-01T00:00:00Z", "", "sell", "1", "", ""],
    ]
    path.write_text("\n".join(delimiter.join(row) for row in rows), encoding="utf-8")

    trades, audit = load_trade_log(path, 100)
    assert audit == {
        "raw_rows": 4,
        "trade_count": 3,
        "dropped_invalid_profit_rows": 1,
        "dropped_non_trade_rows": 0,
        "include_commission_and_swap": False,
    }
    assert trades["side"].tolist() == ["short", "long", "long"]
    assert trades["volume"].tolist() == [1.0, 2.0, 0.5]
    assert trades["raw_profit"].tolist() == trades["trade_pnl"].tolist() == [-10, 5, 25]
    assert trades["exit_time"].tolist() == list(pd.to_datetime(
        ["2024-04-01T12:00:00Z", "2024-04-01T12:00:00Z", "2024-04-02T12:00:00Z"]
    ))
    assert pd.isna(trades.loc[1, "entry_time"])
    assert trades["cumulative_pnl"].tolist() == [-10, -5, 20]
    assert trades["equity"].tolist() == [90, 95, 120]
    assert trades["peak_equity"].tolist() == [100, 100, 120]
    assert trades["drawdown"].tolist() == [10, 5, 0]
    assert trades["drawdown_pct"].tolist() == [10, 5, 0]

    adjusted, _ = load_trade_log(path, 100, include_commission_and_swap=True)
    assert adjusted["raw_profit"].tolist() == [-10, 5, 25]
    assert adjusted["net_trade_pnl"].tolist() == [-13, 6, 22]
    summary = analyze_backtest_file(path, 100, include_commission_and_swap=True)
    assert summary["metrics"]["final_balance"] == 115
    assert summary["trade_count"] == 3
    assert summary["side_breakdown"] == {
        "short": {"trade_count": 1, "net_profit": -13.0},
        "long": {"trade_count": 2, "net_profit": 28.0},
    }
    assert summary["equity_curve"][0] == {
        "trade_index": 1,
        "timestamp": "2024-04-01T12:00:00+00:00",
        "equity": 87.0,
        "drawdown": 13.0,
        "drawdown_pct": 13.0,
    }
    json.dumps(summary, allow_nan=False)


def test_html_deals_table_skips_non_trades_and_opening_deals(tmp_path):
    path = tmp_path / "report.htm"
    path.write_text("""
        <html><body><table>
        <tr><td colspan="5">Orders</td></tr>
        <tr><td>Time</td><td>Type</td><td>Direction</td><td>Volume</td><td>Status</td></tr>
        <tr><td>2024.05.01 09:00:00</td><td>buy</td><td>in</td><td>1</td><td>filled</td></tr>
        <tr><td colspan="5">Deals</td></tr>
        <tr><td>Time</td><td>Type</td><td>Direction</td><td>Volume</td><td>Profit</td></tr>
        <tr><td>2024.05.01 08:00:00</td><td>balance</td><td></td><td></td><td>10 000</td></tr>
        <tr><td>2024.05.01 09:00:00</td><td>buy</td><td>in</td><td>1</td><td>0</td></tr>
        <tr><td>2024.05.01 10:00:00</td><td>sell</td><td>out</td><td>1</td><td>1&nbsp;234.50</td></tr>
        <tr><td>2024.05.01 11:00:00</td><td>buy</td><td>out</td><td>1</td><td>−12.50</td></tr>
        <tr><td>Total</td><td></td><td></td><td></td><td>1222</td></tr>
        </table></body></html>
    """, encoding="utf-16")

    trades, audit = load_trade_log(path)
    assert trades["trade_pnl"].tolist() == [1234.5, -12.5]
    assert trades["side"].tolist() == ["short", "long"]
    assert trades.loc[0, "exit_time"] == pd.Timestamp("2024-05-01T10:00:00Z")
    assert audit["dropped_non_trade_rows"] == 2


def test_html_prefers_closed_positions_and_detects_repeated_time_headers(tmp_path):
    path = tmp_path / "report.html"
    path.write_text("""
        <table>
          <tr><th colspan="4">Deals</th></tr>
          <tr><th>Time</th><th>Type</th><th>Direction</th><th>Profit</th></tr>
          <tr><td>2024.05.01 10:00:00</td><td>sell</td><td>out</td><td>15</td></tr>
        </table>
        <table>
          <tr><th colspan="4">Positions</th></tr>
          <tr><th>Time</th><th>Type</th><th>Time</th><th>Profit</th></tr>
          <tr><td>2024.05.01 09:00:00</td><td>buy</td><td>2024.05.01 10:00:00</td><td>15</td></tr>
        </table>
    """, encoding="utf-8")

    trades, _ = load_trade_log(path)
    assert trades["side"].tolist() == ["long"]
    assert trades.loc[0, "entry_time"] == pd.Timestamp("2024-05-01T09:00:00Z")
    assert trades.loc[0, "exit_time"] == pd.Timestamp("2024-05-01T10:00:00Z")


def test_exact_metrics():
    trades = pd.DataFrame({"trade_pnl": [100, -20, -80, 40, 0]})
    metrics = compute_backtest_metrics(trades, 1000)

    assert metrics == pytest.approx({
        "initial_balance": 1000,
        "final_balance": 1040,
        "net_profit": 40,
        "gross_profit": 140,
        "gross_loss": 100,
        "total_trades": 5,
        "winning_trades": 2,
        "losing_trades": 2,
        "breakeven_trades": 1,
        "win_rate_pct": 40,
        "profit_factor": 1.4,
        "average_win": 70,
        "average_loss": 50,
        "payoff_ratio": 1.4,
        "expectancy": 8,
        "max_drawdown": 100,
        "max_drawdown_pct": 100 * 100 / 1100,
        "sharpe_ratio": 8 / sqrt(4520),
    })


@pytest.mark.parametrize(
    "filename,content,message",
    [
        ("empty.csv", "", "empty"),
        ("header.csv", "PnL,Time\n", "empty"),
        ("invalid.csv", "PnL,Time\ninvalid,2024-04-01\n", "no usable trade rows"),
        ("missing.csv", "Price,Time\n20,2024-04-01\n", "profit or PnL"),
        ("empty.html", "<table><tr><td>Summary</td><td>100</td></tr></table>", "No readable trade rows"),
    ],
)
def test_invalid_trade_logs(tmp_path, filename, content, message):
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_trade_log(path)


@pytest.mark.parametrize("pnl,profit_factor", [([], 0.0), ([25, 25], None), ([0, 0, 0], 0.0), ([10], None)])
def test_no_losses_and_safe_sharpe(pnl, profit_factor):
    metrics = compute_backtest_metrics(pd.DataFrame({"trade_pnl": pnl}), 100)

    assert metrics["gross_loss"] == metrics["max_drawdown"] == metrics["sharpe_ratio"] == 0.0
    assert metrics["profit_factor"] == profit_factor
    assert metrics["final_balance"] == 100 + sum(pnl)


def test_missing_exit_time_preserves_original_order(tmp_path):
    path = tmp_path / "trades.csv"
    path.write_text("PL\n-50\n30\n", encoding="utf-8")
    summary = analyze_backtest_file(path, 100)

    assert [row["timestamp"] for row in summary["equity_curve"]] == [None, None]
    assert [row["equity"] for row in summary["equity_curve"]] == [50, 80]
    assert summary["metrics"]["max_drawdown_pct"] == 50
    assert "side_breakdown" not in summary

"""Load trade logs and report per-trade equity and backtest statistics."""

from pathlib import Path
import re

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

from .tick_cleaner import _parse_timestamps, _read_table


_ALIASES = {
    "raw_profit": ("profit", "pnl", "netprofit", "realizedpnl", "pl"),
    "exit_time": ("exittime", "closetime", "closedat", "time", "timestamp"),
    "entry_time": ("entrytime", "opentime", "openedat"),
    "side": ("side", "type", "direction", "action"),
    "volume": ("volume", "lots", "lot", "size", "quantity"),
    "commission": ("commission", "comm"),
    "swap": ("swap", "rollover"),
}
_SECTIONS = {"trades": 3, "positions": 3, "closedtransactions": 3, "deals": 2, "orders": 1}
_SIDE_NAMES = {"buy": "long", "long": "long", "sell": "short", "short": "short"}
_NON_TRADES = {"balance", "credit", "deposit", "withdrawal", "total", "totals", "subtotal"}


def _normalize(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _find_fields(headers):
    positions = {}
    for index, name in enumerate(headers):
        positions.setdefault(_normalize(name), []).append(index)
    fields = {}
    for field, aliases in _ALIASES.items():
        for alias in aliases:
            if alias in positions:
                fields[field] = positions[alias][-1]
                break
    # Position reports can label both open and close timestamps "Time".
    if len(positions.get("time", [])) > 1:
        fields.setdefault("entry_time", positions["time"][0])
    return fields


def _read_html(path):
    content = path.read_bytes()
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        content = content.decode("utf-16")
    soup = BeautifulSoup(content, "html.parser")
    candidates = []
    for table in soup.find_all("table"):
        priority = 0
        headers = None
        records = []
        for row in table.find_all("tr"):
            if row.find_parent("table") is not table:
                continue
            cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"], recursive=False)]
            if len(cells) == 1:
                if headers is not None and records:
                    candidates.append((priority, pd.DataFrame(records, columns=headers)))
                priority = _SECTIONS.get(_normalize(cells[0]), 0)
                headers, records = None, []
            elif "raw_profit" in _find_fields(cells):
                if headers is not None and records:
                    candidates.append((priority, pd.DataFrame(records, columns=headers)))
                headers, records = cells, []
            elif headers is not None and len(cells) == len(headers):
                if _normalize(next((cell for cell in cells if cell), "")) not in _NON_TRADES:
                    records.append(cells)
        if headers is not None and records:
            candidates.append((priority, pd.DataFrame(records, columns=headers)))
    for _, candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        if _extract_trades(candidate)[0].shape[0]:
            return candidate
    raise ValueError("No readable trade rows found in the HTML Deals, Orders, or Trades tables.")


def _numeric(values):
    text = values.astype("string").str.replace(r"\s+", "", regex=True).str.replace("−", "-")
    numbers = pd.to_numeric(text, errors="coerce").astype(float)
    return numbers.where(np.isfinite(numbers))


def _extract_trades(raw):
    fields = _find_fields(raw.columns)
    if "raw_profit" not in fields:
        raise ValueError("Trade log requires a profit or PnL column.")
    trades = pd.DataFrame({field: raw.iloc[:, index] for field, index in fields.items()})
    for field in ("raw_profit", "volume", "commission", "swap"):
        if field in trades:
            trades[field] = _numeric(trades[field])
    eligible = trades["raw_profit"].notna()
    if "side" in trades:
        side = trades["side"].astype("string").str.strip().str.casefold()
        eligible &= ~side.isin(_NON_TRADES)
        trades["side"] = side.map(_SIDE_NAMES)
    # MT-style Deals reports use Direction for in/out and Type for buy/sell.
    headers = [_normalize(name) for name in raw.columns]
    if "direction" in headers and "type" in headers:
        direction = raw.iloc[:, headers.index("direction")].astype("string").str.strip().str.casefold()
        eligible &= ~direction.isin(("in", "entry"))
    return trades.loc[eligible].copy(), int(trades["raw_profit"].isna().sum())


def _equity_series(pnl, initial_balance):
    equity = initial_balance + pnl.cumsum()
    peak = equity.cummax().clip(lower=initial_balance)
    drawdown = peak - equity
    drawdown_pct = drawdown.div(peak.where(peak.gt(0))).mul(100).fillna(0.0)
    return equity, peak, drawdown, drawdown_pct


def load_trade_log(
    file_path: str,
    initial_balance: float = 10000.0,
    include_commission_and_swap: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Load closed trades and return them with import counts.

    Profit is used as supplied by default. Enable include_commission_and_swap
    only when profit excludes those charges. The option adds signed amounts
    as reported, so fees should be negative and rebates positive.
    Trades without a usable exit time follow dated trades in original order.
    """
    path = Path(file_path)
    try:
        if path.suffix.lower() in (".html", ".htm"):
            raw = _read_html(path)
        else:
            with path.open("rb") as stream:
                raw = _read_table(stream)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Trade log is empty.") from exc
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read trade log {path.name!r}: {exc}") from exc
    if raw.empty:
        raise ValueError("Trade log is empty.")

    trades, invalid_profit = _extract_trades(raw)
    if trades.empty:
        raise ValueError("Trade log contains no usable trade rows with numeric profit.")
    for field in ("entry_time", "exit_time"):
        if field in trades:
            trades[field] = _parse_timestamps(trades[field].astype(object), 0.0)
    if "exit_time" in trades:
        trades = trades.sort_values("exit_time", kind="stable")
    trades = trades.reset_index(drop=True)
    trades["net_trade_pnl"] = trades["raw_profit"]
    if include_commission_and_swap:
        for field in ("commission", "swap"):
            if field in trades:
                trades["net_trade_pnl"] += trades[field].fillna(0.0)
    trades["trade_pnl"] = trades["net_trade_pnl"]
    trades["cumulative_pnl"] = trades["trade_pnl"].cumsum()
    trades["equity"], trades["peak_equity"], trades["drawdown"], trades["drawdown_pct"] = (
        _equity_series(trades["trade_pnl"], initial_balance)
    )
    return trades, {
        "raw_rows": len(raw),
        "trade_count": len(trades),
        "dropped_invalid_profit_rows": invalid_profit,
        "dropped_non_trade_rows": len(raw) - len(trades) - invalid_profit,
        "include_commission_and_swap": include_commission_and_swap,
    }


def compute_backtest_metrics(trades_df: pd.DataFrame, initial_balance: float = 10000.0) -> dict:
    """Summarize trade PnL in row order.

    Loss and drawdown statistics are positive magnitudes. Sharpe is the mean
    per-trade PnL divided by its sample standard deviation, without annualization.
    """
    pnl = trades_df["trade_pnl"] if len(trades_df) else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    count = len(pnl)
    net_profit = float(pnl.sum())
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    average_win = gross_profit / len(wins) if len(wins) else 0.0
    average_loss = gross_loss / len(losses) if len(losses) else 0.0
    expectancy = net_profit / count if count else 0.0
    std = pnl.std(ddof=1) if count >= 2 else 0.0
    _, _, drawdown, drawdown_pct = _equity_series(pnl, initial_balance)
    return {
        "initial_balance": float(initial_balance),
        "final_balance": float(initial_balance + net_profit),
        "net_profit": net_profit,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "total_trades": count,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "breakeven_trades": int(pnl.eq(0).sum()),
        "win_rate_pct": 100.0 * len(wins) / count if count else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss else (None if gross_profit else 0.0),
        "average_win": average_win,
        "average_loss": average_loss,
        "payoff_ratio": average_win / average_loss if average_loss else (None if average_win else 0.0),
        "expectancy": expectancy,
        "max_drawdown": float(drawdown.max()) if count else 0.0,
        "max_drawdown_pct": float(drawdown_pct.max()) if count else 0.0,
        "sharpe_ratio": float(expectancy / std) if np.isfinite(std) and std > 0 else 0.0,
    }


def analyze_backtest_file(
    file_path: str, initial_balance: float = 10000.0, include_commission_and_swap: bool = False
) -> dict:
    """Return metrics and a JSON-ready equity curve for a trade log."""
    trades, _ = load_trade_log(file_path, initial_balance, include_commission_and_swap)
    equity_curve = []
    for index, trade in enumerate(trades.itertuples(index=False), start=1):
        timestamp = getattr(trade, "exit_time", pd.NaT)
        equity_curve.append({
            "trade_index": index,
            "timestamp": timestamp.isoformat() if pd.notna(timestamp) else None,
            "equity": float(trade.equity),
            "drawdown": float(trade.drawdown),
            "drawdown_pct": float(trade.drawdown_pct),
        })
    summary = {
        "metrics": compute_backtest_metrics(trades, initial_balance),
        "trade_count": len(trades),
        "equity_curve": equity_curve,
    }
    if "side" in trades:
        summary["side_breakdown"] = {
            side: {"trade_count": len(group), "net_profit": float(group["trade_pnl"].sum())}
            for side, group in trades.groupby("side")
        }
    return summary

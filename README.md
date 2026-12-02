# TickScrub

TickScrub is a local Python toolkit and web dashboard for cleaning financial tick data, resampling quotes into OHLCV bars, and analyzing backtest trade logs. The dashboard and CLI use the same parsers and audit functions.

## Supported inputs

- **Tick data** includes Exness, Dukascopy, MetaTrader 5, Tickstory, and generic comma-, tab-, or semicolon-delimited exports. A ZIP archive is supported when it contains a CSV. If it contains several, TickScrub reads the first CSV entry.
- **Backtests** include comma-, tab-, or semicolon-delimited trade logs and HTML (`.html` or `.htm`) reports with trade, deal, or order rows containing profit data.

TickScrub normalizes tick timestamps to UTC, removes invalid quotes and duplicate timestamps, and audits spreads and unexpected gaps. The standard weekend closure from Friday 21:00 UTC to Sunday 21:00 UTC is excluded when evaluating gap thresholds. Backtest analysis reports equity, drawdown, win rate, profit factor, and other trade metrics.

## Installation

Use Python 3.10 or newer. Run the following from the repository root in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
```

## Web dashboard

```sh
python -m uvicorn src.app:app
```

Open [TickScrub on localhost](http://127.0.0.1:8000/). The Tick Cleaner tab shows the gap audit and OHLCV preview and offers a cleaned CSV download. The Backtest Inspector shows performance metrics and the equity and drawdown chart. The chart loads Chart.js from jsDelivr.

## Command line

Clean a tick export and write both cleaned ticks and M5 bars.

```sh
python -m src.cli clean-ticks quotes.zip -o cleaned.csv --ohlcv-output bars.csv --timeframe M5 --price-source mid
```

Set `--timezone-offset` in hours for naive timestamps and `--gap-threshold` in seconds. The defaults are `0.0` and `300`. Bar timeframes are `M1`, `M5`, `M15`, `M30`, `H1`, `H4`, and `D1`. Bar prices use `mid` by default and can also use `bid` or `ask`. Omit both output paths to print the tick audit without creating CSVs.

Analyze a backtest and print JSON.

```sh
python -m src.cli analyze-backtest report.html --initial-balance 10000 --json
```

Profit is used as reported. Add `--include-costs` only when reported profit excludes commission and swap. The parser adds these amounts with their recorded signs. Both analysis commands accept `--json` for machine-readable output. Use `--help` on either command to see the available options.

Start the same web dashboard through the CLI.

```sh
python -m src.cli serve --host 127.0.0.1 --port 8000
```

## Tests

```sh
python -m pytest
```

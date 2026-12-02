"""Command-line tools for cleaning ticks, analyzing backtests, and serving the dashboard."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys
from zipfile import BadZipFile

import uvicorn

from .app import _json_safe
from .backtest_parser import analyze_backtest_file
from .ohlcv_resampler import audit_ohlcv_bars, export_ohlcv, resample_ticks_to_ohlcv
from .tick_cleaner import export_cleaned_ticks, load_and_clean_ticks


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="TickScrub command-line tools")
    commands = parser.add_subparsers(dest="command", required=True)

    clean = commands.add_parser("clean-ticks", help="Clean a tick export and optionally resample it")
    clean.add_argument("input_path", help="Path to a delimited tick file or ZIP archive")
    clean.add_argument("-o", "--output", help="Write cleaned ticks to this CSV path")
    clean.add_argument("--ohlcv-output", help="Write resampled bars to this CSV path")
    clean.add_argument("--timeframe", default="M1", help="Bar timeframe (default: %(default)s)")
    clean.add_argument("--price-source", default="mid", help="Bar price: mid, bid, or ask (default: %(default)s)")
    clean.add_argument("--timezone-offset", type=float, default=0.0, help="UTC offset of naive timestamps in hours (default: %(default)s)")
    clean.add_argument("--gap-threshold", type=int, default=300, help="Unexpected gap threshold in seconds (default: %(default)s)")
    clean.add_argument("--json", action="store_true", help="Print the summary as JSON")

    backtest = commands.add_parser("analyze-backtest", help="Summarize a trade log or HTML report")
    backtest.add_argument("input_path", help="Path to a delimited trade log or HTML report")
    backtest.add_argument("--initial-balance", type=float, default=10000.0, help="Starting equity (default: %(default)s)")
    backtest.add_argument("--include-costs", action="store_true", help="Add signed commission and swap when excluded from reported profit")
    backtest.add_argument("--json", action="store_true", help="Print the full analysis as JSON")

    serve = commands.add_parser("serve", help="Start the local web dashboard")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: %(default)s)")
    serve.add_argument("--port", type=int, default=8000, help="Listen port (default: %(default)s)")
    return parser


def _print_json(summary: dict) -> None:
    print(json.dumps(_json_safe(summary), allow_nan=False))


def _clean_ticks(args: argparse.Namespace) -> None:
    if not -24 < args.timezone_offset < 24:
        raise ValueError("Timezone offset must be between -24 and 24 hours, exclusive.")
    if args.gap_threshold < 0:
        raise ValueError("Gap threshold must be zero or greater.")
    if args.output and args.ohlcv_output and Path(args.output).resolve() == Path(args.ohlcv_output).resolve():
        raise ValueError("Cleaned ticks and OHLCV bars require separate output paths.")
    ticks, audit = load_and_clean_ticks(
        args.input_path,
        timezone_offset_hours=args.timezone_offset,
        gap_threshold_seconds=args.gap_threshold,
    )
    summary = {"tick_audit": audit}
    if args.ohlcv_output:
        bars = resample_ticks_to_ohlcv(ticks, args.timeframe, args.price_source)
        summary["ohlcv_audit"] = audit_ohlcv_bars(bars, args.timeframe)
        summary["ohlcv_output"] = export_ohlcv(bars, args.ohlcv_output)
    if args.output:
        summary["output"] = export_cleaned_ticks(ticks, args.output)

    if args.json:
        _print_json(summary)
        return

    print(f"Kept {audit['clean_rows']:,} of {audit['raw_rows']:,} ticks.")
    print(
        f"Dropped {audit['dropped_invalid_rows']:,} invalid rows and "
        f"{audit['dropped_duplicate_rows']:,} duplicates. "
        f"Found {audit['unexpected_gaps_count']:,} unexpected gaps."
    )
    if args.output:
        print(f"Cleaned ticks saved to {summary['output']}")
    if args.ohlcv_output:
        bar_audit = summary["ohlcv_audit"]
        print(f"Saved {bar_audit['bar_count']:,} {bar_audit['timeframe']} bars to {summary['ohlcv_output']}")


def _analyze_backtest(args: argparse.Namespace) -> None:
    if not isfinite(args.initial_balance):
        raise ValueError("Initial balance must be a finite number.")
    summary = analyze_backtest_file(
        args.input_path,
        initial_balance=args.initial_balance,
        include_commission_and_swap=args.include_costs,
    )
    if args.json:
        _print_json(summary)
        return

    metrics = summary["metrics"]
    print(f"Analyzed {summary['trade_count']:,} trades with a {metrics['win_rate_pct']:.2f}% win rate.")
    print(f"Net profit {metrics['net_profit']:,.2f} · Final balance {metrics['final_balance']:,.2f}")
    print(f"Maximum drawdown {metrics['max_drawdown']:,.2f} ({metrics['max_drawdown_pct']:.2f}%)")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "clean-ticks":
            _clean_ticks(args)
        elif args.command == "analyze-backtest":
            _analyze_backtest(args)
        else:
            uvicorn.run("src.app:app", host=args.host, port=args.port, reload=False)
    except (ValueError, OSError, BadZipFile) as exc:
        print(f"TickScrub error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

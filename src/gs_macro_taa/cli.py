"""Command-line interface for GS Macro Regime & TAA Dashboard."""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import socketserver
from pathlib import Path
from typing import List, Optional

from gs_macro_taa.config import DIST_DIR
from gs_macro_taa.dashboard import render_dashboard
from gs_macro_taa.data_loader import load_all_data
from gs_macro_taa.payload import build_dashboard_payload, save_payload
from gs_macro_taa.regime_engine import build_regime_model
from gs_macro_taa.taa_engine import run_taa_backtest

LOGGER = logging.getLogger("gs_macro_taa")


def _cmd_run(refresh: bool) -> int:
    bundle = load_all_data(refresh=refresh)
    regime_out = build_regime_model(bundle)
    taa_out = run_taa_backtest(bundle.etf_prices, regime_out)
    payload = build_dashboard_payload(bundle, regime_out, taa_out)
    p_path = save_payload(payload)
    h_path = render_dashboard(payload)

    cur = payload["current_regime"]
    m_taa = payload["taa"]["metrics"]["taa"]
    m_6040 = payload["taa"]["metrics"]["bench_60_40"]
    print(f"As-of Date : {payload['as_of_date']}")
    print(f"Regime     : {cur['name']} (Growth={cur['growth_impulse']:+.2f}s, Cond={cur['conditions_impulse']:+.2f}s, RAI={cur['rai_headline']:+.2f})")
    print(f"TAA Backtest: CAGR={m_taa.get('cagr_pct')}% | Sharpe={m_taa.get('sharpe')} | MaxDD={m_taa.get('max_dd_pct')}% | Turnover={m_taa.get('ann_turnover_pct')}%")
    print(f"60/40 Bench : CAGR={m_6040.get('cagr_pct')}% | Sharpe={m_6040.get('sharpe')} | MaxDD={m_6040.get('max_dd_pct')}%")
    print(f"Saved payload   -> {p_path}")
    print(f"Saved dashboard -> {h_path}")
    return 0


def _cmd_dashboard() -> int:
    p_path = DIST_DIR / "dashboard_payload.json"
    if not p_path.exists():
        raise FileNotFoundError(f"Payload not found at {p_path}. Run `gs-macro-taa run --refresh` first.")
    payload = json.loads(p_path.read_text(encoding="utf-8"))
    h_path = render_dashboard(payload)
    print(f"Rebuilt dashboard -> {h_path}")
    return 0


def _cmd_serve(port: int) -> int:
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(DIST_DIR), **kwargs)

    with socketserver.TCPServer(("0.0.0.0", port), Handler) as httpd:
        print(f"Serving GS Macro Regime & TAA Dashboard at http://localhost:{port}/")
        httpd.serve_forever()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="gs-macro-taa", description="GS Marquee Global Macro Regime & TAA CLI")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable INFO logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Fetch data (or use cache), run regime & TAA models, and build dashboard")
    p_run.add_argument("--refresh", action="store_true", help="Refresh all GS Marquee API & Yahoo Finance feeds live")

    sub.add_parser("dashboard", help="Rebuild HTML dashboard from cached dist/dashboard_payload.json")

    p_serve = sub.add_parser("serve", help="Serve dist/ locally")
    p_serve.add_argument("--port", type=int, default=8766)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "run":
        return _cmd_run(refresh=args.refresh)
    if args.command == "dashboard":
        return _cmd_dashboard()
    if args.command == "serve":
        return _cmd_serve(port=args.port)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

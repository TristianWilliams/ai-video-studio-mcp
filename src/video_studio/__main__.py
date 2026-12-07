"""Command line: run the MCP server (default), build/serve the dashboard, or print status."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(prog="video-studio-mcp", description="AI Video Studio MCP server")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="Run the MCP server over stdio (default)")
    d = sub.add_parser("dashboard", help="Write the dashboard HTML (and optionally serve it on localhost)")
    d.add_argument("--serve", action="store_true")
    d.add_argument("--port", type=int, default=8765)
    sub.add_parser("status", help="Print what is configured")
    args = ap.parse_args()
    if args.cmd == "dashboard":
        from .dashboard import serve, write_dashboard
        if args.serve:
            serve(args.port)
        else:
            print(write_dashboard())
    elif args.cmd == "status":
        from .server import studio_status
        print(json.dumps(studio_status(), indent=2))
    else:
        from .server import main as run
        run()


if __name__ == "__main__":
    main()

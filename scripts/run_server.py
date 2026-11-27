"""Serve the CUAD hybrid RAG API with uvicorn (plan section 14, spec section 9).

Runs ``src.api.main:create_app`` in uvicorn factory mode, so the app and its components are
built in the serving process at startup. Model weights load on the first /retrieve or /ask
request. Needs a running Qdrant with the index built by scripts/build_index.py; /ask also
needs DEEPSEEK_API_KEY in .env.

The API has no authentication and no rate limiting: keep the default loopback bind, or put
the server behind an authenticating reverse proxy. Binding another address prints a warning.

Usage: python scripts/run_server.py [--host 127.0.0.1] [--port 8000] [--reload]
"""
from __future__ import annotations

import argparse
import ipaddress
import os
import sys
from pathlib import Path

import uvicorn

# uvicorn puts app_dir on sys.path before importing APP (also in the --reload worker).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP = "src.api.main:create_app"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
EXPOSED_WARNING = ("WARNING: binding {host}: the API has no authentication or rate limiting. "
                   "Anyone who can reach it can read contract text via /retrieve and spend the "
                   "DeepSeek balance via /ask. Put it behind an authenticating reverse proxy.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=_port, default=8000, help="port (default: 8000)")
    parser.add_argument("--reload", action="store_true",
                        help="restart on code changes under src/ (development only)")
    return parser.parse_args(argv)


def _port(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"port must be in 1..65535, got {value}")
    return number


def is_loopback(host: str) -> bool:
    """True for ``localhost`` and loopback IP addresses (anything else may be reachable)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a hostname: cannot tell without resolving it
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not is_loopback(args.host):
        print(EXPOSED_WARNING.format(host=args.host), file=sys.stderr)
    uvicorn.run(APP, factory=True, host=args.host, port=args.port, reload=args.reload,
                reload_dirs=[str(PROJECT_ROOT / "src")] if args.reload else None,
                app_dir=str(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

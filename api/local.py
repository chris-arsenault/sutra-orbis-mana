"""Local HTTP server for exploring the Databricks-backed reader API + React frontend.

Serves `frontend/dist` and routes `/api/*` through the exact same `api.routes.dispatch`
used by the AWS Lambda handler. Hydrates `.local/reader-cache.duckdb` once via Unity Catalog
credential vending (zero Databricks compute cost).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

import duckdb

from .routes import dispatch
from .store import ROOT, ReaderStore


def make_handler(store: ReaderStore, dist_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, content: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            route = urlsplit(self.path)
            path = unquote(route.path)
            q = dict(parse_qsl(route.query))
            try:
                if path.startswith("/api/") or path == "/health":
                    payload = dispatch(store, path, q)
                    self._send(200, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")
                    return
                if path == "/config.js":
                    self._send(200, b"window.__APP_CONFIG__ = {};\n", "application/javascript; charset=utf-8")
                    return
                if path == "/source":
                    ed = store.query_one("SELECT url FROM silver_editions WHERE id = ?", [q.get("edition", "")])
                    if not ed:
                        raise KeyError("Unknown source edition")
                    self.send_response(302)
                    self.send_header("Location", ed["url"])
                    self.end_headers()
                    return
                root = dist_dir.resolve()
                target = (root / (path.lstrip("/") or "index.html")).resolve()
                if root not in target.parents or not target.is_file():
                    target = root / "index.html"
                if not target.is_file():
                    raise KeyError("Frontend build missing. Run `pnpm --dir frontend build`.")
                mime = mimetypes.guess_type(target)[0] or "application/octet-stream"
                self._send(200, target.read_bytes(), mime)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError as err:
                self._send(400, json.dumps({"error": str(err)}).encode("utf-8"), "application/json")
            except KeyError as err:
                self._send(404, json.dumps({"error": str(err).strip("'")}).encode("utf-8"), "application/json")
            except (duckdb.Error, OSError, RuntimeError, json.JSONDecodeError) as err:
                self._send(500, json.dumps({"error": str(err)}).encode("utf-8"), "application/json")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--dist", type=Path, default=ROOT / "frontend" / "dist")
    parser.add_argument("--offline", action="store_true", help="Read only from existing local cache DB.")
    args = parser.parse_args()

    store = ReaderStore.from_env()
    if args.offline:
        store.offline = True
    # Pre-warm catalog cache on startup so the first browser click is instant.
    store.db()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store, args.dist))
    print(f"Sutra Orbis Mana reader at http://{args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

"""AWS Lambda entry point for the Sutra Orbis Mana reader API behind the Ahara ALB."""

from __future__ import annotations

import json
import logging
import os
from typing import Any
from urllib.parse import unquote

from .routes import dispatch
from .store import ReaderStore

logger = logging.getLogger(__name__)
_STORE: ReaderStore | None = None
_STATUS_TEXT = {
    200: "200 OK",
    204: "204 No Content",
    302: "302 Found",
    400: "400 Bad Request",
    404: "404 Not Found",
    405: "405 Method Not Allowed",
    500: "500 Internal Server Error",
}


def _get_store() -> ReaderStore:
    global _STORE
    if _STORE is None:
        _STORE = ReaderStore.from_env()
    return _STORE


def _cors_headers() -> dict[str, str]:
    origin = os.environ.get("ALLOWED_ORIGIN", "*")
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Headers": "Authorization, Content-Type",
        "Access-Control-Allow-Methods": "GET, OPTIONS",
        "X-Content-Type-Options": "nosniff",
    }


def _response(status: int, payload: Any, *, cache_seconds: int = 0) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        **_cors_headers(),
    }
    if status == 200 and cache_seconds > 0:
        headers["Cache-Control"] = f"public, max-age={cache_seconds}"
    return {
        "statusCode": status,
        "statusDescription": _STATUS_TEXT.get(status, str(status)),
        "isBase64Encoded": False,
        "headers": headers,
        "body": json.dumps(payload, ensure_ascii=False, allow_nan=False),
    }


def lambda_handler(event: dict[str, Any], _context: Any = None, *, store: ReaderStore | None = None) -> dict[str, Any]:
    method = (event.get("httpMethod") or "GET").upper()
    if method == "OPTIONS":
        return {
            "statusCode": 204,
            "statusDescription": "204 No Content",
            "isBase64Encoded": False,
            "headers": _cors_headers(),
            "body": "",
        }
    if method not in ("GET", "HEAD"):
        return _response(405, {"error": f"Method not allowed: {method}"})

    path = unquote(event.get("path") or "/")
    raw_q = event.get("queryStringParameters") or {}
    q = {str(k): unquote(str(v)) for k, v in raw_q.items() if v is not None}

    active_store = store or _get_store()
    try:
        if path == "/source":
            ed = active_store.query_one(
                "SELECT url FROM silver_editions WHERE id = ?", [q.get("edition", "")]
            )
            if not ed or not ed.get("url"):
                return _response(404, {"error": "Unknown source edition"})
            return {
                "statusCode": 302,
                "statusDescription": "302 Found",
                "isBase64Encoded": False,
                "headers": {"Location": ed["url"], **_cors_headers()},
                "body": "",
            }
        payload = dispatch(active_store, path, q)
        cache_secs = 0 if path in ("/api/health", "/health", "/api/compare") else 300
        return _response(200, payload, cache_seconds=cache_secs)
    except ValueError as err:
        return _response(400, {"error": str(err)})
    except KeyError as err:
        return _response(404, {"error": str(err).strip("'")})
    except Exception as err:
        logger.exception("Reader API error on %s", path)
        return _response(500, {"error": f"{type(err).__name__}: {err}"})

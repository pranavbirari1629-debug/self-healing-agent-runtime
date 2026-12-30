"""Minimal standard-library HTTP API server for the optional SHAR dashboard."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import platform
import sys
from typing import Any, Optional
from urllib.parse import urlparse

import shar
from dashboard.backend.scenarios import UnknownScenarioError, list_scenarios, run_scenario
from dashboard.backend.serializer import serialize_scenario_run

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_REQUEST_BYTES = 64 * 1024  # 64 KB cap for small control payloads


def _build_health_payload() -> dict[str, Any]:
    """Builds runtime health metadata directly from the active SHAR environment."""
    return {
        "status": "ok",
        "runtime": "shar",
        "version": shar.__version__,
        "python_version": platform.python_version(),
        "mode": "offline_deterministic",
    }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler dispatching local dashboard API calls to SHAR."""

    server_version = f"SHAR-Dashboard-API/{shar.__version__}"

    def log_message(self, format: str, *args: Any) -> None:
        """Suppresses noisy default BaseHTTPRequestHandler stderr logging."""
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> tuple[Optional[dict[str, Any]], Optional[tuple[HTTPStatus, str, str]]]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Content-Length header and JSON body are required.",
            )
        try:
            content_length = int(raw_len)
        except ValueError:
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Invalid Content-Length header.",
            )

        if content_length <= 0:
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Request body cannot be empty.",
            )
        if content_length > MAX_REQUEST_BYTES:
            return None, (
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
                f"Request body exceeds maximum size of {MAX_REQUEST_BYTES} bytes.",
            )

        raw_bytes = self.rfile.read(content_length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Request body must be valid UTF-8 JSON.",
            )

        if not isinstance(parsed, dict):
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "JSON payload must be an object.",
            )
        return parsed, None

    def do_OPTIONS(self) -> None:
        self.send_response(int(HTTPStatus.NO_CONTENT))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, _build_health_payload())
            return
        if path == "/api/scenarios":
            self._send_json(
                HTTPStatus.OK,
                {
                    "scenarios": list_scenarios(),
                },
            )
            return
        if path == "/api/run":
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {
                    "error": "method_not_allowed",
                    "message": "Use POST /api/run to execute a scenario.",
                },
            )
            return
        self._send_json(
            HTTPStatus.NOT_FOUND,
            {
                "error": "not_found",
                "message": f"Endpoint '{path}' was not found.",
            },
        )

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path in ("/api/health", "/api/scenarios"):
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {
                    "error": "method_not_allowed",
                    "message": f"Use GET {path}.",
                },
            )
            return
        if path != "/api/run":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "error": "not_found",
                    "message": f"Endpoint '{path}' was not found.",
                },
            )
            return

        body, err = self._read_json_body()
        if err is not None:
            status, code, msg = err
            self._send_json(status, {"error": code, "message": msg})
            return

        assert body is not None
        unknown_keys = sorted(set(body.keys()) - {"scenario_id"})
        if unknown_keys:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "invalid_request",
                    "message": f"Unsupported field(s) in request: {unknown_keys}",
                },
            )
            return

        scenario_id = body.get("scenario_id")
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "invalid_request",
                    "message": "'scenario_id' must be a non-empty string.",
                },
            )
            return

        try:
            run_output = run_scenario(scenario_id.strip())
        except UnknownScenarioError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "error": "unknown_scenario",
                    "message": str(exc),
                    "available_scenarios": [s["scenario_id"] for s in list_scenarios()],
                },
            )
            return

        self._send_json(HTTPStatus.OK, serialize_scenario_run(run_output))


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Creates a ThreadingHTTPServer bound strictly to 127.0.0.1."""
    if host != "127.0.0.1":
        raise ValueError(f"Dashboard server must bind only to '127.0.0.1', got {host!r}")
    if not isinstance(port, int) or isinstance(port, bool) or port < 0 or port > 65535:
        raise ValueError(f"port must be an integer between 0 and 65535, got {port!r}")
    return ThreadingHTTPServer((host, port), DashboardRequestHandler)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for launching the local SHAR dashboard HTTP API."""
    parser = argparse.ArgumentParser(
        description="SHAR Phase 2 local HTTP API adapter (binds strictly to 127.0.0.1)."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Local TCP port to listen on (default: {DEFAULT_PORT}).",
    )
    args = parser.parse_args(argv)

    server = create_server(host=DEFAULT_HOST, port=args.port)
    bound_host, bound_port = server.server_address
    print(f"SHAR Dashboard API listening on http://{bound_host}:{bound_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SHAR Dashboard API...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

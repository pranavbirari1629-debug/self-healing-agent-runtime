"""Minimal standard-library HTTP API server for the optional SHAR dashboard."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import shar
from dashboard.backend.agent_demo import run_agent
from dashboard.backend.scenarios import (
    UnknownScenarioError,
    list_scenarios,
    run_scenario,
)
from dashboard.backend.serializer import serialize_scenario_run
from shar.llm.gemini import GeminiProvider
from shar.security import sanitize_credentials

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_REQUEST_BYTES = 64 * 1024  # 64 KB cap for small control payloads


def _build_health_payload(live_enabled=False) -> dict[str, Any]:
    """Builds runtime health metadata directly from the active SHAR environment."""
    return {
        "status": "ok",
        "runtime": "shar",
        "version": shar.__version__,
        "python_version": platform.python_version(),
        "mode": "live_available" if live_enabled else "offline_deterministic",
        "live_enabled": live_enabled,
    }


ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "dashboard" / "frontend" / "dist"
_EXCLUSIVE = threading.Lock()


def benchmark_report():
    # Isolate the benchmark's logger settings, simulated clock and generated files.
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "benchmarks" / "run_benchmark.py"),
                "--output-dir",
                folder,
            ],
            cwd=ROOT,
            timeout=30,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={k: v for k, v in os.environ.items() if k.upper() != "GEMINI_API_KEY"},
        )
        return json.loads(
            (Path(folder) / "benchmark_results.json").read_text(encoding="utf8")
        )


class DashboardServer(ThreadingHTTPServer):
    live_enabled = False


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
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(
        self,
    ) -> tuple[Optional[dict[str, Any]], Optional[tuple[HTTPStatus, str, str]]]:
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
        except (UnicodeDecodeError, ValueError, RecursionError):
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
        self.end_headers()

    def _static(self, path: str) -> bool:
        if path == "/":
            file = DIST / "index.html"
            mime = "text/html"
        elif re.fullmatch(r"/assets/[A-Za-z0-9_.-]+[.](js|css|woff2)", path):
            file = DIST / path[1:]
            mime = {
                ".js": "text/javascript",
                ".css": "text/css",
                ".woff2": "font/woff2",
            }[file.suffix]
        else:
            return False
        if not file.is_file() or not file.resolve().is_relative_to(DIST.resolve()):
            return False
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)
        return True

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if self._static(path):
            return
        if path == "/api/health":
            self._send_json(
                HTTPStatus.OK, _build_health_payload(self.server.live_enabled)
            )
            return
        if path == "/api/scenarios":
            self._send_json(
                HTTPStatus.OK,
                {
                    "scenarios": list_scenarios(),
                },
            )
            return
        if path in ("/api/run", "/api/agent", "/api/benchmark", "/api/compare"):
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {
                    "error": "method_not_allowed",
                    "message": "Use POST to execute this operation.",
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
        if path not in ("/api/run", "/api/agent", "/api/benchmark", "/api/compare"):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "error": "not_found",
                    "message": f"Endpoint '{path}' was not found.",
                },
            )
            return

        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        allowed = {
            f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")
        }
        if host not in allowed or (
            origin
            and origin not in {"http://" + h for h in allowed}
            and origin != "http://127.0.0.1:5173"
        ):
            self._send_json(HTTPStatus.FORBIDDEN, {"message": "Local requests only."})
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"message": "Use application/json.", "error": "invalid_json"},
            )
            return
        body, err = self._read_json_body()
        if err is not None:
            status, code, msg = err
            self._send_json(status, {"error": code, "message": msg})
            return

        assert body is not None
        if path not in ("/api/run", "/api/compare"):
            if (path == "/api/benchmark" and body) or (
                path == "/api/agent"
                and body not in ({"planner": "scripted"}, {"planner": "gemini"})
            ):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"message": "Unsupported parameters."}
                )
                return
            live = body.get("planner") == "gemini"
            if live and (
                not self.server.live_enabled
                or self.headers.get("X-SHAR-Live") != "confirm"
            ):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"message": "Live planning is disabled or unconfirmed."},
                )
                return
            if not _EXCLUSIVE.acquire(blocking=False):
                self._send_json(
                    HTTPStatus.CONFLICT, {"message": "Another evaluation is running."}
                )
                return
            try:
                if path == "/api/benchmark":
                    payload = benchmark_report()
                else:
                    provider = (
                        GeminiProvider(model=os.environ["GEMINI_MODEL"])
                        if live
                        else None
                    )
                    payload = run_agent(provider)
            except Exception:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"message": "Run failed. Check local configuration."},
                )
                return
            finally:
                _EXCLUSIVE.release()
            self._send_json(HTTPStatus.OK, payload)
            return
        adaptive = body.get("adaptive", False)
        if type(adaptive) is not bool:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"message": "adaptive must be boolean."}
            )
            return
        allowed_fields = (
            {"scenario_id"} if path == "/api/compare" else {"scenario_id", "adaptive"}
        )
        unknown_keys = sorted(set(body.keys()) - allowed_fields)
        if unknown_keys:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": "invalid_request",
                    "message": "Unsupported request fields.",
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
            if path == "/api/compare":
                runs = []
                for mode in ("Single attempt", "Standard", "Adaptive"):
                    result = run_scenario(
                        scenario_id.strip(),
                        adaptive=mode == "Adaptive",
                        single=mode == "Single attempt",
                    )
                    runs.append(
                        {
                            **serialize_scenario_run(result),
                            "policy": mode,
                            "adaptive": mode == "Adaptive",
                        }
                    )
                self._send_json(HTTPStatus.OK, {"runs": runs})
                return
            run_output = run_scenario(scenario_id.strip(), adaptive=adaptive)
        except UnknownScenarioError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {
                    "error": "unknown_scenario",
                    "message": sanitize_credentials(exc),
                    "available_scenarios": [s["scenario_id"] for s in list_scenarios()],
                },
            )
            return

        self._send_json(
            HTTPStatus.OK, {**serialize_scenario_run(run_output), "adaptive": adaptive}
        )


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    enable_gemini: bool = False,
) -> DashboardServer:
    """Creates a ThreadingHTTPServer bound strictly to 127.0.0.1."""
    if host != "127.0.0.1":
        raise ValueError(
            f"Dashboard server must bind only to '127.0.0.1', got {host!r}"
        )
    if not isinstance(port, int) or isinstance(port, bool) or port < 0 or port > 65535:
        raise ValueError(f"port must be an integer between 0 and 65535, got {port!r}")
    if enable_gemini and not all(
        os.environ.get(v, "").strip() for v in ("GEMINI_API_KEY", "GEMINI_MODEL")
    ):
        raise ValueError(
            "Live mode requires GEMINI_API_KEY and GEMINI_MODEL in the server environment."
        )
    server = DashboardServer((host, port), DashboardRequestHandler)
    server.live_enabled = enable_gemini
    return server


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for launching the local SHAR dashboard HTTP API."""
    parser = argparse.ArgumentParser(
        description="SHAR local HTTP API adapter (binds strictly to 127.0.0.1)."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Local TCP port to listen on (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--enable-gemini", action="store_true", help="Allow confirmed live agent runs"
    )
    parser.add_argument(
        "--open", action="store_true", help="Open the prebuilt dashboard"
    )
    args = parser.parse_args(argv)
    if args.open and not (DIST / "index.html").is_file():
        parser.error("Build dashboard/frontend with npm ci and npm run build first.")

    server = create_server(
        host=DEFAULT_HOST, port=args.port, enable_gemini=args.enable_gemini
    )
    bound_host, bound_port = server.server_address
    print(f"SHAR Dashboard API listening on http://{bound_host}:{bound_port}")
    if args.open:
        webbrowser.open(f"http://{bound_host}:{bound_port}/")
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

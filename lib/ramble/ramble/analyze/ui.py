# Copyright 2022-2026 The Ramble Authors
#
# Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
# https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
# <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
# option. This file may not be copied, modified, or distributed
# except according to those terms.

"""Zero-daemon, read-only local `ramble ui` web explorer using stdlib `http.server` (ADR-14).

Security guarantees (RFC 004 Section 5.3):
  - Binds exclusively to `127.0.0.1` (refuses `0.0.0.0` / non-loopback unless
    `allow_remote_bind=True` is explicitly passed).
  - Generates a cryptographic 256-bit ephemeral bearer token (`secrets.token_hex(32)`).
    Requests lacking a valid `Authorization: Bearer <token>` header or `?token=<token>`
    query param receive HTTP `403 Forbidden`.
  - Supports `--unix-socket` with strict `chmod 0600` OS-kernel UID isolation.
  - Strictly read-only over DuckDB/SQLite; zero external JS build or web framework required.
"""

from __future__ import annotations

import html
import http.server
import json
import os
import secrets
import socketserver
import threading
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ramble.analyze.core import CampaignAnalysis
from ramble.verify.v1_readers import UnsafeQueryError

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def lttb_downsample(
    points: Sequence[tuple[float, float]],
    max_points: int = 2000,
) -> list[tuple[float, float]]:
    """Largest-Triangle-Three-Buckets (LTTB) downsampling preserving visual extrema."""
    n = len(points)
    if max_points < 3 or n <= max_points:
        return [(float(x), float(y)) for x, y in points]

    sampled: list[tuple[float, float]] = [(float(points[0][0]), float(points[0][1]))]
    bucket_size = (n - 2) / (max_points - 2)
    a = 0

    for i in range(max_points - 2):
        # Next bucket average
        avg_start = int((i + 1) * bucket_size) + 1
        avg_end = min(n, int((i + 2) * bucket_size) + 1)
        avg_count = max(1, avg_end - avg_start)
        avg_x = sum(float(points[j][0]) for j in range(avg_start, avg_end)) / avg_count
        avg_y = sum(float(points[j][1]) for j in range(avg_start, avg_end)) / avg_count

        # Current bucket range
        r_start = int(i * bucket_size) + 1
        r_end = min(n - 1, int((i + 1) * bucket_size) + 1)
        ax, ay = float(points[a][0]), float(points[a][1])

        max_area = -1.0
        best_idx = r_start
        for j in range(r_start, max(r_start + 1, r_end)):
            px, py = float(points[j][0]), float(points[j][1])
            area = abs((ax - avg_x) * (py - ay) - (ax - px) * (avg_y - ay)) * 0.5
            if area > max_area:
                max_area = area
                best_idx = j
        sampled.append((float(points[best_idx][0]), float(points[best_idx][1])))
        a = best_idx

    sampled.append((float(points[-1][0]), float(points[-1][1])))
    return sampled


def _render_explorer_html(schema_origin: str, engine_name: str, token: str) -> str:
    safe_origin = html.escape(schema_origin)
    safe_engine = html.escape(engine_name)
    safe_token = html.escape(token)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ramble 2.0 Local Explorer (Read-Only)</title>
<style>
  body {{
    font-family: system-ui, -apple-system, sans-serif;
    margin: 0; background: #0f172a; color: #e2e8f0;
  }}
  header {{
    padding: 14px 20px; background: #1e293b;
    border-bottom: 1px solid #334155; display: flex; justify-content: space-between;
  }}
  main {{ padding: 18px 20px; display: grid; gap: 16px; }}
  section {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }}
  h2 {{ margin: 0 0 10px 0; font-size: 1rem; color: #38bdf8; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: left; }}
  textarea {{
    width: 100%; min-height: 70px; background: #0f172a; color: #f8fafc;
    border: 1px solid #475569; padding: 8px; font-family: monospace;
  }}
  button {{
    background: #0284c7; color: #fff; border: 0;
    border-radius: 4px; padding: 6px 12px; cursor: pointer;
  }}
  pre {{ overflow-x: auto; background: #0f172a; padding: 10px; border-radius: 6px; }}
</style>
</head>
<body>
<header>
  <strong>Ramble 2.0 Local Explorer</strong>
  <span>Read-Only · Origin: {safe_origin} · Engine: {safe_engine}</span>
</header>
<main>
  <section>
    <h2>1. Campaign &amp; Runs Overview</h2>
    <div id="runs-panel">Loading...</div>
  </section>
  <section>
    <h2>2. Assertions &amp; Verification Gates</h2>
    <div id="assertions-panel">Loading...</div>
  </section>
  <section>
    <h2>3. Stitched Time-Series (LTTB Downsampled)</h2>
    <pre id="ts-panel">Query /api/timeseries?metric=...</pre>
  </section>
  <section>
    <h2>4. 5-Axis Run Diff Inspector</h2>
    <pre id="diff-panel">Query /api/diff?run_a=...&amp;run_b=...</pre>
  </section>
  <section>
    <h2>5. Read-Only SQL Scratchpad</h2>
    <textarea id="sql-input">
SELECT run_id, workload, system, status, wall_sec FROM v_runs_wide LIMIT 25
    </textarea>
    <div style="margin-top:8px"><button onclick="runQuery()">Execute Read-Only SQL</button></div>
    <pre id="sql-out"></pre>
  </section>
</main>
<script>
const TOKEN = "{safe_token}";
async function apiGet(path) {{
  const res = await fetch(path, {{ headers: {{ "Authorization": "Bearer " + TOKEN }} }});
  return res.json();
}}
async function init() {{
  const runs = await apiGet("/api/runs");
  const rText = JSON.stringify(runs.rows.slice(0, 20), null, 2);
  document.getElementById("runs-panel").innerText = rText;
  const asrts = await apiGet("/api/assertions");
  const aText = JSON.stringify(asrts.rows.slice(0, 20), null, 2);
  document.getElementById("assertions-panel").innerText = aText;
}}
async function runQuery() {{
  const sql = document.getElementById("sql-input").value;
  const res = await fetch("/api/query", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json", "Authorization": "Bearer " + TOKEN }},
    body: JSON.stringify({{ sql }})
  }});
  document.getElementById("sql-out").innerText = JSON.stringify(await res.json(), null, 2);
}}
init();
</script>
</body>
</html>
"""


class _ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler_class(
    analysis: CampaignAnalysis,
    token: str,
) -> type[http.server.BaseHTTPRequestHandler]:
    class RambleUIRequestHandler(http.server.BaseHTTPRequestHandler):
        # Silence default stderr access logging during tests/CLI
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def address_string(self) -> str:
            if isinstance(self.client_address, tuple) and self.client_address:
                return str(self.client_address[0])
            return "unix"

        def _send_json(self, status_code: int, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status_code: int, body_text: str) -> None:
            body = body_text.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self, parsed: urllib.parse.ParseResult) -> bool:
            auth_hdr = self.headers.get("Authorization", "")
            if auth_hdr.startswith("Bearer "):
                cand = auth_hdr[len("Bearer ") :].strip()
                if secrets.compare_digest(cand, token):
                    return True
            qs = urllib.parse.parse_qs(parsed.query)
            tok_vals = qs.get("token", [])
            if tok_vals and secrets.compare_digest(tok_vals[0], token):
                return True
            self._send_json(403, {"error": "Forbidden: missing or invalid session token"})
            return False

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if not self._check_auth(parsed):
                return
            qs = urllib.parse.parse_qs(parsed.query)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_html(
                    200,
                    _render_explorer_html(analysis.schema_origin, analysis.engine_name, token),
                )
                return
            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "read_only": True,
                        "schema_origin": analysis.schema_origin,
                        "engine": analysis.engine_name,
                    },
                )
                return
            if path == "/api/campaigns":
                self._send_json(200, {"rows": analysis.to_records("campaigns")})
                return
            if path == "/api/runs":
                self._send_json(200, {"rows": analysis.to_records("v_runs_wide")})
                return
            if path == "/api/attempts":
                self._send_json(200, {"rows": analysis.to_records("v_latest_attempts")})
                return
            if path == "/api/assertions":
                self._send_json(200, {"rows": analysis.to_records("assertions")})
                return
            if path == "/api/artifacts":
                self._send_json(200, {"rows": analysis.to_records("v_artifacts_active")})
                return
            if path == "/api/timeseries":
                metric = qs.get("metric", [None])[0]
                run_id = qs.get("run_id", [None])[0]
                max_pts = int(qs.get("max_points", ["2000"])[0])
                rows = analysis.to_records("v_timeseries_stitched")
                grouped: dict[tuple[str, str], list[tuple[float, float]]] = {}
                for r in rows:
                    if metric is not None and r.get("metric_name") != metric:
                        continue
                    if run_id is not None and r.get("run_id") != run_id:
                        continue
                    step_val = r.get("step")
                    x_coord = (
                        float(step_val)
                        if step_val is not None
                        else float(r.get("wall_rel_sec") or 0.0)
                    )
                    y_val = r.get("value")
                    if y_val is None:
                        continue
                    key = (str(r.get("run_id")), str(r.get("metric_name")))
                    grouped.setdefault(key, []).append((x_coord, float(y_val)))
                series = [
                    {
                        "run_id": rid,
                        "metric_name": mname,
                        "points": lttb_downsample(pts, max_points=max_pts),
                    }
                    for (rid, mname), pts in sorted(grouped.items())
                ]
                self._send_json(200, {"series": series, "max_points": max_pts})
                return
            if path == "/api/diff":
                run_a = qs.get("run_a", [None])[0]
                run_b = qs.get("run_b", [None])[0]
                if not run_a or not run_b:
                    self._send_json(400, {"error": "Parameters 'run_a' and 'run_b' are required"})
                    return
                try:
                    diff = analysis.diff_runs(run_a, run_b)
                    self._send_json(200, diff.to_dict())
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                return
            if path == "/api/pareto":
                x = qs.get("x", [None])[0]
                y = qs.get("y", [None])[0]
                if not x or not y:
                    self._send_json(400, {"error": "Parameters 'x' and 'y' are required"})
                    return
                min_x = qs.get("minimize_x", ["true"])[0].lower() == "true"
                max_y = qs.get("maximize_y", ["true"])[0].lower() == "true"
                pres = analysis.pareto_frontier(x, y, minimize_x=min_x, maximize_y=max_y)
                self._send_json(
                    200,
                    {
                        "frontier_run_ids": list(pres.frontier_run_ids),
                        "hypervolume": pres.hypervolume,
                        "knee_run_id": pres.knee_run_id,
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if not self._check_auth(parsed):
                return
            if parsed.path != "/api/query":
                self._send_json(404, {"error": f"Unknown POST endpoint: {parsed.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw)
                sql = str(body.get("sql", ""))
                cols, rows = analysis.query_with_columns(sql)
                self._send_json(200, {"columns": cols, "rows": rows})
            except UnsafeQueryError as exc:
                self._send_json(403, {"error": f"Read-only SQL violation: {exc}"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def do_PUT(self) -> None:  # noqa: N802
            self._send_json(405, {"error": "Read-only explorer: PUT not allowed"})

        def do_DELETE(self) -> None:  # noqa: N802
            self._send_json(405, {"error": "Read-only explorer: DELETE not allowed"})

        def do_PATCH(self) -> None:  # noqa: N802
            self._send_json(405, {"error": "Read-only explorer: PATCH not allowed"})

    return RambleUIRequestHandler


class RambleUIServer:
    """Foreground/background read-only local `ramble ui` server (`127.0.0.1` or Unix socket)."""

    def __init__(
        self,
        analysis: CampaignAnalysis,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        unix_socket: Path | str | None = None,
        allow_remote_bind: bool = False,
        token: str | None = None,
    ) -> None:
        if unix_socket is None and host not in _LOOPBACK_HOSTS and not allow_remote_bind:
            raise ValueError(
                f"Refusing to bind non-loopback host '{host}' without allow_remote_bind=True "
                "(multi-tenant HPC login-node safety)."
            )
        self.analysis = analysis
        self.host = host
        self.requested_port = port
        self.unix_socket = Path(unix_socket) if unix_socket is not None else None
        self.allow_remote_bind = allow_remote_bind
        self.token = token or secrets.token_hex(32)
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is None or self.unix_socket is not None:
            return self.requested_port
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        if self.unix_socket is not None:
            return f"unix://{self.unix_socket}?token={self.token}"
        return f"http://{self.host}:{self.port}/?token={self.token}"

    def start(self) -> RambleUIServer:
        handler_cls = _make_handler_class(self.analysis, self.token)
        if self.unix_socket is not None:
            self.unix_socket.parent.mkdir(parents=True, exist_ok=True)
            if self.unix_socket.exists():
                self.unix_socket.unlink()
            self._server = _ThreadingUnixHTTPServer(str(self.unix_socket), handler_cls)
            os.chmod(self.unix_socket, 0o600)
        else:
            self._server = http.server.ThreadingHTTPServer(
                (self.host, self.requested_port), handler_cls
            )
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="ramble-ui-server",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.unix_socket is not None and self.unix_socket.exists():
            try:
                self.unix_socket.unlink()
            except OSError:
                pass

    def __enter__(self) -> RambleUIServer:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


__all__ = [
    "lttb_downsample",
    "RambleUIServer",
]

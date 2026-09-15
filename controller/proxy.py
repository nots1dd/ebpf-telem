"""Threaded stdlib HTTP reverse proxy with admission control (contract section 5)."""

import http.client
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

HOP_HEADERS = frozenset({
    "connection", "keep-alive", "transfer-encoding", "content-length",
    "host", "te", "trailer", "upgrade",
})

# Only inference work competes for admission slots; probes (GET /health,
# /props, /metrics, ...) are always forwarded without touching the gate.
INFERENCE_PATHS = frozenset({
    "/completion", "/v1/completions", "/v1/chat/completions", "/embeddings",
})


def is_gated(method: str, path: str) -> bool:
    return method == "POST" and path.split("?", 1)[0] in INFERENCE_PATHS


class AdmissionGate:
    """Bounded-concurrency gate; limit -1 means unlimited (no acquire waits)."""

    def __init__(self, limit: int = -1) -> None:
        self._cond = threading.Condition()
        self._limit = limit
        self._inflight = 0

    def set_limit(self, n: int) -> None:
        with self._cond:
            self._limit = n
            self._cond.notify_all()

    @property
    def limit(self) -> int:
        with self._cond:
            return self._limit

    def acquire(self, timeout: float | None = None) -> bool:
        with self._cond:
            if self._limit < 0:
                self._inflight += 1
                return True
            deadline = None if timeout is None else time.monotonic() + timeout
            while self._inflight >= self._limit:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(remaining)
            self._inflight += 1
            return True

    def release(self) -> None:
        with self._cond:
            self._inflight -= 1
            self._cond.notify_all()


class Proxy:
    def __init__(
        self,
        listen_port: int,
        target_port: int | None = None,
        admission_limit: int = -1,
        admission_timeout_s: float = 30.0,
        retry_after_s: int = 5,
        host: str = "127.0.0.1",
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.gate = AdmissionGate(admission_limit)
        self.admission_timeout_s = admission_timeout_s
        self.retry_after_s = retry_after_s
        self.log = log or (lambda msg: print(msg, file=sys.stderr))
        self._target = target_port
        self._target_lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, listen_port), self._make_handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True, name="proxy"
        )
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def set_target(self, port: int) -> None:
        with self._target_lock:
            self._target = port

    def get_target(self) -> int | None:
        with self._target_lock:
            return self._target

    def set_admission(self, n: int) -> None:
        self.gate.set_limit(n)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args) -> None:
                pass

            def do_GET(self) -> None:
                outer._forward(self)

            def do_POST(self) -> None:
                outer._forward(self)

            def do_PUT(self) -> None:
                outer._forward(self)

            def do_DELETE(self) -> None:
                outer._forward(self)

        return Handler

    def _reply(self, h: BaseHTTPRequestHandler, status: int, body: bytes,
               extra_headers: dict[str, str] | None = None) -> None:
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        for k, v in (extra_headers or {}).items():
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def _forward(self, h: BaseHTTPRequestHandler) -> None:
        gated = is_gated(h.command, h.path)
        if gated and not self.gate.acquire(timeout=self.admission_timeout_s):
            self.log(
                f"proxy 503 admission timeout after {self.admission_timeout_s:.1f}s "
                f"({h.command} {h.path}, limit={self.gate.limit})"
            )
            self._reply(h, 503, b'{"error":"admission queue full"}',
                        {"Retry-After": str(self.retry_after_s)})
            return
        try:
            target = self.get_target()
            if target is None:
                self._reply(h, 503, b'{"error":"no active pool member"}')
                return
            length = int(h.headers.get("Content-Length") or 0)
            body = h.rfile.read(length) if length else None
            headers = {
                k: v for k, v in h.headers.items() if k.lower() not in HOP_HEADERS
            }
            try:
                conn = http.client.HTTPConnection("127.0.0.1", target, timeout=60.0)
                conn.request(h.command, h.path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
            except (OSError, http.client.HTTPException):
                self._reply(h, 502, b'{"error":"upstream unavailable"}')
                return
            finally:
                try:
                    conn.close()
                except (OSError, UnboundLocalError):
                    pass
            h.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_HEADERS:
                    h.send_header(k, v)
            h.send_header("Content-Length", str(len(data)))
            h.end_headers()
            h.wfile.write(data)
        finally:
            if gated:
                self.gate.release()

"""Stub llama-server for tests: answers /health and /completion, no GPU needed.

Run as: python3 tests/stub_server.py --port N [--completion-delay S]
Extra argv is ignored so it can be spawned via a rendered profile argv
(`python3 -m tests.stub_server --port N ...`).
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _timings(n: int) -> dict:
    return {
        "predicted_per_second": 155.0,
        "prompt_per_second": 260.0,
        "predicted_ms": n / 155.0 * 1000.0,
    }


class StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"status": "ok", "stub_port": self.server.server_address[1]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path == "/v1/chat/completions":
            req = self._read_json()
            self._delay()
            n = max(int(req.get("n_predict", req.get("max_tokens") or 8)), 0)
            self._send(200, {
                "id": "stub-chatcmpl",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": "x" * n,
                }, "finish_reason": "length"}],
                "stub_port": self.server.server_address[1],
                "timings": _timings(n),
            })
            return
        if self.path not in ("/completion", "/v1/completions", "/embeddings"):
            self._send(404, {"error": "not found"})
            return
        req = self._read_json()
        self._delay()
        n = max(int(req.get("n_predict", 8)), 0)
        self._send(200, {
            "content": "x" * n,
            "stub_port": self.server.server_address[1],
            "timings": _timings(n),
        })

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return {}

    def _delay(self) -> None:
        delay = getattr(self.server, "completion_delay", 0.0)
        if delay:
            time.sleep(delay)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--completion-delay", type=float, default=0.0)
    parser.add_argument("--startup-delay", type=float, default=0.0)
    args, _ = parser.parse_known_args(argv)
    if args.startup_delay:
        time.sleep(args.startup_delay)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), StubHandler)
    server.daemon_threads = True
    server.completion_delay = args.completion_delay
    server.serve_forever()


if __name__ == "__main__":
    main()

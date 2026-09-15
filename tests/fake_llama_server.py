#!/usr/bin/env python3
"""Fake `llama-server` for controller tests.

Binds the `--port` given on the CLI (exactly like llama-server would) and
answers `/health` and `/completion`. Startup is instant, so warm-pool logic
can be tested without a GPU or a real model. Fails fast (rc != 0) if the port
is already taken, mirroring a real server that cannot bind.
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith("/health"):
            self._send(200, {"status": "ok"})
        elif self.path.startswith("/completion"):
            # Fast fake generation timings so token metrics are meaningful.
            self._send(200, {
                "content": "fake",
                "timings": {"predicted_ms": 100.0, "predicted_n": 10},
            })
        else:
            self._send(404, {"error": "not found"})

    def _send(self, code: int, body: dict):
        data = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args, _ = parser.parse_known_args()

    # Matches llama-server: exit non-zero if the port is taken.
    server = HTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
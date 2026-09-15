#!/usr/bin/env python3
"""cotenant: production-faithful GPU competitor - a second real llama-server.

Contract (docs/INTERFACES.md section 7):
    cotenant.py --vram-profile full|reduced --qps F --duration S
    full:    llama-server -ngl 999 on port 8120
    reduced: llama-server -ngl 8   on port 8120
    --duration 0 = until SIGTERM. Prints READY once the server is healthy.
    Drives a request load at F qps, prints its own measured tok/s, and shuts
    down cleanly on SIGTERM/SIGINT.

Stdlib only; uses the system python3.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time

# repo root = benchmarks/noise/../../
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks import harness  # noqa: E402

SERVER_BIN = os.path.join(_REPO_ROOT, "llama.cpp", "build", "bin",
                          "llama-server")
MODEL = os.path.join(_REPO_ROOT, "qwen2.5-0.5b-instruct-q8_0.gguf")
PORT = 8120

_stop = False


def _on_signal(signum, frame):
    global _stop
    _stop = True


class QpsDriver(threading.Thread):
    """Issues completions paced at a fixed qps; collects tok/s samples."""

    def __init__(self, qps, n_predict=32):
        super().__init__(daemon=True)
        self.qps = qps
        self.n_predict = n_predict
        self.samples = []

    def run(self):
        client = harness.CompletionClient(f"http://127.0.0.1:{PORT}")
        interval = 1.0 / self.qps if self.qps > 0 else 1.0
        next_at = time.monotonic()
        while not _stop:
            now = time.monotonic()
            if now < next_at:
                time.sleep(min(0.05, next_at - now))
                continue
            sample = client.completion(
                prompt="Count from one to twenty slowly.",
                n_predict=self.n_predict)
            self.samples.append(sample)
            next_at = max(next_at + interval, time.monotonic())

    def mean_tok_s(self):
        vals = [s["tok_s"] for s in self.samples
                if s.get("ok") and s.get("tok_s")]
        return (sum(vals) / len(vals)) if vals else 0.0


def main():
    ap = argparse.ArgumentParser(
        description="Co-tenant noise: second llama-server on port 8120 plus "
                    "a request load. Prints READY when serving.")
    ap.add_argument("--vram-profile", choices=("full", "reduced"),
                    default="full",
                    help="full: -ngl 999; reduced: -ngl 8 (default full)")
    ap.add_argument("--qps", type=float, default=1.0,
                    help="request rate to drive at the co-tenant (default 1.0)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="seconds to run; 0 = until SIGTERM (default 0)")
    ap.add_argument("--startup-timeout", type=float, default=60.0,
                    help="seconds to wait for /health (default 60)")
    args = ap.parse_args()

    if not os.path.exists(SERVER_BIN):
        print(f"cotenant: llama-server not found at {SERVER_BIN}; "
              f"run scripts/setup.sh first", file=sys.stderr)
        return 1
    if not os.path.exists(MODEL):
        print(f"cotenant: model not found at {MODEL}", file=sys.stderr)
        return 1

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    ngl = "999" if args.vram_profile == "full" else "8"
    cmd = [SERVER_BIN, "-m", MODEL, "--port", str(PORT),
           "-ngl", ngl, "-fa", "on", "-c", "1024", "-t", "4"]
    server = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    driver = None
    try:
        base = f"http://127.0.0.1:{PORT}"
        deadline = time.monotonic() + args.startup_timeout
        healthy = False
        while time.monotonic() < deadline and not _stop:
            if server.poll() is not None:
                print(f"cotenant: llama-server exited early "
                      f"(rc={server.returncode})", file=sys.stderr)
                return 1
            if harness.wait_health(base, timeout_s=1.0):
                healthy = True
                break
        if not healthy:
            print("cotenant: llama-server did not become healthy",
                  file=sys.stderr)
            return 1

        print("READY", flush=True)
        driver = QpsDriver(args.qps)
        driver.start()

        end = (time.monotonic() + args.duration) if args.duration > 0 else None
        last_report = time.monotonic()
        while not _stop and (end is None or time.monotonic() < end):
            time.sleep(0.2)
            if server.poll() is not None:
                print(f"cotenant: llama-server died mid-run "
                      f"(rc={server.returncode})", file=sys.stderr)
                return 1
            if time.monotonic() - last_report >= 10.0:
                print(f"cotenant: tok_s={driver.mean_tok_s():.1f} "
                      f"requests={len(driver.samples)}", flush=True)
                last_report = time.monotonic()

        print(f"cotenant: final tok_s={driver.mean_tok_s():.1f} "
              f"requests={len(driver.samples)}", flush=True)
        return 0
    finally:
        if driver is not None:
            driver.join(timeout=2.0)
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5.0)
        harness.wait_port_free(PORT, timeout_s=10.0)


if __name__ == "__main__":
    sys.exit(main())

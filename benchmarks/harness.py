"""Completion client, load generator, and percentile helpers.

Stdlib only. Talks to llama-server's HTTP API per docs/INTERFACES.md section 6
(POST /completion -> timings.predicted_per_second) and works unchanged against
the controller's admission proxy on port 8100.
"""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

DEFAULT_PROMPT = ("Write a short story about a robot learning to paint. "
                  "Include dialogue and a surprise ending.")
DEFAULT_TIMEOUT_S = 120.0


def percentile(sorted_vals, p):
    """Percentile with linear interpolation (delegates to stats.percentile)."""
    from benchmarks import stats
    return stats.percentile(sorted_vals, p)


def p50(vals):
    return percentile(vals, 50)


def p95(vals):
    return percentile(vals, 95)


def p99(vals):
    return percentile(vals, 99)


class CompletionClient:
    """Minimal urllib client for llama-server /completion."""

    def __init__(self, base_url, timeout_s=DEFAULT_TIMEOUT_S):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def completion(self, prompt=DEFAULT_PROMPT, n_predict=64):
        """Issue one completion. Returns a per-request sample dict:
        {ok, latency_ms, tok_s, prompt_tok_s, error, ts}."""
        body = json.dumps({
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            self.base_url + "/completion", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.monotonic()
        ts = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode())
            latency_ms = (time.monotonic() - t0) * 1000.0
            timings = payload.get("timings") or {}
            return {
                "ok": True,
                "latency_ms": latency_ms,
                "tok_s": timings.get("predicted_per_second"),
                "prompt_tok_s": timings.get("prompt_per_second"),
                "error": None,
                "ts": ts,
            }
        except Exception as exc:  # timeout, conn refused, HTTP error: all data
            latency_ms = (time.monotonic() - t0) * 1000.0
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "tok_s": None,
                "prompt_tok_s": None,
                "error": f"{type(exc).__name__}: {exc}",
                "ts": ts,
            }

    def healthy(self):
        """True when GET /health answers 200."""
        try:
            with urllib.request.urlopen(self.base_url + "/health",
                                        timeout=5.0) as resp:
                return resp.status == 200
        except Exception:
            return False


def wait_health(base_url, timeout_s=30.0, poll_s=0.2):
    """Poll GET /health until 200. Returns True on success, False on timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/health",
                                        timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(poll_s)
    return False


class LoadGenerator:
    """N worker threads, each issuing sequential requests for D seconds."""

    def __init__(self, base_url, duration_s, concurrency=1, n_predict=64,
                 prompt=DEFAULT_PROMPT, timeout_s=DEFAULT_TIMEOUT_S):
        self.base_url = base_url
        self.duration_s = duration_s
        self.concurrency = concurrency
        self.n_predict = n_predict
        self.prompt = prompt
        self.timeout_s = timeout_s
        self.samples = []
        self._lock = threading.Lock()

    def _worker(self, deadline):
        client = CompletionClient(self.base_url, timeout_s=self.timeout_s)
        while time.monotonic() < deadline:
            sample = client.completion(prompt=self.prompt,
                                       n_predict=self.n_predict)
            with self._lock:
                self.samples.append(sample)

    def run(self):
        """Run the load; returns {"samples": [...], "wall_s": float}."""
        deadline = time.monotonic() + self.duration_s
        t0 = time.monotonic()
        threads = [threading.Thread(target=self._worker, args=(deadline,),
                                    daemon=True)
                   for _ in range(self.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall_s = time.monotonic() - t0
        self.samples.sort(key=lambda s: s["ts"])
        return {"samples": list(self.samples), "wall_s": wall_s}


class HealthMonitor:
    """Background thread polling /health; accumulates dead time (ms) during
    which the endpoint did not answer 200. Used for the adaptive arm's
    dead-window accounting per METHODOLOGY.md."""

    def __init__(self, base_url, poll_s=0.1):
        self.base_url = base_url
        self.poll_s = poll_s
        self.dead_ms = 0.0
        self.max_dead_window_ms = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        cur_dead_start = None
        last = time.monotonic()
        while not self._stop.is_set():
            ok = False
            try:
                with urllib.request.urlopen(
                        self.base_url.rstrip("/") + "/health",
                        timeout=2.0) as resp:
                    ok = resp.status == 200
            except Exception:
                ok = False
            now = time.monotonic()
            if not ok:
                self.dead_ms += (now - last) * 1000.0
                if cur_dead_start is None:
                    cur_dead_start = last
            else:
                if cur_dead_start is not None:
                    self.max_dead_window_ms = max(
                        self.max_dead_window_ms,
                        (now - cur_dead_start) * 1000.0)
                    cur_dead_start = None
            last = now
            time.sleep(self.poll_s)
        if cur_dead_start is not None:
            self.max_dead_window_ms = max(
                self.max_dead_window_ms,
                (time.monotonic() - cur_dead_start) * 1000.0)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return {"dead_ms": self.dead_ms,
                "max_dead_window_ms": self.max_dead_window_ms}


def port_is_free(port, host="127.0.0.1"):
    """True when nothing accepts TCP connections on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def wait_port_free(port, timeout_s=10.0, host="127.0.0.1"):
    """Wait until a port stops accepting connections. Returns True if freed."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if port_is_free(port, host):
            return True
        time.sleep(0.2)
    return port_is_free(port, host)


def free_vram_mb():
    """Free VRAM in MiB via nvidia-smi; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def wait_vram_free(min_free_mb, timeout_s=60.0, log=None):
    """Wait until at least min_free_mb of VRAM is free. Returns True if so.
    Guards against a leaked noise process silently corrupting a rep."""
    deadline = time.monotonic() + timeout_s
    while True:
        free = free_vram_mb()
        if free is None or free >= min_free_mb:
            return True
        if time.monotonic() >= deadline:
            if log:
                log(f"WARNING: only {free} MiB VRAM free after "
                    f"{timeout_s:.0f}s wait (wanted {min_free_mb})")
            return False
        time.sleep(0.5)

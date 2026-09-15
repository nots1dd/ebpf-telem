import json
import os
import subprocess
import sys
import threading
import time
import unittest

from controller.proxy import Proxy
from util import REPO_ROOT, free_port, http_json, wait_until

STUB = os.path.join(REPO_ROOT, "tests", "stub_server.py")


def start_stub(port: int, delay: float = 0.0) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, STUB, "--port", str(port),
         "--completion-delay", str(delay)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ok = wait_until(lambda: _healthy(port), timeout=10.0)
    if not ok:
        proc.kill()
        raise RuntimeError(f"stub on port {port} did not come up")
    return proc


def _healthy(port: int) -> bool:
    try:
        status, _ = http_json(port, "/health", timeout=1.0)
        return status == 200
    except OSError:
        return False


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port_a = free_port()
        cls.port_b = free_port()
        cls.stub_a = start_stub(cls.port_a)
        cls.stub_b = start_stub(cls.port_b)

    @classmethod
    def tearDownClass(cls):
        for proc in (cls.stub_a, cls.stub_b):
            proc.terminate()
        for proc in (cls.stub_a, cls.stub_b):
            proc.wait(timeout=5)

    def setUp(self):
        self.proxy = Proxy(0, target_port=self.port_a)
        self.proxy.start()

    def tearDown(self):
        self.proxy.stop()

    def test_forward_health(self):
        status, body = http_json(self.proxy.port, "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["stub_port"], self.port_a)

    def test_forward_completion(self):
        status, body = http_json(
            self.proxy.port, "/completion",
            {"prompt": "hi", "n_predict": 5, "temperature": 0},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["content"], "xxxxx")
        self.assertIn("timings", body)

    def test_set_target_repoints(self):
        self.proxy.set_target(self.port_b)
        status, body = http_json(self.proxy.port, "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["stub_port"], self.port_b)

    def test_admission_limit_one_serializes(self):
        slow_port = free_port()
        slow = start_stub(slow_port, delay=0.5)
        try:
            self.proxy.set_target(slow_port)
            self.proxy.set_admission(1)
            intervals = []
            lock = threading.Lock()

            def client():
                t0 = time.monotonic()
                status, _ = http_json(
                    self.proxy.port, "/completion", {"prompt": "x", "n_predict": 2}
                )
                t1 = time.monotonic()
                with lock:
                    intervals.append((t0, t1, status))

            threads = [threading.Thread(target=client) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)
            self.assertEqual(len(intervals), 2)
            self.assertTrue(all(s == 200 for _, _, s in intervals))
            ends = sorted(t1 for _, t1, _ in intervals)
            self.assertGreaterEqual(
                ends[1] - ends[0], 0.4,
                "second request finished too soon: admission did not serialize",
            )
        finally:
            slow.terminate()
            slow.wait(timeout=5)

    def test_admission_timeout_gives_503(self):
        self.proxy.stop()
        notes = []
        self.proxy = Proxy(0, target_port=None, admission_timeout_s=0.2,
                           retry_after_s=7, log=notes.append)
        self.proxy.start()
        slow_port = free_port()
        slow = start_stub(slow_port, delay=0.8)
        try:
            self.proxy.set_target(slow_port)
            self.proxy.set_admission(1)
            holder = threading.Thread(
                target=lambda: http_json(
                    self.proxy.port, "/completion", {"prompt": "x"}, timeout=10.0
                )
            )
            holder.start()
            time.sleep(0.15)
            status, body = http_json(
                self.proxy.port, "/completion", {"prompt": "y"}, timeout=10.0
            )
            holder.join(timeout=15)
            self.assertEqual(status, 503)
            self.assertEqual(body["__headers__"].get("Retry-After"), "7")
            self.assertTrue(any("503" in n for n in notes),
                            "proxy must note gate 503s")
        finally:
            slow.terminate()
            slow.wait(timeout=5)

    def test_health_bypasses_gate(self):
        slow_port = free_port()
        slow = start_stub(slow_port, delay=0.8)
        try:
            self.proxy.set_target(slow_port)
            self.proxy.set_admission(1)
            done = threading.Event()
            holder = threading.Thread(
                target=lambda: (
                    http_json(self.proxy.port, "/completion",
                              {"prompt": "x"}, timeout=10.0),
                    done.set(),
                )
            )
            holder.start()
            time.sleep(0.15)
            self.assertFalse(done.is_set())
            t0 = time.monotonic()
            for _ in range(5):
                status, body = http_json(self.proxy.port, "/health", timeout=2.0)
                self.assertEqual(status, 200)
                self.assertEqual(body["stub_port"], slow_port)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5,
                            "health probes queued behind gated inference work")
            self.assertFalse(done.is_set(),
                             "slow completion should still be in flight")
            holder.join(timeout=15)
        finally:
            slow.terminate()
            slow.wait(timeout=5)

    def test_chat_completions_is_gated(self):
        self.proxy.stop()
        self.proxy = Proxy(0, target_port=None, admission_timeout_s=0.2,
                           retry_after_s=3, log=lambda msg: None)
        self.proxy.start()
        slow_port = free_port()
        slow = start_stub(slow_port, delay=0.8)
        try:
            self.proxy.set_target(slow_port)
            self.proxy.set_admission(1)
            holder = threading.Thread(
                target=lambda: http_json(
                    self.proxy.port, "/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "x"}],
                     "max_tokens": 4},
                    timeout=10.0,
                )
            )
            holder.start()
            time.sleep(0.15)
            status, body = http_json(
                self.proxy.port, "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "y"}]},
                timeout=10.0,
            )
            self.assertEqual(status, 503,
                             "/v1/chat/completions must be gated like /completion")
            self.assertEqual(body["__headers__"].get("Retry-After"), "3")
            holder.join(timeout=15)
        finally:
            slow.terminate()
            slow.wait(timeout=5)

    def test_chat_completions_forwarded_when_slot_free(self):
        status, body = http_json(
            self.proxy.port, "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "xxx")

    def test_is_gated_routing(self):
        from controller.proxy import is_gated
        for path in ("/completion", "/v1/completions", "/v1/chat/completions",
                     "/embeddings", "/completion?x=1"):
            self.assertTrue(is_gated("POST", path), path)
        for method, path in [("GET", "/completion"), ("GET", "/health"),
                             ("GET", "/props"), ("GET", "/metrics"),
                             ("POST", "/health"), ("POST", "/props"),
                             ("POST", "/tokenize")]:
            self.assertFalse(is_gated(method, path), (method, path))

    def test_upstream_down_gives_502(self):
        self.proxy.set_target(free_port())
        status, _ = http_json(self.proxy.port, "/health")
        self.assertEqual(status, 502)


if __name__ == "__main__":
    unittest.main()

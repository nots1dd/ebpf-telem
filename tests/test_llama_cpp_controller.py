"""Tests for the LlamaCppController warm pool (no GPU required).

Uses a fake `llama-server` (tests/fake_llama_server.py) that binds a port and
answers `/health` instantly, so we can exercise pool mechanics -- lazy cold
spawn, warm repoints, eviction under `warm_budget`, and background pre-warm --
without a real model.

Run:  python3 -m tests.test_llama_cpp_controller
"""

import os
import sys
import tempfile
import time
import unittest
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llama_cpp_plugin import (
    HardwareState,
    LlamaCppController,
    default_profiles,
)
from llama_cpp_plugin.controller import _PoolMember, PREWARM_PRIORITY

FAKE_SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_llama_server.py")


class WarmPoolTest(unittest.TestCase):
    """Tests the controller's warm-pool mechanics without a GPU.

    `server_binary` points at the executable fake server; the controller builds
    `[fake] + profile.to_args(...)`, exactly as it would for the real binary.
    """
    def setUp(self):
        self._tmp = tempfile.mkdtemp(prefix="pool_test_")
        self.shm = os.path.join(self._tmp, "state")

    def _controller(self, budget: int = 2, port: int = 8085, prewarm: bool = True) -> LlamaCppController:
        return LlamaCppController(
            server_binary=FAKE_SERVER,
            model_path=os.path.join(self._tmp, "model.gguf"),
            shm_path=self.shm,
            profiles=default_profiles(),
            host="127.0.0.1",
            port=port,
            startup_timeout=30.0,
            warm_budget=budget,
            prewarm=prewarm,
        )

    def _wait_for_prewarm(self, controller: LlamaCppController, target: int, timeout: float = 8.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if controller.pool_size >= target:
                return True
            time.sleep(0.05)
        return False

    def test_cold_spawn_then_warm_repoint_same_state(self):
        c = self._controller(budget=2, prewarm=False)
        c.apply_profile(HardwareState.OPTIMISTIC)
        self.assertEqual(c.restart_count, 1)  # first spawn
        n0, apply = c.transition_count, time.monotonic()
        c.apply_profile(HardwareState.OPTIMISTIC)
        self.assertTrue(time.monotonic() - apply < 2.0, "warm apply took too long")
        self.assertEqual(c.restart_count, 1)  # no new spawn
        self.assertEqual(c.transition_count, n0 + 1)
        self.assertEqual(c.repoint_count, 2)
        self.assertTrue(c.is_running)
        c.shutdown()

    def test_return_to_prior_state_is_warm(self):
        c = self._controller(budget=2, port=8086, prewarm=False)
        c.apply_profile(HardwareState.OPTIMISTIC)
        c.apply_profile(HardwareState.CPU_CACHE_STARVED)  # cold, port +1
        self.assertEqual(c.restart_count, 2)
        t0 = time.monotonic()
        c.apply_profile(HardwareState.OPTIMISTIC)  # warm repoint
        self.assertTrue(time.monotonic() - t0 < 2.0)
        self.assertEqual(c.restart_count, 2)  # no restart
        self.assertTrue(c.client.health())
        c.shutdown()

    def test_eviction_caps_pool_at_budget_plus_active(self):
        c = self._controller(budget=1, port=8087, prewarm=False)  # max pool = 2
        c.apply_profile(HardwareState.OPTIMISTIC)
        c.apply_profile(HardwareState.CPU_CACHE_STARVED)  # pool 2
        c.apply_profile(HardwareState.GPU_L2_THRASHED)  # pool 3 -> evict LRU
        self.assertLessEqual(c.pool_size, 2)
        self.assertEqual(c.restart_count, 3)
        # The LRU member (optimistic, untouched longest) should be gone.
        self.assertNotIn(HardwareState.OPTIMISTIC, c._pool)
        self.assertIn(HardwareState.CPU_CACHE_STARVED, c._pool)
        c.shutdown()

    def test_prewarm_fills_budget_in_background(self):
        c = self._controller(budget=2, port=8088)
        c.apply_profile(HardwareState.OPTIMISTIC)
        self.assertTrue(self._wait_for_prewarm(c, target=2, timeout=8.0))
        self.assertLessEqual(c.pool_size, 3)
        self.assertEqual(c.restart_count, 2)  # 1 active + 1 pre-warmed
        c.shutdown()

    def test_prewarm_does_not_exceed_budget(self):
        c = self._controller(budget=1, port=8089)  # max pool 2
        c.apply_profile(HardwareState.OPTIMISTIC)
        self.assertTrue(self._wait_for_prewarm(c, target=2, timeout=8.0))
        time.sleep(2.0)  # let any spurious pre-warm attempt land
        self.assertLessEqual(c.pool_size, 2)
        c.shutdown()

    def test_client_repoints_to_active_member_port(self):
        c = self._controller(budget=2, port=8090, prewarm=False)
        c.apply_profile(HardwareState.OPTIMISTIC)
        opt_port = c._active.port
        c.apply_profile(HardwareState.GPU_THERMAL_THROTTLED)  # port +4
        self.assertNotEqual(c._active.port, opt_port)
        self.assertEqual(c._active.state, HardwareState.GPU_THERMAL_THROTTLED)
        self.assertTrue(c.client.health())
        c.shutdown()

    def test_spawn_failure_raises(self):
        # A server that exits during startup (like llama-server rejecting a
        # bad profile flag) must propagate as LlamaServerError, and must not
        # be trusted even if something else answers /health on the port.
        failing = os.path.join(self._tmp, "failing_server")
        with open(failing, "w") as f:
            f.write("#!/usr/bin/env python3\nimport sys\nsys.stderr.write('boom\\n')\nsys.exit(2)\n")
        os.chmod(failing, 0o755)

        # A foreign fake answers /health on the target port.
        import subprocess
        blocker = subprocess.Popen(
            [sys.executable, FAKE_SERVER, "--host", "127.0.0.1", "--port", "8091"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            time.sleep(0.5)
            c = LlamaCppController(
                server_binary=failing,
                model_path=os.path.join(self._tmp, "model.gguf"),
                shm_path=self.shm,
                profiles=default_profiles(),
                host="127.0.0.1",
                port=8091,
                startup_timeout=30.0,
                warm_budget=0,
                prewarm=False,
            )
            with self.assertRaises(Exception):  # LlamaServerError
                c.apply_profile(HardwareState.OPTIMISTIC)
            self.assertNotIn(HardwareState.OPTIMISTIC, c._pool)
            c.shutdown()
        finally:
            blocker.terminate()
            blocker.wait(timeout=5)


class PrewarmPriorityOrderTest(unittest.TestCase):
    def test_priorities_cover_all_degraded_states(self):
        # Pre-warm targets exclude OPTIMISTIC, which the controller treats via
        # previous-state bounce protection instead of a fixed priority slot.
        self.assertEqual(
            set(PREWARM_PRIORITY),
            set(HardwareState) - {HardwareState.OPTIMISTIC},
        )
        self.assertEqual(len(PREWARM_PRIORITY), len(set(PREWARM_PRIORITY)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
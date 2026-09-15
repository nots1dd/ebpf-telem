"""Integration: daemon --simulate drives the state byte; controller reacts.

Skips when the C daemon binary has not been built.
"""

import os
import signal
import subprocess
import sys
import tempfile
import unittest

from controller.shm_reader import StateReader
from test_controller import read_log, write_config
from util import REPO_ROOT, free_port, http_json, wait_until

DAEMON = os.path.join(REPO_ROOT, "daemon", "ebpf-telem-daemon")

SCENARIO = """\
# thermal 0 -> 4 -> 0 (contract section 4 example, extended for dwell cycles)
temp_c=85 throttle_reasons=0x20 sleep_ms=200
temp_c=86 throttle_reasons=0x20 sleep_ms=200
temp_c=87 throttle_reasons=0x20 sleep_ms=200
temp_c=88 throttle_reasons=0x20 sleep_ms=400
temp_c=60 throttle_reasons=0x0 sleep_ms=300
temp_c=59 throttle_reasons=0x0 sleep_ms=300
temp_c=58 throttle_reasons=0x0 sleep_ms=300
temp_c=57 throttle_reasons=0x0 sleep_ms=300
temp_c=56 throttle_reasons=0x0 sleep_ms=300
temp_c=55 throttle_reasons=0x0 sleep_ms=300
temp_c=54 throttle_reasons=0x0 sleep_ms=300
temp_c=53 throttle_reasons=0x0 sleep_ms=300
temp_c=52 throttle_reasons=0x0 sleep_ms=300
temp_c=51 throttle_reasons=0x0 sleep_ms=300
temp_c=50 throttle_reasons=0x0 sleep_ms=600
"""


@unittest.skipUnless(
    os.path.exists(DAEMON) and os.access(DAEMON, os.X_OK),
    "daemon binary not built",
)
class DaemonIntegrationTest(unittest.TestCase):
    def test_thermal_sequence_drives_controller(self):
        with tempfile.TemporaryDirectory() as td:
            shm_path = os.path.join(td, "state")
            telemetry_path = os.path.join(td, "telemetry.jsonl")
            scenario_path = os.path.join(td, "scenario.txt")
            log_path = os.path.join(td, "actions.log")
            with open(scenario_path, "w") as fh:
                fh.write(SCENARIO)

            proxy_port = free_port()
            ports = {name: free_port() for name in ("full", "reduced", "lowpower")}
            cfg_path = write_config(td, shm_path, proxy_port, ports)

            daemon = subprocess.Popen(
                [DAEMON, "--shm-path", shm_path,
                 "--telemetry-out", telemetry_path,
                 "--simulate", scenario_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            out = open(os.path.join(td, "controller.out"), "wb")
            controller = subprocess.Popen(
                [sys.executable, "-m", "controller.controller",
                 "--config", cfg_path, "--log-file", log_path,
                 "--telemetry-path", telemetry_path],
                cwd=REPO_ROOT, stdout=out, stderr=subprocess.DEVNULL,
            )
            try:
                self.assertTrue(
                    wait_until(
                        lambda: StateReader(shm_path).read() == 4, 30.0
                    ),
                    "state byte never reached THERMAL_THROTTLED",
                )
                self.assertTrue(
                    wait_until(
                        lambda: any(r.get("to") == 4 for r in read_log(log_path)),
                        15.0,
                    ),
                    "controller never acted on state 4",
                )
                self.assertTrue(
                    wait_until(
                        lambda: StateReader(shm_path).read() == 0, 30.0
                    ),
                    "state byte never returned to HEALTHY",
                )
                self.assertTrue(
                    wait_until(
                        lambda: any(r.get("to") == 0 and r.get("from") == 4
                                    for r in read_log(log_path)),
                        15.0,
                    ),
                    "controller never acted on the return to state 0",
                )
                records = read_log(log_path)
                to4 = [r for r in records if r.get("to") == 4]
                self.assertIn("proxy_repoint:lowpower", to4[0]["actions"])
                self.assertIn("admission:2", to4[0]["actions"])

                status, body = http_json(proxy_port, "/health", timeout=3.0)
                self.assertEqual(status, 200)
                self.assertEqual(body["stub_port"], ports["full"])
            finally:
                controller.send_signal(signal.SIGTERM)
                daemon.send_signal(signal.SIGTERM)
                self.assertEqual(controller.wait(timeout=20), 0)
                daemon.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()

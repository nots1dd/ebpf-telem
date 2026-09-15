import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

from controller.exclude_pids import read_exclude_pids
from controller.shm_writer import write_state
from util import REPO_ROOT, free_port, http_json, port_open, wait_until

POLICY_TOML = """
[policy]
state_profile = { HEALTHY = "full", CPU_CONTENTION = "full", VRAM_PRESSURE = "reduced", GPU_COMPUTE_CONTENDED = "full", THERMAL_THROTTLED = "lowpower" }
admission = { HEALTHY = -1, CPU_CONTENTION = -1, VRAM_PRESSURE = 2, GPU_COMPUTE_CONTENDED = 1, THERMAL_THROTTLED = 2 }
cpu_governor_enabled = true
cpu_governor_cores = 2
"""


def write_config(td: str, shm_path: str, proxy_port: int,
                 ports: dict[str, int]) -> str:
    cfg = f"""
[shm]
path = "{shm_path}"
poll_ms = 50
exclude_pid_file = "{os.path.join(td, "exclude-pids")}"

[server]
binary = "{sys.executable}"
model = "tests.stub_server"

[proxy]
listen_port = {proxy_port}
enabled = true

[pool]
startup_timeout_s = 15
min_action_interval_s = 0.2

[profiles.full]
port = {ports["full"]}
args = []

[profiles.reduced]
port = {ports["reduced"]}
args = []

[profiles.lowpower]
port = {ports["lowpower"]}
args = []
""" + POLICY_TOML
    path = os.path.join(td, "test.toml")
    with open(path, "w") as fh:
        fh.write(cfg)
    return path


def read_log(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class ControllerE2ETest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.shm_path = os.path.join(self.td.name, "state")
        self.log_path = os.path.join(self.td.name, "actions.log")
        self.exclude_path = os.path.join(self.td.name, "exclude-pids")
        self.proxy_port = free_port()
        self.ports = {name: free_port() for name in ("full", "reduced", "lowpower")}
        self.cfg_path = write_config(self.td.name, self.shm_path,
                                     self.proxy_port, self.ports)
        self.proc = None

    def tearDown(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self.td.cleanup()

    def start_controller(self, *extra: str) -> subprocess.Popen:
        out = open(os.path.join(self.td.name, "controller.out"), "ab")
        err = open(os.path.join(self.td.name, "controller.err"), "ab")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "controller.controller",
             "--config", self.cfg_path, "--log-file", self.log_path,
             "-v", *extra],
            cwd=REPO_ROOT, stdout=out, stderr=err,
        )
        return self.proc

    def proxy_served_by(self, port: int) -> bool:
        try:
            status, body = http_json(self.proxy_port, "/completion",
                                     {"prompt": "p", "n_predict": 3}, timeout=2.0)
            return status == 200 and body.get("stub_port") == port
        except OSError:
            return False

    def test_state_switching_and_idempotence(self):
        self.start_controller()
        self.assertTrue(
            wait_until(lambda: self.proxy_served_by(self.ports["full"]), 30.0),
            "proxy did not come up pointing at the full member",
        )

        pids = read_exclude_pids(self.exclude_path)
        self.assertEqual(len(pids), 3, "exclude file must list all pool members")
        for pid in pids:
            os.kill(pid, 0)

        write_state(self.shm_path, 2)
        self.assertTrue(
            wait_until(lambda: self.proxy_served_by(self.ports["reduced"]), 15.0),
            "proxy did not re-point to the reduced member on state 2",
        )
        records = read_log(self.log_path)
        to2 = [r for r in records if r.get("to") == 2]
        self.assertEqual(len(to2), 1)
        self.assertEqual(to2[0]["from"], 0)
        self.assertEqual(to2[0]["event"], "state_change")
        self.assertIn("admission:2", to2[0]["actions"])
        self.assertIn("proxy_repoint:reduced", to2[0]["actions"])
        self.assertIn("ts_ms", to2[0])
        self.assertIn("apply_ms", to2[0])

        write_state(self.shm_path, 2)
        time.sleep(1.0)
        records = read_log(self.log_path)
        self.assertEqual(len([r for r in records if r.get("to") == 2]), 1,
                         "same state re-read must be a no-op")

        write_state(self.shm_path, 0)
        self.assertTrue(
            wait_until(lambda: self.proxy_served_by(self.ports["full"]), 15.0),
            "proxy did not re-point back to the full member on state 0",
        )
        records = read_log(self.log_path)
        self.assertEqual(len([r for r in records if r.get("to") == 0
                              and r.get("from") == 2]), 1)

        self.proc.send_signal(signal.SIGTERM)
        self.assertEqual(self.proc.wait(timeout=20), 0)
        for port in self.ports.values():
            self.assertTrue(
                wait_until(lambda p=port: not port_open(p), 10.0),
                f"pool member on port {port} still listening after shutdown",
            )
        self.assertFalse(os.path.exists(self.exclude_path),
                         "exclude file must be removed on shutdown")

    def test_controller_tolerates_dead_member(self):
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", self.ports["reduced"]))
        blocker.listen(1)
        try:
            self.start_controller()
            self.assertTrue(
                wait_until(lambda: self.proxy_served_by(self.ports["full"]), 30.0),
                "proxy did not come up pointing at the full member",
            )
            write_state(self.shm_path, 2)
            time.sleep(1.5)
            records = read_log(self.log_path)
            to2 = [r for r in records if r.get("to") == 2]
            self.assertEqual(len(to2), 1)
            self.assertIn("member_unavailable:reduced", to2[0]["actions"])
            self.assertTrue(
                self.proxy_served_by(self.ports["full"]),
                "with reduced dead, proxy must keep serving the previous target",
            )
            self.proc.send_signal(signal.SIGTERM)
            self.assertEqual(self.proc.wait(timeout=20), 0)
        finally:
            blocker.close()

    def test_shutdown_restores_contained_processes(self):
        full = set(os.sched_getaffinity(0))
        if full != set(range(os.cpu_count() or 1)) or len(full) < 4:
            self.skipTest("needs an unrestricted multi-CPU affinity mask")
        self.start_controller()
        self.assertTrue(
            wait_until(lambda: self.proxy_served_by(self.ports["full"]), 30.0),
            "proxy did not come up pointing at the full member",
        )
        victim = subprocess.Popen(["yes"], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        try:
            victim_full = set(os.sched_getaffinity(victim.pid))
            time.sleep(0.2)
            write_state(self.shm_path, 1)
            self.assertTrue(
                wait_until(
                    lambda: set(os.sched_getaffinity(victim.pid)) != victim_full,
                    15.0,
                ),
                "busy victim was never contained on state 1",
            )
            contained_mask = set(os.sched_getaffinity(victim.pid))
            self.assertTrue(contained_mask < victim_full)
            records = read_log(self.log_path)
            to1 = [r for r in records if r.get("to") == 1]
            self.assertEqual(len(to1), 1)
            self.assertTrue(any(a.startswith("governor_pin:")
                                for a in to1[0]["actions"]))
            self.assertTrue(
                any(str(victim.pid) in a for a in to1[0]["actions"]
                    if a.startswith("governor_contain:")),
                f"victim pid missing from actions: {to1[0]['actions']}",
            )

            self.proc.send_signal(signal.SIGTERM)
            self.assertEqual(self.proc.wait(timeout=20), 0)
            self.assertEqual(
                set(os.sched_getaffinity(victim.pid)), victim_full,
                "contained victim must be restored when the controller exits "
                "while still in state 1",
            )
        finally:
            victim.kill()
            victim.wait(timeout=5)

    def test_recontain_catches_hog_started_after_state_entry(self):
        full = set(os.sched_getaffinity(0))
        if full != set(range(os.cpu_count() or 1)) or len(full) < 4:
            self.skipTest("needs an unrestricted multi-CPU affinity mask")
        self.start_controller()
        self.assertTrue(
            wait_until(lambda: self.proxy_served_by(self.ports["full"]), 30.0),
            "proxy did not come up pointing at the full member",
        )
        # enter state 1 with NO hog running: entry scan finds nothing
        write_state(self.shm_path, 1)
        self.assertTrue(
            wait_until(
                lambda: any(r.get("to") == 1 for r in read_log(self.log_path)),
                15.0),
            "state 1 was never applied",
        )
        # a hog that starts AFTER the entry must still be contained by the
        # periodic rescan
        victim = subprocess.Popen(["yes"], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        try:
            victim_full = set(os.sched_getaffinity(victim.pid))
            self.assertTrue(
                wait_until(
                    lambda: set(os.sched_getaffinity(victim.pid)) != victim_full,
                    20.0,
                ),
                "hog started after state-1 entry was never contained",
            )
            self.assertTrue(
                wait_until(
                    lambda: any(r.get("event") == "contain_refresh"
                                and victim.pid in r.get("pids", [])
                                for r in read_log(self.log_path)),
                    5.0,
                ),
                "no contain_refresh record for the late hog",
            )
        finally:
            victim.kill()
            victim.wait(timeout=5)

    def test_dry_run_spawns_nothing(self):
        write_state(self.shm_path, 2)
        self.start_controller("--dry-run")
        time.sleep(1.5)
        self.proc.send_signal(signal.SIGTERM)
        self.assertEqual(self.proc.wait(timeout=15), 0)

        records = read_log(self.log_path)
        to2 = [r for r in records if r.get("to") == 2]
        self.assertTrue(to2, "dry-run must still log the decided actions")
        self.assertIn("admission:2", to2[0]["actions"])
        self.assertIn("proxy_repoint:reduced", to2[0]["actions"])

        self.assertFalse(port_open(self.proxy_port),
                         "dry-run must not start the proxy")
        for name, port in self.ports.items():
            self.assertFalse(port_open(port),
                             f"dry-run must not spawn pool member {name}")
        self.assertFalse(os.path.exists(self.exclude_path),
                         "dry-run must not write the exclude-pid file")


if __name__ == "__main__":
    unittest.main()

import os
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace

from controller.exclude_pids import (
    read_exclude_pids,
    remove_exclude_pids,
    write_exclude_pids,
)
from controller.pool import WarmPool
from controller.profiles import Config, Profile
from util import REPO_ROOT, free_port, wait_until

POLICY = {
    "state_profile": {"HEALTHY": "full"},
    "admission": {"HEALTHY": -1},
    "cpu_governor_enabled": False,
    "cpu_governor_cores": 2,
}


def make_config() -> Config:
    return Config(
        shm_path="/dev/shm/ebpf-telem-test-exclude",
        shm_poll_ms=50,
        shm_exclude_pid_file="/dev/shm/ebpf-telem-test-exclude-pids",
        server_binary=sys.executable,
        server_model="tests.stub_server",
        proxy_listen_port=free_port(),
        proxy_enabled=False,
        pool_startup_timeout_s=15.0,
        pool_min_action_interval_s=0.1,
        profiles={
            "full": Profile("full", free_port(), ()),
            "reduced": Profile("reduced", free_port(), ()),
        },
        policy=POLICY,
    )


class ExcludePidFileTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.exclude_path = os.path.join(self.td.name, "exclude-pids")
        self.pool = WarmPool(make_config(), exclude_pid_file=self.exclude_path)

    def tearDown(self):
        self.pool.stop_all()
        self.td.cleanup()

    def test_written_with_pool_pids_after_spawn(self):
        self.pool.spawn_all()
        pids = read_exclude_pids(self.exclude_path)
        self.assertEqual(pids, set(self.pool.live_pids()))
        self.assertEqual(len(pids), 2)
        for pid in pids:
            os.kill(pid, 0)

    def test_removed_on_shutdown(self):
        self.pool.spawn_all()
        self.assertTrue(os.path.exists(self.exclude_path))
        self.pool.stop_all()
        self.assertFalse(os.path.exists(self.exclude_path))

    def test_updated_after_member_death(self):
        self.pool.spawn_all()
        victim = self.pool.members["reduced"]
        victim_pid = victim.proc.pid
        victim.proc.kill()
        victim.proc.wait(timeout=5)
        died = self.pool.check()
        self.assertEqual(died, ["reduced"])
        pids = read_exclude_pids(self.exclude_path)
        self.assertNotIn(victim_pid, pids)
        self.assertIn(self.pool.members["full"].proc.pid, pids)

    def test_respawn_republishes(self):
        self.pool.spawn_all()
        victim = self.pool.members["reduced"]
        old_pid = victim.proc.pid
        victim.proc.kill()
        victim.proc.wait(timeout=5)
        self.pool.check()
        self.assertTrue(self.pool.respawn("reduced"))
        pids = read_exclude_pids(self.exclude_path)
        self.assertEqual(len(pids), 2)
        self.assertNotIn(old_pid, pids)
        self.assertIn(victim.proc.pid, pids)

    def test_no_file_when_disabled(self):
        pool = WarmPool(make_config(), exclude_pid_file=None)
        try:
            pool.spawn_all()
            self.assertFalse(os.path.exists(self.exclude_path))
        finally:
            pool.stop_all()

    def test_pid_published_at_fork_before_health(self):
        slow = Profile("full", free_port(), ("--startup-delay", "2.5"))
        cfg = replace(make_config(),
                      profiles={"full": slow,
                                "reduced": Profile("reduced", free_port(), ())})
        self.pool.stop_all()
        self.pool = WarmPool(cfg, exclude_pid_file=self.exclude_path)
        spawner = threading.Thread(target=self.pool.spawn_all)
        spawner.start()
        try:
            self.assertTrue(wait_until(
                lambda: self.pool.members["full"].proc is not None, 10.0))
            member = self.pool.members["full"]
            self.assertFalse(member.healthy, "member is still starting up")
            pids = read_exclude_pids(self.exclude_path)
            self.assertIn(member.proc.pid, pids,
                          "PID must be published at fork time, before health")
            import socket
            with self.assertRaises(OSError):
                socket.create_connection(("127.0.0.1", member.port), timeout=0.3)
        finally:
            spawner.join(timeout=20)


class SpawnBehaviorTest(unittest.TestCase):
    def test_spawn_all_is_sequential_in_config_order(self):
        cfg = replace(make_config(), profiles={
            "full": Profile("full", free_port(), ("--startup-delay", "0.8")),
            "reduced": Profile("reduced", free_port(), ()),
            "lowpower": Profile("lowpower", free_port(), ()),
        })
        pool = WarmPool(cfg, exclude_pid_file=None)
        snapshots = []
        stop = threading.Event()

        def watcher():
            while not stop.is_set():
                snapshots.append((
                    {n: m.proc is not None for n, m in pool.members.items()},
                    {n: m.healthy for n, m in pool.members.items()},
                ))
                time.sleep(0.02)

        t = threading.Thread(target=watcher, daemon=True)
        t.start()
        try:
            pool.spawn_all()
        finally:
            stop.set()
            t.join(timeout=5)
        try:
            seen = {}
            for spawned, healthy in snapshots:
                for name in ("full", "reduced", "lowpower"):
                    if spawned[name] and name not in seen:
                        seen[name] = (spawned, healthy)
            self.assertEqual(list(seen), ["full", "reduced", "lowpower"],
                             "members must spawn in config order")
            self.assertTrue(seen["reduced"][1]["full"],
                            "reduced spawned before full was healthy")
            self.assertTrue(seen["lowpower"][1]["reduced"],
                            "lowpower spawned before reduced was healthy")
            self.assertTrue(all(m.healthy for m in pool.members.values()))
        finally:
            pool.stop_all()

    def test_crashing_member_fails_fast(self):
        cfg = replace(make_config(),
                      server_model="tests.nonexistent_module_xyz",
                      pool_startup_timeout_s=15.0)
        pool = WarmPool(cfg, exclude_pid_file=None)
        t0 = time.monotonic()
        try:
            pool.spawn_all()
        finally:
            pool.stop_all()
        elapsed = time.monotonic() - t0
        for m in pool.members.values():
            self.assertFalse(m.healthy)
            self.assertIsNotNone(m.proc.poll())
        self.assertLess(elapsed, 5.0,
                        "crashed members must fail fast, not wait the full timeout")


class AtomicWriteTest(unittest.TestCase):
    def test_concurrent_reads_never_see_partial_content(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "exclude-pids")
            set_a = {1001, 1002, 1003}
            set_b = {2001, 2002, 2003, 2004}
            errors = []
            stop = threading.Event()

            def writer():
                for i in range(300):
                    write_exclude_pids(path, set_a if i % 2 == 0 else set_b)
                stop.set()

            def reader():
                while not stop.is_set():
                    try:
                        with open(path) as fh:
                            content = fh.read()
                    except FileNotFoundError:
                        continue
                    try:
                        pids = {int(line) for line in content.splitlines()}
                    except ValueError:
                        errors.append(f"partial read: {content!r}")
                        return
                    if pids not in (set_a, set_b):
                        errors.append(f"torn read: {pids}")
                        return

            threads = [threading.Thread(target=writer)] + [
                threading.Thread(target=reader) for _ in range(3)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
            self.assertEqual(errors, [])
            leftovers = [f for f in os.listdir(td) if f.startswith(".exclude-pids.")]
            self.assertEqual(leftovers, [])

    def test_remove_missing_file_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            remove_exclude_pids(os.path.join(td, "nope"))


if __name__ == "__main__":
    unittest.main()

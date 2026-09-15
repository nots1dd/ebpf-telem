"""Warm pool of pre-spawned llama-server profile members (contract section 5)."""

import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from .exclude_pids import remove_exclude_pids, write_exclude_pids
from .profiles import Config, Profile, render_argv

STOP_TIMEOUT_S = 5.0


@dataclass
class PoolMember:
    name: str
    profile: Profile
    argv: list[str]
    proc: subprocess.Popen | None = None
    healthy: bool = False

    @property
    def port(self) -> int:
        return self.profile.port

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


class WarmPool:
    def __init__(self, cfg: Config, log: Callable[[str], None] = lambda msg: None,
                 exclude_pid_file: str | None = None) -> None:
        self.cfg = cfg
        self.log = log
        self.exclude_pid_file = exclude_pid_file
        self.members: dict[str, PoolMember] = {
            name: PoolMember(name, p, render_argv(cfg, p))
            for name, p in cfg.profiles.items()
        }
        self._active: str | None = None
        self._lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._published_pids: frozenset[int] | None = None

    def spawn_all(self) -> None:
        # Sequential, in config order: under VRAM pressure the allocation
        # order is deterministic, so the state-2-critical reduced member gets
        # its claim before lowpower (contract section 5).
        for m in self.members.values():
            self._spawn_one(m)
        self.publish_exclude_pids()

    def live_pids(self) -> list[int]:
        return sorted(m.proc.pid for m in self.members.values() if m.running())

    def publish_exclude_pids(self) -> None:
        if self.exclude_pid_file is None:
            return
        with self._publish_lock:
            pids = frozenset(self.live_pids())
            if pids == self._published_pids:
                return
            write_exclude_pids(self.exclude_pid_file, pids)
            self._published_pids = pids

    def _spawn_one(self, m: PoolMember) -> None:
        try:
            m.proc = subprocess.Popen(
                m.argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self.log(f"pool member {m.name} failed to spawn: {exc}")
            return
        # Contract 3a: publish at fork time, before the member grabs VRAM.
        self.publish_exclude_pids()
        m.healthy = self._wait_health(m)
        if not m.healthy:
            self.log(f"pool member {m.name} (port {m.port}) failed health check")

    def _wait_health(self, m: PoolMember) -> bool:
        deadline = time.monotonic() + self.cfg.pool_startup_timeout_s
        url = f"http://127.0.0.1:{m.port}/health"
        while time.monotonic() < deadline:
            if m.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return True
            except OSError:
                time.sleep(0.1)
        return False

    def is_alive(self, name: str) -> bool:
        m = self.members.get(name)
        return bool(m and m.healthy and m.running())

    def check(self) -> list[str]:
        died = []
        for m in self.members.values():
            if m.healthy and m.proc is not None and m.proc.poll() is not None:
                m.healthy = False
                died.append(m.name)
        if died:
            self.publish_exclude_pids()
        return died

    def respawn(self, name: str) -> bool:
        m = self.members[name]
        if m.running():
            return True
        m.healthy = False
        self._spawn_one(m)
        self.publish_exclude_pids()
        return m.healthy

    def set_active(self, name: str) -> None:
        with self._lock:
            self._active = name

    @property
    def active(self) -> str | None:
        with self._lock:
            return self._active

    def active_pid(self) -> int | None:
        with self._lock:
            name = self._active
        if name is None:
            return None
        m = self.members.get(name)
        return m.pid if m and m.running() else None

    def pids(self) -> dict[str, int | None]:
        return {name: m.pid for name, m in self.members.items()}

    def ports(self) -> dict[str, int]:
        return {name: m.port for name, m in self.members.items()}

    def stop_all(self) -> None:
        for m in self.members.values():
            if m.running():
                m.proc.terminate()
        deadline = time.monotonic() + STOP_TIMEOUT_S
        for m in self.members.values():
            if m.proc is None:
                continue
            remaining = deadline - time.monotonic()
            try:
                m.proc.wait(timeout=max(remaining, 0.1))
            except subprocess.TimeoutExpired:
                pass
        for m in self.members.values():
            if m.running():
                m.proc.kill()
                m.proc.wait()
        if self.exclude_pid_file is not None:
            remove_exclude_pids(self.exclude_pid_file)
            self._published_pids = None

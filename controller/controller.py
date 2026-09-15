"""Controller main loop (contract section 5)."""

import argparse
import json
import os
import signal
import sys
import threading
import time

from .governor import CPUGovernor
from .policy import AntiChurn, plan_for_state
from .pool import WarmPool
from .profiles import Config, load_config
from .proxy import Proxy
from .shm_reader import StateReader
from .states import HardwareState
from .telemetry import TelemetryTail

DEFAULT_TELEMETRY_PATH = "results/telemetry.jsonl"


class ActionLog:
    def __init__(self, path: str | None = None, verbose: bool = False) -> None:
        self._file = open(path, "a", buffering=1, encoding="utf-8") if path else None
        self.verbose = verbose
        self._lock = threading.Lock()

    def action(self, record: dict) -> None:
        line = json.dumps(record)
        with self._lock:
            print(line, flush=True)
            if self._file:
                self._file.write(line + "\n")

    def info(self, msg: str) -> None:
        if self.verbose:
            with self._lock:
                print(msg, file=sys.stderr, flush=True)

    def close(self) -> None:
        if self._file:
            self._file.close()


class Controller:
    def __init__(self, args: argparse.Namespace, cfg: Config) -> None:
        self.args = args
        self.cfg = cfg
        self.dry_run = args.dry_run
        self.log = ActionLog(args.log_file, args.verbose)
        self.reader = StateReader(args.shm_path or cfg.shm_path)
        self.telemetry = TelemetryTail(args.telemetry_path)
        self.antichurn = AntiChurn(cfg.pool_min_action_interval_s)
        self.governor = CPUGovernor(
            int(cfg.policy.get("cpu_governor_cores", 2)), telemetry=self.telemetry,
            contain_cpu_pct=float(cfg.policy.get("contain_cpu_pct", 50.0)),
        )
        self.pool: WarmPool | None = None
        self.proxy: Proxy | None = None
        self.exclude_pid_file = args.exclude_pid_file or cfg.shm_exclude_pid_file
        self.applied_state: HardwareState | None = None
        self.pinned_pid: int | None = None
        self.pin_cpus: list[int] = []
        self.contain_rescan_s = float(cfg.policy.get("contain_rescan_s", 3.0))
        self._last_contain_scan = 0.0
        self._stop = threading.Event()

    def request_stop(self, *_args) -> None:
        self._stop.set()

    def _protected_pids(self) -> set[int]:
        pids = {os.getpid(), 1}
        if self.pool is not None:
            pids.update(self.pool.live_pids())
        return pids

    def start(self) -> None:
        if self.dry_run:
            self.log.info("dry-run: deciding and logging only (no spawns, no OS actions)")
            return
        self.pool = WarmPool(self.cfg, log=self.log.info,
                             exclude_pid_file=self.exclude_pid_file)
        self.pool.spawn_all()
        dead = [n for n, m in self.pool.members.items() if not m.healthy]
        if dead:
            self.log.info(f"pool members not healthy after startup: {dead}")
        if self.cfg.proxy_enabled:
            self.proxy = Proxy(self.cfg.proxy_listen_port, log=self.log.info)
            self.proxy.start()
            self.log.info(f"proxy listening on :{self.proxy.port}")

    def stop(self) -> None:
        # Restore any governor mutations even when we exit while still in
        # state 1: contained processes and a pinned server must never stay
        # pinned after the controller is gone.
        if not self.dry_run:
            try:
                self.governor.restore(self.pinned_pid)
            except OSError as exc:
                self.log.info(f"governor shutdown restore failed: {exc}")
            self.pinned_pid = None
        if self.proxy is not None:
            self.proxy.stop()
        if self.pool is not None:
            self.pool.stop_all()
        self.log.close()

    def apply_state(self, state: HardwareState) -> None:
        prev = self.applied_state
        plan = plan_for_state(state, self.cfg.policy)
        t0 = time.monotonic()
        actions: list[str] = []

        if self.proxy is not None:
            self.proxy.set_admission(plan.admission)
        actions.append(f"admission:{plan.admission}")

        if self.pool is not None:
            member = self.pool.members.get(plan.profile)
            if member is not None and member.healthy and member.running():
                self.pool.set_active(plan.profile)
                if self.proxy is not None:
                    self.proxy.set_target(member.port)
            else:
                actions.append(f"member_unavailable:{plan.profile}")
        actions.append(f"proxy_repoint:{plan.profile}")

        governor_cfg_on = bool(self.cfg.policy.get("cpu_governor_enabled", False))
        contain_on = bool(self.cfg.policy.get("contain_enabled", True))
        if governor_cfg_on and plan.governor:
            if self.dry_run:
                cpus = self.governor.choose()
                actions.append("governor_pin:" + ",".join(map(str, cpus)))
                if contain_on:
                    would = self.governor.contain(cpus, self._protected_pids(),
                                                  dry_run=True)
                    if would:
                        actions.append(
                            "governor_contain:would:" + ",".join(map(str, would)))
            elif self.pool is not None:
                pid = self.pool.active_pid()
                if pid is not None:
                    try:
                        cpus = self.governor.apply(pid)
                        self.pinned_pid = pid
                        self.pin_cpus = cpus
                        actions.append("governor_pin:" + ",".join(map(str, cpus)))
                        if contain_on:
                            contained = self.governor.contain(
                                cpus, self._protected_pids())
                            self._last_contain_scan = time.monotonic()
                            if contained:
                                actions.append(
                                    "governor_contain:" + ",".join(map(str, contained)))
                    except OSError as exc:
                        self.log.info(f"governor apply failed for pid {pid}: {exc}")
        if governor_cfg_on and prev == HardwareState.CPU_CONTENTION and not plan.governor:
            if self.dry_run:
                actions.append("governor_restore")
            elif self.pinned_pid is not None or self.governor.contained_pids():
                try:
                    self.governor.restore(self.pinned_pid)
                    actions.append("governor_restore")
                except OSError as exc:
                    self.log.info(f"governor restore failed for pid {self.pinned_pid}: {exc}")
                self.pinned_pid = None

        apply_ms = (time.monotonic() - t0) * 1000.0
        self.log.action({
            "ts_ms": int(time.time() * 1000),
            "event": "state_change",
            "from": None if prev is None else int(prev),
            "to": int(state),
            "actions": actions,
            "apply_ms": round(apply_ms, 1),
        })
        self.applied_state = state

    def _maybe_recontain(self) -> None:
        # Containment normally runs once on state-1 entry, but a hog that
        # starts AFTER the entry would never be caught. While CPU_CONTENTION
        # stays active, rescan periodically; already-contained pids are
        # skipped by the governor, so this is cheap and idempotent.
        if self.dry_run or self.applied_state != HardwareState.CPU_CONTENTION:
            return
        if not self.cfg.policy.get("cpu_governor_enabled", False):
            return
        if not self.cfg.policy.get("contain_enabled", True):
            return
        if not self.pin_cpus or self.pool is None:
            return
        now = time.monotonic()
        if now - self._last_contain_scan < self.contain_rescan_s:
            return
        self._last_contain_scan = now
        new = self.governor.contain(self.pin_cpus, self._protected_pids())
        if new:
            self.log.action({
                "ts_ms": int(time.time() * 1000),
                "event": "contain_refresh",
                "pids": new,
            })

    def run(self) -> int:
        self.start()
        poll_s = self.cfg.shm_poll_ms / 1000.0
        while not self._stop.is_set():
            self.telemetry.poll()
            state = HardwareState(self.reader.read())
            if state != self.applied_state:
                if self.applied_state is None or self.antichurn.allow():
                    self.apply_state(state)
            self._maybe_recontain()
            if self.pool is not None:
                for name in self.pool.check():
                    self.log.action({
                        "ts_ms": int(time.time() * 1000),
                        "event": "member_died",
                        "profile": name,
                    })
            if self.args.once:
                break
            self._stop.wait(poll_s)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="controller.controller")
    parser.add_argument("--config", required=True, help="TOML config (profiles, pool, policy)")
    parser.add_argument("--shm-path", help="override state byte path")
    parser.add_argument("--exclude-pid-file",
                        help="override PID exclusion file path (contract section 3a)")
    parser.add_argument("--log-file", help="also append JSON action records to this file")
    parser.add_argument("--telemetry-path", default=DEFAULT_TELEMETRY_PATH,
                        help="daemon telemetry JSONL (for the CPU governor)")
    parser.add_argument("--dry-run", action="store_true",
                        help="decide and log actions but execute nothing")
    parser.add_argument("--once", action="store_true", help="one poll cycle then exit")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    ctl = Controller(args, cfg)
    signal.signal(signal.SIGINT, ctl.request_stop)
    signal.signal(signal.SIGTERM, ctl.request_stop)
    try:
        return ctl.run()
    finally:
        ctl.stop()


if __name__ == "__main__":
    sys.exit(main())

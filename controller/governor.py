"""CPU governor: pin the server to the least-loaded physical cores and contain
noisy same-UID processes to the complement set (contract section 5, item 3)."""

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Iterable, Sequence

SYSFS_CPU_ROOT = "/sys/devices/system/cpu"
CONTAIN_SAMPLE_WINDOW_S = 0.3
DEFAULT_CONTAIN_CPU_PCT = 50.0


def parse_sibling_list(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def read_topology(root: str = SYSFS_CPU_ROOT) -> list[frozenset[int]]:
    """Physical cores as sets of logical CPUs; each logical CPU is its own
    core when HT topology is absent."""
    cores: set[frozenset[int]] = set()
    base = Path(root)
    try:
        entries = list(base.glob("cpu[0-9]*"))
    except OSError:
        entries = []
    for entry in entries:
        suffix = entry.name[3:]
        if not suffix.isdigit():
            continue
        n = int(suffix)
        try:
            siblings = parse_sibling_list(
                (entry / "topology" / "thread_siblings_list").read_text()
            )
        except (OSError, ValueError):
            siblings = {n}
        cores.add(frozenset(siblings or {n}))
    if not cores:
        cores = {frozenset({n}) for n in range(os.cpu_count() or 1)}
    return sorted(cores, key=min)


def full_mask() -> set[int]:
    return set(range(os.cpu_count() or 1))


def set_affinity_all_threads(pid: int, mask: Collection[int],
                             proc_root: str = "/proc") -> set[int]:
    """sched_setaffinity is per-THREAD on Linux: apply the mask to every TID
    of the process. TIDs vanishing mid-iteration (ESRCH) and EPERM are
    tolerated. Threads created later inherit their creator's mask, so a
    one-time pass plus inheritance is sufficient. Returns the TIDs changed."""
    changed: set[int] = set()
    try:
        tids = sorted(int(e) for e in
                      os.listdir(os.path.join(proc_root, str(pid), "task"))
                      if e.isdigit())
    except OSError:
        return changed
    for tid in tids:
        try:
            os.sched_setaffinity(tid, mask)
        except OSError:
            continue
        changed.add(tid)
    return changed


def least_loaded_cores(
    cores: Collection[Collection[int]],
    busy: Sequence[float | None],
    n: int,
) -> list[int]:
    """Logical CPUs of the n physical cores with the lowest mean busy pct."""

    def load(core: Collection[int]) -> float:
        vals = [busy[c] for c in core if c < len(busy) and busy[c] is not None]
        return sum(vals) / len(vals) if vals else 0.0

    chosen = sorted(cores, key=lambda c: (load(c), min(c)))[: max(n, 0)]
    if not chosen:
        return []
    return sorted(set().union(*chosen))


@dataclass(frozen=True)
class ProcInfo:
    pid: int
    uid: int
    kernel_thread: bool
    cpu_pct: float


def select_contain_candidates(
    procs: Iterable[ProcInfo],
    *,
    self_uid: int,
    protected: Collection[int],
    threshold_pct: float,
) -> list[int]:
    protected = set(protected) | {1}
    return sorted(
        p.pid for p in procs
        if p.uid == self_uid
        and p.pid not in protected
        and not p.kernel_thread
        and p.cpu_pct > threshold_pct
    )


def _numeric_pids(proc_root: str) -> list[int]:
    try:
        return sorted(int(e) for e in os.listdir(proc_root) if e.isdigit())
    except OSError:
        return []


def _read_cpu_jiffies(proc_root: str, pid: int) -> int | None:
    try:
        with open(os.path.join(proc_root, str(pid), "stat")) as fh:
            text = fh.read()
        fields = text[text.rindex(")") + 2:].split()
        return int(fields[11]) + int(fields[12])  # utime + stime
    except (OSError, ValueError, IndexError):
        return None


def _read_uid(proc_root: str, pid: int) -> int | None:
    try:
        return os.stat(os.path.join(proc_root, str(pid))).st_uid
    except OSError:
        return None


def _is_kernel_thread(proc_root: str, pid: int) -> bool:
    try:
        with open(os.path.join(proc_root, str(pid), "cmdline"), "rb") as fh:
            return fh.read() == b""
    except OSError:
        return True


def _read_ppid(proc_root: str, pid: int) -> int | None:
    try:
        with open(os.path.join(proc_root, str(pid), "stat")) as fh:
            text = fh.read()
        return int(text[text.rindex(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def ancestor_pids(proc_root: str = "/proc", pid: int | None = None) -> set[int]:
    """The process and its whole parent chain up to PID 1. Used to keep
    containment away from the shell/harness/terminal that launched us."""
    pid = os.getpid() if pid is None else pid
    chain: set[int] = set()
    while pid and pid not in chain:
        chain.add(pid)
        if pid == 1:
            break
        ppid = _read_ppid(proc_root, pid)
        if ppid is None or ppid == 0:
            break
        pid = ppid
    return chain


def scan_proc_cpu(proc_root: str = "/proc",
                  window_s: float = CONTAIN_SAMPLE_WINDOW_S) -> list[ProcInfo]:
    """CPU% per process from two /proc/<pid>/stat reads window_s apart."""
    clk_tck = os.sysconf("SC_CLK_TCK")
    first: dict[int, int] = {}
    for pid in _numeric_pids(proc_root):
        jiffies = _read_cpu_jiffies(proc_root, pid)
        if jiffies is not None:
            first[pid] = jiffies
    time.sleep(window_s)
    out = []
    for pid, start in first.items():
        end = _read_cpu_jiffies(proc_root, pid)
        uid = _read_uid(proc_root, pid)
        if end is None or uid is None:
            continue
        cpu_pct = 100.0 * (end - start) / clk_tck / window_s
        out.append(ProcInfo(pid, uid, _is_kernel_thread(proc_root, pid), cpu_pct))
    return out


class CPUGovernor:
    def __init__(self, n_cores: int, sysfs_root: str = SYSFS_CPU_ROOT,
                 telemetry=None, contain_cpu_pct: float = DEFAULT_CONTAIN_CPU_PCT,
                 proc_root: str = "/proc",
                 contain_window_s: float = CONTAIN_SAMPLE_WINDOW_S) -> None:
        self.n_cores = n_cores
        self.sysfs_root = sysfs_root
        self.telemetry = telemetry
        self.contain_cpu_pct = float(contain_cpu_pct)
        self.proc_root = proc_root
        self.contain_window_s = contain_window_s
        self.ancestors = ancestor_pids(proc_root)
        self._contained: dict[int, set[int]] = {}
        self._pinned: dict[int, set[int]] = {}

    def choose(self) -> list[int]:
        busy = self.telemetry.per_cpu_busy() if self.telemetry is not None else []
        return least_loaded_cores(read_topology(self.sysfs_root), busy, self.n_cores)

    def apply(self, pid: int) -> list[int]:
        cpus = self.choose()
        if cpus:
            # Record the main thread's prior mask for restore; per-thread
            # mask divergence is collapsed to the main mask on restore.
            if pid not in self._pinned:
                try:
                    self._pinned[pid] = set(os.sched_getaffinity(pid))
                except OSError:
                    self._pinned[pid] = full_mask()
            set_affinity_all_threads(pid, cpus, self.proc_root)
        return cpus

    def contain(self, reserved: Collection[int], protected: Collection[int],
                dry_run: bool = False) -> list[int]:
        """Restrict same-UID CPU hogs to the complement of the reserved cores."""
        complement = full_mask() - set(reserved)
        if not complement:
            return []
        candidates = select_contain_candidates(
            scan_proc_cpu(self.proc_root, self.contain_window_s),
            self_uid=os.geteuid(),
            protected=set(protected) | self.ancestors,
            threshold_pct=self.contain_cpu_pct,
        )
        contained = []
        for pid in candidates:
            if pid in self._contained:
                continue
            if dry_run:
                contained.append(pid)
                continue
            try:
                old_mask = set(os.sched_getaffinity(pid))
            except OSError:
                continue
            changed = set_affinity_all_threads(pid, complement, self.proc_root)
            if not changed:
                continue  # process vanished or untouchable (ESRCH, EPERM)
            self._contained[pid] = old_mask
            contained.append(pid)
        return sorted(contained)

    def restore(self, pid: int | None) -> None:
        if pid is not None:
            mask = self._pinned.pop(pid, full_mask())
            set_affinity_all_threads(pid, mask, self.proc_root)
        self.restore_contained()

    def restore_contained(self) -> None:
        for pid, old_mask in self._contained.items():
            set_affinity_all_threads(pid, old_mask, self.proc_root)
        self._contained.clear()

    def contained_pids(self) -> list[int]:
        return sorted(self._contained)

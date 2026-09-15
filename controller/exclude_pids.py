"""PID exclusion file for own-pool VRAM accounting (contract section 3a)."""

import os
import tempfile
from typing import Iterable

DEFAULT_EXCLUDE_PID_FILE = "/dev/shm/ebpf-telem-exclude-pids"


def write_exclude_pids(path: str, pids: Iterable[int]) -> None:
    """Atomically replace the file (temp file + rename in the same directory)."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".exclude-pids.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for pid in sorted(pids):
                fh.write(f"{pid}\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def remove_exclude_pids(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def read_exclude_pids(path: str) -> set[int]:
    """Tolerant reader mirroring the daemon: missing/malformed = empty set."""
    try:
        with open(path, encoding="utf-8") as fh:
            return {int(line) for line in fh if line.strip().isdigit()}
    except OSError:
        return set()

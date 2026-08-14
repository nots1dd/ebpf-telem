"""
Shared Memory Reader for the hardware state atom.

Maps the 1-byte shared memory file written by the Telemetry Daemon
and reads the current HardwareState atom. This module is runtime-agnostic:
the same reader is used by the llama.cpp controller, the benchmarks, and
any other consumer of the daemon's state byte.
"""

import mmap
import os
from enum import IntEnum
from typing import Optional


class HardwareState(IntEnum):
    OPTIMISTIC = 0
    CPU_CACHE_STARVED = 1
    GPU_L2_THRASHED = 2
    VRAM_SATURATED = 3
    GPU_THERMAL_THROTTLED = 4


DEFAULT_SHM_PATH = os.environ.get("EBPF_TELEM_SHM", "/dev/shm/ebpf-telem-state")


class ShmReader:
    def __init__(self, path: str = DEFAULT_SHM_PATH):
        self._path = path
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._available = False

    def open(self):
        """Open the shared memory file.

        If the file is missing or empty (daemon not running yet), the reader
        degrades gracefully: `read_state` will report OPTIMISTIC instead of
        raising.
        """
        try:
            self._fd = os.open(self._path, os.O_RDONLY)
            if os.fstat(self._fd).st_size < 1:
                os.close(self._fd)
                self._fd = None
                self._available = False
                return
            self._mm = mmap.mmap(self._fd, 1, mmap.MAP_SHARED, mmap.PROT_READ)
            self._available = True
        except FileNotFoundError:
            self._available = False

    def read_state(self) -> HardwareState:
        if self._mm is None:
            self.open()
        if not self._available or self._mm is None:
            return HardwareState.OPTIMISTIC
        self._mm.seek(0)
        raw = self._mm.read(1)
        if raw:
            try:
                return HardwareState(raw[0])
            except ValueError:
                return HardwareState.OPTIMISTIC
        return HardwareState.OPTIMISTIC

    def close(self):
        if self._mm:
            self._mm.close()
        if self._fd is not None:
            os.close(self._fd)

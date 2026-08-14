"""
Shared Memory Writer for the hardware state atom.

Used to simulate daemon state for benchmarks, tests, and standalone demos.
In production the C daemon (`daemon/src/shm.c`) is the writer; this Python
writer exists so the llama.cpp controller and the benchmark suite can drive
state transitions without the daemon running.
"""

import mmap
import os
from typing import Optional

from .shm_reader import DEFAULT_SHM_PATH, HardwareState


class ShmWriter:
    def __init__(self, path: str = DEFAULT_SHM_PATH):
        self._path = path
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None

    def open(self):
        """Create (if needed) and map the shared memory file for writing."""
        self._fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o666)
        size = os.fstat(self._fd).st_size
        if size < 1:
            os.ftruncate(self._fd, 1)
        self._mm = mmap.mmap(self._fd, 1, mmap.MAP_SHARED, mmap.PROT_WRITE)

    def write_state(self, state: HardwareState) -> HardwareState:
        if self._mm is None:
            self.open()
        self._mm.seek(0)
        self._mm.write(bytes([int(state)]))
        return state

    def close(self):
        if self._mm:
            self._mm.flush()
            self._mm.close()
        if self._fd is not None:
            os.close(self._fd)

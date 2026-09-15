"""Read-only mmap access to the daemon state byte (contract section 2)."""

import mmap
import os

DEFAULT_SHM_PATH = "/dev/shm/ebpf-telem-state"


class StateReader:
    def __init__(self, path: str = DEFAULT_SHM_PATH) -> None:
        self.path = path

    def read(self) -> int:
        try:
            fd = os.open(self.path, os.O_RDONLY)
            try:
                with mmap.mmap(fd, 1, access=mmap.ACCESS_READ) as mm:
                    value = mm[0]
            finally:
                os.close(fd)
        except (OSError, ValueError, IndexError):
            return 0
        return value if 0 <= value <= 4 else 0

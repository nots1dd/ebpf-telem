"""Simulation writer for the state byte (contract section 5)."""

import argparse
import mmap
import os
import sys
import time

from .shm_reader import DEFAULT_SHM_PATH


def write_state(path: str, state: int) -> None:
    if not 0 <= state <= 4:
        raise ValueError(f"state must be 0-4, got {state}")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(fd, 1)
        with mmap.mmap(fd, 1) as mm:
            mm[0] = state
            mm.flush()
    finally:
        os.close(fd)


def run_script(path: str, script_path: str) -> None:
    with open(script_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            state_s, sleep_s = line.split()
            write_state(path, int(state_s))
            time.sleep(int(sleep_s) / 1000.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="controller.shm_writer")
    parser.add_argument("--shm-path", default=DEFAULT_SHM_PATH)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--state", type=int, help="write once and exit")
    mode.add_argument("--script", help="replay 'STATE SLEEP_MS' lines")
    args = parser.parse_args(argv)
    if args.state is not None:
        write_state(args.shm_path, args.state)
    else:
        run_script(args.shm_path, args.script)
    return 0


if __name__ == "__main__":
    sys.exit(main())

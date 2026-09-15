#!/usr/bin/env python3
"""gpu_burn: GPU noise generator (VRAM holder + compute burner).

Contract (docs/INTERFACES.md section 7):
    gpu_burn.py --vram-mb M --matmul-size N --duty PCT --duration S
    --duration 0 = until SIGTERM. Prints READY on stdout once VRAM is held.
    Handles SIGTERM/SIGINT cleanly, frees GPU memory on exit.

Run with the torch venv interpreter: triton-env/bin/python.
This is the ONLY benchmarks/ file allowed non-stdlib deps (torch).
"""

import argparse
import signal
import sys
import time

_stop = False


def _on_signal(signum, frame):
    global _stop
    _stop = True


def main():
    ap = argparse.ArgumentParser(
        description="GPU noise generator: holds VRAM and/or burns SM compute "
                    "at a duty cycle. Prints READY when running.")
    ap.add_argument("--vram-mb", type=int, default=0,
                    help="MB of VRAM to allocate and hold (default 0)")
    ap.add_argument("--matmul-size", type=int, default=0,
                    help="NxN matmul size for compute burn; 0 = no compute "
                         "(default 0)")
    ap.add_argument("--duty", type=float, default=100.0,
                    help="duty cycle percent for compute burn (default 100)")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="seconds to run; 0 = until SIGTERM (default 0)")
    args = ap.parse_args()

    if args.vram_mb <= 0 and args.matmul_size <= 0:
        ap.error("at least one of --vram-mb / --matmul-size must be > 0")
    if not 0 < args.duty <= 100:
        ap.error("--duty must be in (0, 100]")

    import torch
    if not torch.cuda.is_available():
        print("gpu_burn: CUDA not available", file=sys.stderr)
        return 1

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    dev = torch.device("cuda")
    holder = None
    if args.vram_mb > 0:
        # uint8 allocation of exactly M MB; touch it so it is resident.
        holder = torch.empty(args.vram_mb * 1024 * 1024, dtype=torch.uint8,
                             device=dev)
        holder.fill_(1)
        torch.cuda.synchronize()

    a = b = None
    if args.matmul_size > 0:
        n = args.matmul_size
        # half precision: Turing tensor cores, maximal heat per iteration
        a = torch.randn(n, n, dtype=torch.float16, device=dev)
        b = torch.randn(n, n, dtype=torch.float16, device=dev)
        torch.matmul(a, b)  # warmup, also materializes cublas workspace
        torch.cuda.synchronize()

    print("READY", flush=True)

    deadline = (time.monotonic() + args.duration) if args.duration > 0 else None
    duty = args.duty / 100.0

    if a is None:
        # pure VRAM-hold mode
        while not _stop and (deadline is None or time.monotonic() < deadline):
            time.sleep(0.1)
    else:
        while not _stop and (deadline is None or time.monotonic() < deadline):
            t0 = time.monotonic()
            torch.matmul(a, b)
            torch.cuda.synchronize()
            iter_s = time.monotonic() - t0
            if duty < 1.0:
                sleep_s = iter_s * (1.0 - duty) / duty
                # sleep in slices so SIGTERM stays responsive
                end = time.monotonic() + sleep_s
                while not _stop and time.monotonic() < end:
                    time.sleep(min(0.05, end - time.monotonic()))

    # free GPU memory on exit
    del holder, a, b
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())

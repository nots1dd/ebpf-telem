"""
Noise Injector.

Creates controlled hardware noise to simulate real-world conditions:
- Cache thrashing: Spawns threads that continuously access large arrays
- VRAM saturation: Allocates and fills large GPU tensors
- Thermal stress: Runs compute-intensive kernels to heat the GPU
"""

import torch
import multiprocessing
import time
import os
from typing import Callable, Optional


def _cache_thrasher(stop_event: multiprocessing.Event, intensity: float = 1.0):
    import ctypes
    size = int(64 * 1024 * 1024 * intensity)
    arr = (ctypes.c_char * size)()
    while not stop_event.is_set():
        for i in range(0, size, 4096):
            _ = arr[i]


def _vram_consumer(stop_event: multiprocessing.Event, target_gb: float = 4.0):
    tensors = []
    elem_count = int(target_gb * 1024 * 1024 * 1024 / 2)
    try:
        chunk = 256 * 1024 * 1024
        while not stop_event.is_set():
            remaining = chunk
            while remaining > 0 and not stop_event.is_set():
                n = min(remaining, chunk)
                tensors.append(torch.randn(n, device="cuda", dtype=torch.float16))
                remaining -= n
            time.sleep(0.1)
    except torch.cuda.OutOfMemoryError:
        pass
    finally:
        del tensors
        torch.cuda.empty_cache()


def _thermal_stressor(stop_event: multiprocessing.Event):
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    while not stop_event.is_set():
        torch.mm(a, b)
        torch.cuda.synchronize()


class NoiseInjector:
    def __init__(self):
        self._processes: list = []
        self._stop_events: list = []

    def start_cache_thrash(self, intensity: float = 1.0):
        stop = multiprocessing.Event()
        p = multiprocessing.Process(target=_cache_thrasher, args=(stop, intensity), daemon=True)
        p.start()
        self._processes.append(p)
        self._stop_events.append(stop)

    def start_vram_saturation(self, target_gb: float = 4.0):
        stop = multiprocessing.Event()
        p = multiprocessing.Process(target=_vram_consumer, args=(stop, target_gb), daemon=True)
        p.start()
        self._processes.append(p)
        self._stop_events.append(stop)

    def start_thermal_stress(self):
        stop = multiprocessing.Event()
        p = multiprocessing.Process(target=_thermal_stressor, args=(stop,), daemon=True)
        p.start()
        self._processes.append(p)
        self._stop_events.append(stop)

    def stop_all(self):
        for stop in self._stop_events:
            stop.set()
        for p in self._processes:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self._processes.clear()
        self._stop_events.clear()

    def make_scenario_fn(self, scenario: str) -> Callable:
        def fn(action: str):
            if action == "start":
                if scenario == "cache_thrash":
                    self.start_cache_thrash()
                elif scenario == "vram_saturation":
                    self.start_vram_saturation()
                elif scenario == "thermal_stress":
                    self.start_thermal_stress()
            elif action == "stop":
                self.stop_all()
        return fn

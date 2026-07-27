"""
Metrics Collector.

Reads NVML for GPU temperature, clock speeds, and power draw
during benchmark runs for correlation with latency data.
"""

import time
import threading
import json
from typing import List, Dict, Any, Optional


class MetricsCollector:
    def __init__(self, poll_interval_ms: int = 50):
        self._poll_interval_ms = poll_interval_ms
        self._samples: List[Dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self):
        self._stop_event.clear()
        self._samples.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _poll_loop(self):
        while not self._stop_event.is_set():
            sample = {
                "timestamp_ns": time.perf_counter_ns(),
            }

            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                sample["gpu_temp_c"] = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                sample["gpu_sm_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
                sample["gpu_mem_clock_mhz"] = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                try:
                    sample["gpu_power_mw"] = pynvml.nvmlDeviceGetPowerUsage(handle)
                except Exception:
                    pass
            except ImportError:
                sample["gpu_temp_c"] = 0
                sample["gpu_sm_clock_mhz"] = 0
            except Exception:
                pass

            self._samples.append(sample)
            self._stop_event.wait(self._poll_interval_ms / 1000.0)

    def get_samples(self) -> List[Dict[str, Any]]:
        return self._samples

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self._samples, f, indent=2)

    def get_temp_summary(self) -> Dict[str, float]:
        temps = [s.get("gpu_temp_c", 0) for s in self._samples if "gpu_temp_c" in s]
        if not temps:
            return {}
        return {
            "min": min(temps),
            "max": max(temps),
            "mean": sum(temps) / len(temps),
        }

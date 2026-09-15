from enum import IntEnum


class HardwareState(IntEnum):
    HEALTHY = 0
    CPU_CONTENTION = 1
    VRAM_PRESSURE = 2
    GPU_COMPUTE_CONTENDED = 3
    THERMAL_THROTTLED = 4

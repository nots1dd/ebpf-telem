"""Pure state -> ActionPlan mapping plus anti-churn (contract section 5)."""

import time
from dataclasses import dataclass
from typing import Any, Mapping

from .states import HardwareState


@dataclass(frozen=True)
class ActionPlan:
    profile: str
    admission: int
    governor: bool


def plan_for_state(state: int, policy: Mapping[str, Any]) -> ActionPlan:
    hw = HardwareState(state)
    profile = str(policy["state_profile"][hw.name])
    admission = int(policy["admission"][hw.name])
    governor = (
        hw == HardwareState.CPU_CONTENTION
        and bool(policy.get("cpu_governor_enabled", False))
    )
    return ActionPlan(profile=profile, admission=admission, governor=governor)


class AntiChurn:
    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = float(min_interval_s)
        self._last: float | None = None

    def allow(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if self._last is not None and now - self._last < self.min_interval_s:
            return False
        self._last = now
        return True

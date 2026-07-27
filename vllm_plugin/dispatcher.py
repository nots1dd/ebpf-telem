"""
Adaptive Dispatcher.

Reads the hardware state from shared memory at Transformer layer boundaries
and dispatches execution to the appropriate pre-compiled Triton kernel.
"""

import torch
import time
import logging
from typing import Optional

from .shm_reader import ShmReader, HardwareState

logger = logging.getLogger(__name__)


class AdaptiveDispatcher:
    def __init__(self, shm_path: str = None):
        self._reader = ShmReader(shm_path) if shm_path else ShmReader()
        self._reader.open()
        self._current_state = HardwareState.OPTIMISTIC
        self._transition_count = 0
        self._last_transition_time = time.monotonic()

    def dispatch_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        IS_CAUSAL: bool = False,
    ) -> torch.Tensor:
        new_state = self._reader.read_state()

        if new_state != self._current_state:
            self._transition_count += 1
            elapsed = time.monotonic() - self._last_transition_time
            logger.info(
                "State transition %d: %s -> %s (after %.3fs)",
                self._transition_count,
                self._current_state.name,
                new_state.name,
                elapsed,
            )
            self._current_state = new_state
            self._last_transition_time = time.monotonic()

        from triton_kernels import get_kernel_for_state
        return get_kernel_for_state(
            self._current_state,
            Q=Q, K=K, V=V,
            IS_CAUSAL=IS_CAUSAL,
        )

    @property
    def current_state(self) -> HardwareState:
        return self._current_state

    @property
    def transition_count(self) -> int:
        return self._transition_count

    def shutdown(self):
        self._reader.close()

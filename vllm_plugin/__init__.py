"""
vLLM Adaptive Attention Plugin.

Integrates the Triton kernel portfolio with vLLM's attention backend system.
Reads the hardware state atom from shared memory and dispatches to the
appropriate pre-compiled kernel at each Transformer layer boundary.
"""

from .dispatcher import AdaptiveDispatcher
from .shm_reader import ShmReader

__all__ = ["AdaptiveDispatcher", "ShmReader"]

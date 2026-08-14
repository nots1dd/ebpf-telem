"""
Adaptive controller for llama.cpp.

Replaces the old vLLM `AdaptiveDispatcher`. The vLLM design read the SHM byte
at every Transformer layer boundary and swapped Triton kernels in nanoseconds;
llama.cpp cannot do that -- its kernels are compiled into the binary, and its
engine knobs (offload depth, threads, flash attention, KV cache type, ...) are
startup-only. This controller therefore applies a state change by **restarting
`llama-server` with the argument profile for the new state**.

Flow:

    SHM byte  ->  ShmReader  ->  state change?
                                        |
                                        v
                       restart llama-server with profile[state].to_args()
                                        |
                                        v
                       wait for /health before returning control

Because a model reload takes ~1-3s (more on disk-constrained systems), a
transition is a coarse operation compared to vLLM's kernel swap. Tune the
daemon's dwell filters (config.toml) so states are sticky, or the controller
will churn. See docs/llama_cpp_plugin.md and docs/vllm_vs_llamacpp.md.
"""

import logging
import os
import subprocess
import threading
import time
from typing import Dict, Optional

from .client import LlamaCppClient, LlamaServerError
from .profiles import LlamaCppProfile, default_profiles, profile_for_state
from .shm_reader import DEFAULT_SHM_PATH, HardwareState, ShmReader

logger = logging.getLogger(__name__)


class LlamaCppController:
    def __init__(
        self,
        server_binary: str,
        model_path: str,
        shm_path: str = DEFAULT_SHM_PATH,
        profiles: Optional[Dict[HardwareState, LlamaCppProfile]] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        poll_interval: float = 0.5,
        startup_timeout: float = 120.0,
        server_log_path: Optional[str] = None,
    ):
        self._server_binary = server_binary
        self._model_path = model_path
        self._profiles = profiles or default_profiles()
        self._host = host
        self._port = port
        self._poll_interval = poll_interval
        self._startup_timeout = startup_timeout
        self._server_log_path = server_log_path

        self._shm_path = shm_path
        self._reader = ShmReader(shm_path)
        self._client = LlamaCppClient(host=host, port=port)

        self._proc: Optional[subprocess.Popen] = None
        self._current_state: Optional[HardwareState] = None
        self._transition_count = 0
        self._restart_count = 0
        self._last_transition_ts = time.monotonic()
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def start(self):
        """Apply the profile for the *current* SHM state (spawns the server)."""
        self._reader.open()
        state = self._reader.read_state()
        self.apply_profile(state)

    def run(self, stop_event: Optional[threading.Event] = None):
        """Poll SHM and apply a new profile whenever the state changes.

        Blocks until `stop_event` is set (or forever if none is given).
        Use a daemon thread + `shutdown()` for signal-driven control.
        """
        stop_event = stop_event or threading.Event()
        while not stop_event.is_set():
            state = self._reader.read_state()
            if state != self._current_state:
                self.apply_profile(state)
            stop_event.wait(self._poll_interval)

    def shutdown(self):
        with self._lock:
            self._stop_server()
            self._reader.close()

    # -- state application -------------------------------------------------

    def apply_profile(self, state: HardwareState):
        with self._lock:
            profile = profile_for_state(state, self._profiles)
            logger.info(
                "Applying profile %s for state %s (transition %d)",
                profile.name, state.name, self._transition_count + 1,
            )
            self._stop_server()
            self._spawn_server(profile)
            self._current_state = state
            self._transition_count += 1
            self._last_transition_ts = time.monotonic()
            logger.info(
                "llama-server restarted with profile %s; state=%s "
                "(transitions=%d, restarts=%d)",
                profile.name, state.name, self._transition_count, self._restart_count,
            )

    # -- server management -------------------------------------------------

    def _spawn_server(self, profile: LlamaCppProfile):
        args = [self._server_binary] + profile.to_args(
            self._model_path, host=self._host, port=self._port
        )
        logger.debug("exec: %s", " ".join(args))
        self._proc = subprocess.Popen(
            args,
            stdout=self._server_log_path and open(self._server_log_path, "ab") or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._restart_count += 1

        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise LlamaServerError(
                    f"llama-server exited during startup (rc={self._proc.returncode}) "
                    f"for profile {profile.name}; check {self._server_log_path or 'server log'}"
                )
            if self._client.health():
                return
            time.sleep(0.5)

        raise LlamaServerError(
            f"llama-server did not become healthy within {self._startup_timeout:.0f}s "
            f"for profile {profile.name}"
        )

    def _stop_server(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    # -- introspection -----------------------------------------------------

    def read_state(self) -> HardwareState:
        """Read the current byte from shared memory (does not apply it)."""
        return self._reader.read_state()

    def wait_state(self, state: HardwareState, timeout: float = 30.0) -> bool:
        """Block until the controller is running the given state.

        Used by tests/benchmarks to synchronize on a simulated SHM write
        without racing the background poll loop.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._current_state == state and self.is_running:
                return True
            time.sleep(0.1)
        return False

    @property
    def current_state(self) -> Optional[HardwareState]:
        return self._current_state

    @property
    def transition_count(self) -> int:
        return self._transition_count

    @property
    def restart_count(self) -> int:
        return self._restart_count

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def last_transition_age(self) -> float:
        return time.monotonic() - self._last_transition_ts

    @property
    def shm_path(self) -> str:
        return self._shm_path

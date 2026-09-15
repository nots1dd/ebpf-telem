"""
Adaptive controller for llama.cpp.

Replaces the old vLLM `AdaptiveDispatcher`. The vLLM design read the SHM byte
at every Transformer layer boundary and swapped Triton kernels in nanoseconds;
llama.cpp cannot do that -- its kernels are compiled into the binary, and its
engine knobs (offload depth, threads, flash attention, KV cache type, ...) are
startup-only.

The first generation of this controller applied a state change by **killing and
restarting `llama-server`** on a single fixed port. A model reload costs ~1-3s
of dead server per transition, and a bounce (enter/exit/enter) costs two.

This generation avoids the restart by keeping a **budgeted warm pool**: one
`llama-server` per `HardwareState`, each bound to its own port. A transition is
a *pointer swap* -- the controller re-binds its client to the pool member for
the target state (~0ms when already warm) instead of respawning the process. A
cold member is spawned lazily the first time its state is visited, and the
controller pre-warms likely-next states in the background so repeated
transitions do not pay the model-load cost. Memory is bounded by
`warm_budget` (concurrent standby servers besides the active one), so the pool
does not blow up VRAM/RAM on large models.

Flow:

    SHM byte -> ShmReader -> state change?
                                      |
                                      v
                  pool[state] alive? --yes--> re-bind client (0ms)
                                      |
                                      no
                                      v
                        spawn llama-server on its port (~1-3s)
                                      |
                                      v
                        re-bind client, pre-warm next state in background

See docs/llama_cpp_plugin.md and docs/vllm_vs_llamacpp.md.
"""

import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from .client import LlamaCppClient, LlamaServerError
from .profiles import LlamaCppProfile, default_profiles, profile_for_state
from .shm_reader import DEFAULT_SHM_PATH, HardwareState, ShmReader

logger = logging.getLogger(__name__)

# States the daemon can actually report (vs. inert CUPTI stubs). Used to order
# background pre-warm candidates: likely-degraded states before exotic ones.
PREWARM_PRIORITY: List[HardwareState] = [
    HardwareState.CPU_CACHE_STARVED,
    HardwareState.GPU_L2_THRASHED,
    HardwareState.VRAM_SATURATED,
    HardwareState.GPU_THERMAL_THROTTLED,
]


@dataclass
class _PoolMember:
    """One live `llama-server`, bound to one state's dedicated port."""

    state: HardwareState
    profile: LlamaCppProfile
    port: int
    proc: subprocess.Popen
    client: LlamaCppClient
    spawned_at: float
    last_used_at: float
    spawns: int = 1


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
        warm_budget: int = 2,
        prewarm: bool = True,
    ):
        self._server_binary = server_binary
        self._model_path = model_path
        self._profiles = profiles or default_profiles()
        self._host = host
        self._port = port
        self._poll_interval = poll_interval
        self._startup_timeout = startup_timeout
        self._server_log_path = server_log_path
        self._warm_budget = max(0, warm_budget)
        self._clamp_budget_to_vram()
        self._prewarm = prewarm

        self._shm_path = shm_path
        self._reader = ShmReader(shm_path)
        # Placeholder target; re-bound to the active pool member on every
        # activation so consumers never retarget.
        self._client = LlamaCppClient(host=host, port=port)

        # state -> live server
        self._pool: Dict[HardwareState, _PoolMember] = {}
        self._active: Optional[_PoolMember] = None
        self._previous_state: Optional[HardwareState] = None
        self._current_state: Optional[HardwareState] = None
        self._transition_count = 0
        self._restart_count = 0
        self._repoint_count = 0
        self._spawn_count = 0
        self._last_transition_ts = time.monotonic()

        self._state_lock = threading.Lock()
        self._spawn_lock = threading.Lock()
        self._prewarm_inflight = False
        self._prewarm_stop = threading.Event()

    # -- lifecycle ---------------------------------------------------------

    def _clamp_budget_to_vram(self):
        """Reduce `warm_budget` so the pool can fit on the GPU.

        Every resident `llama-server` fully offloads the model weights plus a
        KV/cache allowance to VRAM. If the requested budget exceeds what the
        device can physically hold (e.g. budget=4 on a 4 GiB card), the last
        spawn OOMs at startup (cudaMalloc) and is thrown away as rc=1. Clamp
        to the largest budget the free VRAM supports rather than failing late.
        """
        if not self._model_path:
            return
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            if out.returncode != 0:
                return
            free_mib = int(out.stdout.strip().splitlines()[0].strip())
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return
        try:
            model_mib = os.path.getsize(self._model_path) / (1024 * 1024)
        except OSError:
            model_mib = 256.0
        # Weights + per-member KV/unified cache/CUDA context estimate.
        est_server_mib = max(model_mib, 256.0) + 512.0
        vram_budget = max(0, int(free_mib / est_server_mib) - 1)
        if vram_budget < self._warm_budget:
            logger.warning(
                "VRAM fits at most %d llama-servers (~%.0f MiB free, "
                "~%.0f MiB/server); clamping warm_budget %d -> %d",
                vram_budget + 1, free_mib, est_server_mib,
                self._warm_budget, vram_budget,
            )
            self._warm_budget = vram_budget

    def start(self):
        """Apply the profile for the *current* SHM state (spawns the server)."""
        self._reader.open()
        state = self._reader.read_state()
        self.apply_profile(state)

    def run(self, stop_event: Optional[threading.Event] = None):
        """Poll SHM and switch to a different pool member on state change.

        Blocks until `stop_event` is set (or forever if none is given).
        Use a daemon thread + `shutdown()` for signal-driven control.
        """
        stop_event = stop_event or threading.Event()
        while not stop_event.is_set():
            state = self._reader.read_state()
            if state != self._current_state:
                try:
                    self.apply_profile(state)
                except LlamaServerError:
                    logger.warning(
                        "failed to apply %s state; "
                        "retrying on next poll (transition %d)",
                        state.name, self._transition_count, exc_info=True,
                    )
            stop_event.wait(self._poll_interval)
        self._prewarm_stop.set()

    def shutdown(self):
        with self._state_lock:
            for member in list(self._pool.values()):
                self._stop_member(member)
            self._pool.clear()
            self._active = None
            self._current_state = None
            self._prewarm_stop.set()
            self._reader.close()
        # Give an in-flight background pre-warm a moment to observe the stop
        # flag, then stop anything it managed to spawn before settling.
        for _ in range(4):
            if not self._prewarm_inflight:
                break
            time.sleep(0.05)
        with self._spawn_lock:
            for member in list(self._pool.values()):
                if not self._alive(member):
                    continue
                self._stop_member(member)
            self._pool.clear()

    # -- state application -------------------------------------------------

    def apply_profile(self, state: HardwareState):
        with self._state_lock:
            self._previous_state = self._current_state

            # Warm path: never block behind a background pre-warm that holds
            # _spawn_lock. If the member for this state is already up, switch
            # to it immediately.
            member = self._pool.get(state)
            if member is not None and self._alive(member):
                mode = "warm repoint"
            else:
                with self._spawn_lock:
                    member = self._pool.get(state)
                    if member is None or not self._alive(member):
                        member = self._spawn_member(state)
                        mode = "cold spawn"
                    else:
                        mode = "warm repoint"
                if member is None:
                    raise LlamaServerError(
                        f"failed to spawn llama-server for state {state.name}"
                    )

            self._activate(member)
            self._current_state = state
            self._transition_count += 1
            self._last_transition_ts = time.monotonic()

            logger.info(
                "activated profile %s for state %s (transition %d, %s)",
                member.profile.name, state.name, self._transition_count, mode,
            )
            self._maybe_prewarm(state)

    # -- pool management ---------------------------------------------------

    def _spawn_member(self, state: HardwareState) -> Optional[_PoolMember]:
        """Start a `llama-server` for `state` on its dedicated port.

        Caller must hold `_spawn_lock`. Blocks until the member is healthy or
        the startup timeout elapses. Enforces `warm_budget` by evicting the
        least-recently-used non-active members once the pool overflows.
        """
        profile = profile_for_state(state, self._profiles)
        port = self._member_port(state)
        args = [self._server_binary] + profile.to_args(
            self._model_path, host=self._host, port=port
        )
        logger.debug("exec: %s", " ".join(args))
        try:
            proc = subprocess.Popen(
                args,
                stdout=self._server_log_path and open(self._server_log_path, "ab") or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as e:
            logger.error("cannot execute %s: %s", self._server_binary, e)
            return None
        self._restart_count += 1
        self._spawn_count += 1

        member = _PoolMember(
            state=state,
            profile=profile,
            port=port,
            proc=proc,
            client=LlamaCppClient(host=self._host, port=port),
            spawned_at=time.monotonic(),
            last_used_at=time.monotonic(),
        )

        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                raise LlamaServerError(
                    f"llama-server exited during startup (rc={rc}) "
                    f"for profile {profile.name}; check {self._server_log_path or 'server log'}"
                )
            if member.client.health():
                # Short settle so a server that is about to crash during
                # startup (bad flag, bind failure, model load abort) has a
                # chance to die before we trust it as a pool member.
                time.sleep(0.15)
                if proc.poll() is not None:
                    # Health was answered by some other process on this port,
                    # or our server just crashed. Either way, do not trust it.
                    raise LlamaServerError(
                        f"llama-server exited after /health on port {port} "
                        f"(rc={proc.poll()}) for profile {profile.name}"
                    )
                self._pool[state] = member
                self._evict_over_budget(protected=state)
                return member
            time.sleep(0.5)

        proc.kill()
        raise LlamaServerError(
            f"llama-server did not become healthy within {self._startup_timeout:.0f}s "
            f"for profile {profile.name}"
        )

    def _activate(self, member: _PoolMember):
        """Make `member` the active target; re-bind the public client to it."""
        member.last_used_at = time.monotonic()
        self._active = member
        self._client = member.client
        self._repoint_count += 1

    def _evict_over_budget(self, protected: Optional[HardwareState] = None):
        max_pool = self._warm_budget + 1
        while len(self._pool) > max_pool:
            idle = sorted(
                (m for m in self._pool.values()
                 if m is not self._active and self._alive(m)
                 and m.state != protected),
                # Evict from least sticky to most: higher rank (exotic/inert
                # states) goes first, LRU breaks ties; OPTIMISTIC/cpu_starved
                # (lowest rank) are kept longest.
                key=lambda m: (-self._eviction_rank(m.state), m.last_used_at),
            )
            if not idle:
                break
            victim = idle[0]
            logger.info("evicting idle %s member (pool over budget)", victim.state.name)
            self._stop_member(victim)
            self._pool.pop(victim.state, None)

    @staticmethod
    def _eviction_rank(state: HardwareState) -> int:
        """Lower numbers are evicted last (stickier).

        `OPTIMISTIC` and the first pre-warm priority (CPU_CACHE_STARVED) are
        kept longest -- they are the states a daemon most often oscillates
        between -- while exotic/inert states (L2/VRAM/CUPTI-stub, thermal)
        fall off first when the pool overflows.
        """
        if state == HardwareState.OPTIMISTIC:
            return -2
        if state == HardwareState.CPU_CACHE_STARVED:
            return -1
        for i, s in enumerate(PREWARM_PRIORITY):
            if s == state:
                return i
        return len(PREWARM_PRIORITY)

    def _stop_member(self, member: _PoolMember):
        if not member.proc:
            return
        proc = member.proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def _alive(self, member: _PoolMember) -> bool:
        return member.proc is not None and member.proc.poll() is None

    # -- pre-warm ----------------------------------------------------------

    def prewarm_state(self, state: HardwareState, timeout: float = 120.0) -> bool:
        """Best-effort block until a member for `state` is resident in the pool.

        Unlike `apply_profile`, this does NOT switch the active target -- it
        only fills a warm slot, mirroring what the daemon's dwell/warn window
        would trigger in production. Returns True if the member is ready.
        """
        member = self._pool.get(state)
        if member is not None and self._alive(member):
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._prewarm_stop.is_set():
                return False
            try:
                with self._spawn_lock:
                    member = self._pool.get(state)
                    if member is None or not self._alive(member):
                        spawned = self._spawn_member(state)
                        if spawned is None:
                            return False
                        logger.info(
                            "pre-warmed %s profile %s on port %d",
                            state.name, spawned.profile.name, spawned.port,
                        )
                        self._evict_over_budget(protected=state)
                        return True
                    return True
            except LlamaServerError:
                logger.warning(
                    "pre-warm of %s failed; retrying", state.name, exc_info=True,
                )
            time.sleep(1.0)
        return False

    def _maybe_prewarm(self, current: HardwareState):
        """Fill unused warm-budget slots in the background.

        Picks the state we just left first (bounce protection), then the
        remaining states in daemon-priority order.
        """
        if not self._prewarm or self._prewarm_inflight or self._prewarm_stop.is_set():
            return
        max_pool = self._warm_budget + 1
        if len(self._pool) >= max_pool:
            return
        candidates: List[HardwareState] = []
        if self._previous_state is not None and self._previous_state != current:
            candidates.append(self._previous_state)
        candidates += [
            s for s in PREWARM_PRIORITY
            if s != current and (self._previous_state is None or s != self._previous_state)
        ]
        target = next((s for s in candidates if s not in self._pool), None)
        if target is None:
            return

        self._prewarm_inflight = True

        def worker():
            try:
                with self._spawn_lock:
                    if target not in self._pool and not self._prewarm_stop.is_set():
                        member = self._spawn_member(target)
                        if member is not None:
                            logger.info(
                                "pre-warmed %s profile %s on port %d",
                                target.name, member.profile.name, member.port,
                            )
            except LlamaServerError:
                logger.warning("pre-warm of %s failed", target.name, exc_info=True)
            finally:
                self._prewarm_inflight = False

        threading.Thread(target=worker, name=f"prewarm-{target.name}", daemon=True).start()

    def _member_port(self, state: HardwareState) -> int:
        return self._port + int(state)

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
    def client(self) -> LlamaCppClient:
        """A client bound to the *active* pool member (never needs retargeting)."""
        return self._client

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
    def repoint_count(self) -> int:
        return self._repoint_count

    @property
    def spawn_count(self) -> int:
        return self._spawn_count

    @property
    def pool_size(self) -> int:
        return len(self._pool)

    @property
    def warm_budget(self) -> int:
        return self._warm_budget

    @property
    def is_running(self) -> bool:
        return self._active is not None and self._alive(self._active)

    @property
    def last_transition_age(self) -> float:
        return time.monotonic() - self._last_transition_ts

    @property
    def shm_path(self) -> str:
        return self._shm_path

    def pool_status(self) -> Dict[str, object]:
        now = time.monotonic()
        members = {
            state.name.lower(): {
                "state": state.name,
                "profile": m.profile.name,
                "port": m.port,
                "alive": self._alive(m),
                "age_s": round(now - m.spawned_at, 1),
                "idle_s": round(now - m.last_used_at, 1),
            }
            for state, m in sorted(
                self._pool.items(), key=lambda kv: int(kv[0])
            )
        }
        return {
            "budget": self._warm_budget,
            "active": self._active and self._active.state.name,
            "size": len(self._pool),
            "spawns": self._spawn_count,
            "repoints": self._repoint_count,
            "members": members,
        }
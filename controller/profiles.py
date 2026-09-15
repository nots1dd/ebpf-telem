"""TOML config loading and llama-server argv rendering (contract section 5)."""

import tomllib
from dataclasses import dataclass
from typing import Any

from .exclude_pids import DEFAULT_EXCLUDE_PID_FILE
from .shm_reader import DEFAULT_SHM_PATH


@dataclass(frozen=True)
class Profile:
    name: str
    port: int
    args: tuple[str, ...]


@dataclass(frozen=True)
class Config:
    shm_path: str
    shm_poll_ms: int
    shm_exclude_pid_file: str
    server_binary: str
    server_model: str
    proxy_listen_port: int
    proxy_enabled: bool
    pool_startup_timeout_s: float
    pool_min_action_interval_s: float
    profiles: dict[str, Profile]
    policy: dict[str, Any]


def load_config(path: str) -> Config:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    shm = data.get("shm", {})
    server = data.get("server", {})
    proxy = data.get("proxy", {})
    pool = data.get("pool", {})
    profiles = {
        name: Profile(name, int(p["port"]), tuple(str(a) for a in p.get("args", [])))
        for name, p in data.get("profiles", {}).items()
    }
    return Config(
        shm_path=str(shm.get("path", DEFAULT_SHM_PATH)),
        shm_poll_ms=int(shm.get("poll_ms", 100)),
        shm_exclude_pid_file=str(shm.get("exclude_pid_file", DEFAULT_EXCLUDE_PID_FILE)),
        server_binary=str(server["binary"]),
        server_model=str(server["model"]),
        proxy_listen_port=int(proxy.get("listen_port", 8100)),
        proxy_enabled=bool(proxy.get("enabled", True)),
        pool_startup_timeout_s=float(pool.get("startup_timeout_s", 30)),
        pool_min_action_interval_s=float(pool.get("min_action_interval_s", 2.0)),
        profiles=profiles,
        policy=data.get("policy", {}),
    )


def render_argv(cfg: Config, profile: Profile) -> list[str]:
    return [
        cfg.server_binary,
        "-m", cfg.server_model,
        "--port", str(profile.port),
        *profile.args,
    ]

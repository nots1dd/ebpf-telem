"""Web frontend server for ebpf-telem: drives demos/benchmarks, shows status.

Stdlib only. Binds 127.0.0.1 only. All subprocess commands are fixed templates
with int-validated parameters - no arbitrary command execution.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "web" / "static"
RESULTS_DIR = REPO_ROOT / "results"
WEB_RUNS_DIR = RESULTS_DIR / "web_runs"
CONFIG_PATH = REPO_ROOT / "config" / "ebpf-telem.toml"
SHM_STATE_PATH = "/dev/shm/ebpf-telem-state"
EXCLUDE_PIDS_PATH = "/dev/shm/ebpf-telem-exclude-pids"

DEFAULT_PORT = 8085
PROXY_PORT = 8100
STATIC_DEMO_PORT = 8130

STATE_NAMES = {
    0: "HEALTHY",
    1: "CPU_CONTENTION",
    2: "VRAM_PRESSURE",
    3: "GPU_COMPUTE_CONTENDED",
    4: "THERMAL_THROTTLED",
}

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
SCENARIOS_CACHE_TTL_S = 300.0

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


# ---------------------------------------------------------------- processes

def _iter_cmdlines():
    """Yield (pid, argv0_basename, full_cmdline) for all readable processes."""
    try:
        pids = [e for e in os.listdir("/proc") if e.isdigit()]
    except OSError:
        return
    for pid_s in pids:
        try:
            with open(f"/proc/{pid_s}/cmdline", "rb") as fh:
                parts = [p.decode("utf-8", "replace")
                         for p in fh.read().split(b"\0") if p]
        except OSError:
            continue
        if not parts:
            continue
        yield int(pid_s), os.path.basename(parts[0]), " ".join(parts)


def find_pids(*, basenames=(), substrings=()) -> list[int]:
    out = []
    for pid, base, cmd in _iter_cmdlines():
        if pid == os.getpid():
            continue
        if base in basenames or any(s in cmd for s in substrings):
            out.append(pid)
    return out


def port_open(port: int, timeout: float = 0.3) -> bool:
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def http_healthy(port: int, timeout: float = 0.5) -> bool:
    try:
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------- status

def read_state_byte() -> int | None:
    try:
        with open(SHM_STATE_PATH, "rb") as fh:
            value = fh.read(1)
        return value[0] if value else None
    except OSError:
        return None


def newest_telemetry_row() -> tuple[dict | None, str | None, float | None]:
    """Last complete JSONL row of the newest results/telemetry*.jsonl."""
    try:
        candidates = [p for p in RESULTS_DIR.glob("*telemetry*.jsonl")]
    except OSError:
        candidates = []
    if not candidates:
        return None, None, None
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    try:
        with open(newest, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            lines = fh.read().split(b"\n")
    except OSError:
        return None, newest.name, None
    for raw in reversed(lines):
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict):
            age = None
            if isinstance(row.get("ts_ms"), (int, float)):
                age = max(0.0, time.time() - row["ts_ms"] / 1000.0)
            return row, newest.name, age
    return None, newest.name, None


def gpu_info() -> dict:
    null = {"mem_used_mb": None, "temp_c": None}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return null
    if out.returncode != 0:
        return null
    try:
        used, temp = out.stdout.strip().split(",")[:2]
        return {"mem_used_mb": int(used.strip()), "temp_c": int(temp.strip())}
    except (ValueError, IndexError):
        return null


def pool_status() -> list[dict]:
    members = []
    try:
        with open(CONFIG_PATH, "rb") as fh:
            cfg = tomllib.load(fh)
        for name, p in cfg.get("profiles", {}).items():
            members.append((name, int(p["port"])))
    except (OSError, ValueError, KeyError):
        members = [("full", 8110), ("reduced", 8111), ("lowpower", 8112)]
    return [{"profile": name, "port": port, "healthy": http_healthy(port)}
            for name, port in members]


def build_status(run_manager) -> dict:
    state = read_state_byte()
    telemetry, telem_file, telem_age = newest_telemetry_row()
    return {
        "state": state,
        "state_name": STATE_NAMES.get(state) if state is not None else None,
        "daemon_running": bool(find_pids(basenames=("ebpf-telem-daemon",))),
        "controller_running": bool(find_pids(substrings=("controller.controller",))),
        "proxy_up": http_healthy(PROXY_PORT),
        "static_demo_up": port_open(STATIC_DEMO_PORT),
        "pool": pool_status(),
        "gpu": gpu_info(),
        "telemetry": telemetry,
        "telemetry_file": telem_file,
        "telemetry_age_s": telem_age,
        "run": run_manager.summary(),
    }


# ------------------------------------------------------------ run management

def tail_lines(path: Path, n: int) -> list[str]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 262144))
            data = fh.read()
    except OSError:
        return []
    lines = ANSI_RE.sub("", data.decode("utf-8", "replace")).splitlines()
    return lines[-n:]


# ------------------------------------------------------------------ verdicts

DEMO_ROW = re.compile(r"^\s{3}(\S.*?)\s{2,}(.*\S)\s*$")


def parse_verdict(kind: str | None, log_path: Path) -> dict | None:
    """Extract a structured verdict from a finished run's log."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return None
    if kind == "demo":
        overall = None
        rows = []
        in_board = False
        for line in text.splitlines():
            if "winner" in line and "STATIC" in line and "ADAPTIVE" in line:
                in_board = True
                continue
            if in_board and line.strip().startswith("----"):
                continue
            if in_board and line.strip().startswith("OVERALL:"):
                overall = line.strip()
                in_board = False
                continue
            if in_board:
                m = DEMO_ROW.match(line)
                if m:
                    rows.append({"phase": m.group(1), "result": m.group(2)})
        return {"overall": overall, "rows": rows} if overall else None
    # benchmark: parse the summary block
    out = {}
    m = re.search(r"SCENARIO: (\S+).*?primary=(\S+)", text)
    if m:
        out["scenario"], out["primary_metric"] = m.group(1), m.group(2)
    for arm in ("static", "adaptive"):
        m = re.search(
            rf"^{arm}\s+(\d+)\s+([\d.]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)",
            text, re.M)
        if m:
            out[arm] = {"n": int(m.group(1)), "availability": float(m.group(2)),
                        "tok_s": None if m.group(3) == "-" else float(m.group(3)),
                        "p50_ms": None if m.group(4) == "-" else float(m.group(4)),
                        "p99_ms": None if m.group(6) == "-" else float(m.group(6))}
    m = re.search(r"paired delta.*?: n=(\d+) mean=([-\d.]+) CI95=\[([-\d.]+), ([-\d.]+)\]",
                  text)
    if m:
        out["delta"] = {"n": int(m.group(1)), "mean": float(m.group(2)),
                        "ci95": [float(m.group(3)), float(m.group(4))]}
    m = re.search(r"Wilcoxon.*?: n=\d+ z=[-\d.]+ p=([\d.]+)", text)
    if m:
        out["wilcoxon_p"] = float(m.group(1))
    m = re.search(r"claim \(CI excludes 0\): (YES|no)", text)
    if m:
        out["claim_supported"] = m.group(1) == "YES"
    m = re.search(r"adaptive transitions total: (\d+)\s+dead-window total: ([\d.]+) ms",
                  text)
    if m:
        out["transitions"] = int(m.group(1))
        out["dead_ms"] = float(m.group(2))
    m = re.search(r"results written to (\S+)", text)
    if m:
        out["results_file"] = Path(m.group(1)).name
    return out or None


class RunManager:
    """One subprocess run at a time; the process gets its own process group."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._kind: str | None = None
        self._scenario: str | None = None
        self._started_at: float | None = None
        self._log_path: Path | None = None
        self._log_fh = None
        self._returncode: int | None = None
        self._verbosity = "normal"

    def summary(self) -> dict:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            verdict = None
            if not running and self._returncode is not None and self._log_path:
                verdict = parse_verdict(self._kind, self._log_path)
            return {
                "running": running,
                "kind": self._kind,
                "scenario": self._scenario,
                "started_at": self._started_at,
                "returncode": None if running else self._returncode,
                "log_file": self._log_path.name if self._log_path else None,
                "verbosity": self._verbosity,
                "verdict": verdict,
            }

    def start(self, kind: str, scenario: str | None, reps: int | None,
              duration: int | None, verbosity: str) -> Path:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("busy")
            WEB_RUNS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            label = f"{kind}_{scenario}_" if scenario else f"{kind}_"
            log_path = WEB_RUNS_DIR / f"{label}{stamp}.log"
            if kind == "demo":
                cmd = ["bash", "scripts/demo.sh"]
            else:
                cmd = ["bash", "scripts/run_benchmarks.sh", scenario]
                if reps is not None:
                    cmd += ["--reps", str(reps)]
                if duration is not None:
                    cmd += ["--duration", str(duration)]
            fh = open(log_path, "wb")
            proc = subprocess.Popen(
                cmd, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=fh,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            self._proc = proc
            self._kind = kind
            self._scenario = scenario
            self._started_at = time.time()
            self._log_path = log_path
            self._log_fh = fh
            self._returncode = None
            self._verbosity = verbosity
            threading.Thread(target=self._reap, args=(proc,), daemon=True).start()
            return log_path

    def _reap(self, proc: subprocess.Popen) -> None:
        rc = proc.wait()
        with self._lock:
            if proc is self._proc:
                self._returncode = rc
                if self._log_fh is not None:
                    self._log_fh.close()
                    self._log_fh = None

    def stop(self) -> bool:
        """SIGTERM the process group, escalating to SIGKILL after 5 s."""
        with self._lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return False
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return False

        def escalate():
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return
                time.sleep(0.2)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

        threading.Thread(target=escalate, daemon=True).start()
        return True

    def log_tail(self, n: int) -> list[str]:
        with self._lock:
            path = self._log_path
        return tail_lines(path, n) if path else []


# ------------------------------------------------------------------ recovery

RECOVER_SUBSTRINGS = ("gpu_burn.py", "controller.controller")
RECOVER_PORTS = [PROXY_PORT, 8110, 8111, 8112, 8113, STATIC_DEMO_PORT]


def recover_basenames() -> tuple[str, ...]:
    """Process basenames to kill on recovery. The server basename comes from
    [server] binary in the config so a repointed/differently-built binary is
    still found; falls back to the shipped default's basename."""
    names = {"cpu_hog", "ebpf-telem-daemon"}
    try:
        with open(CONFIG_PATH, "rb") as fh:
            cfg = tomllib.load(fh)
        names.add(os.path.basename(str(cfg["server"]["binary"])))
    except (OSError, ValueError, KeyError):
        names.add("llama-server")
    return tuple(sorted(names))


def recover() -> dict:
    pids = find_pids(basenames=recover_basenames(),
                     substrings=RECOVER_SUBSTRINGS)
    killed = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            killed.append(pid)
        except (ProcessLookupError, PermissionError):
            continue
    deadline = time.monotonic() + 3.0
    for pid in list(killed):
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    removed = []
    for path in (SHM_STATE_PATH, EXCLUDE_PIDS_PATH):
        try:
            os.unlink(path)
            removed.append(path)
        except FileNotFoundError:
            pass
        except OSError:
            pass
    time.sleep(0.5)
    ports = {str(p): (not port_open(p)) for p in RECOVER_PORTS}
    return {"killed": killed, "removed": removed, "ports_free": ports}


# ----------------------------------------------------------------- scenarios

_scenarios_cache: tuple[float, list[dict]] | None = None
_scenarios_lock = threading.Lock()


def list_scenarios() -> list[dict]:
    global _scenarios_cache
    with _scenarios_lock:
        if (_scenarios_cache is not None
                and time.monotonic() - _scenarios_cache[0] < SCENARIOS_CACHE_TTL_S):
            return _scenarios_cache[1]
        out = subprocess.run(
            [sys.executable, "-m", "benchmarks.runner", "--list"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip() or "runner --list failed")
        scenarios = []
        current = None
        for line in out.stdout.splitlines():
            m = re.match(r"^(\w+)\s+primary=(\S+)\s*$", line)
            if m:
                current = {"name": m.group(1), "primary": m.group(2),
                           "description": ""}
                scenarios.append(current)
            elif current is not None and line.startswith(" "):
                text = line.strip()
                if text:
                    current["description"] = (
                        current["description"] + " " + text).strip()
        _scenarios_cache = (time.monotonic(), scenarios)
        return scenarios


# ------------------------------------------------------------------- results

def results_index() -> list[dict]:
    out = []
    try:
        files = sorted(RESULTS_DIR.glob("*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return out
    for path in files:
        entry = {"file": path.name}
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            stats = data.get("stats", {})
            paired = stats.get("paired", {})
            primary = stats.get("primary_metric")
            preview = {"primary_metric": primary}
            for arm in ("static", "adaptive"):
                arm_stats = stats.get(arm) or {}
                if primary and primary in arm_stats:
                    preview[arm] = arm_stats[primary]
                preview[f"{arm}_availability"] = arm_stats.get("availability")
            preview["mean_delta"] = paired.get("mean_delta")
            preview["claim_supported"] = paired.get("claim_supported")
            entry.update(scenario=data.get("scenario"),
                         started_at=data.get("started_at"),
                         summary=preview)
        except (OSError, ValueError):
            entry.update(scenario=None, started_at=None, summary=None)
        out.append(entry)
    return out


def load_result_file(name: str) -> dict:
    if name != os.path.basename(name) or not name.endswith(".json") \
            or name.startswith("."):
        raise ValueError("invalid file name")
    path = RESULTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(name)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# -------------------------------------------------------------------- server

RUN_LOCK_MSG = "a run is already in progress"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    run_manager: RunManager = None  # set by serve()

    def log_message(self, *args) -> None:
        pass

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        ctype = CONTENT_TYPES.get(path.suffix)
        if ctype is None or not path.is_file():
            self._send_json({"error": "not found"}, 404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return {}
        if length <= 0:
            return {}
        try:
            obj = json.loads(self.rfile.read(min(length, 65536)))
        except ValueError:
            return {}
        return obj if isinstance(obj, dict) else {}

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&")
                      if "=" in p) if query else {}
        try:
            if path == "/":
                self._send_file(STATIC_DIR / "index.html")
            elif path.startswith("/static/"):
                name = path[len("/static/"):]
                if name != os.path.basename(name) or not name:
                    self._send_json({"error": "invalid path"}, 400)
                    return
                self._send_file(STATIC_DIR / name)
            elif path == "/api/status":
                self._send_json(build_status(self.run_manager))
            elif path == "/api/scenarios":
                try:
                    self._send_json({"scenarios": list_scenarios()})
                except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    self._send_json({"error": str(exc), "scenarios": []}, 502)
            elif path == "/api/run/status":
                verbose = params.get("verbose") == "1"
                n = 400 if verbose else 60
                info = self.run_manager.summary()
                info["log_tail"] = self.run_manager.log_tail(n)
                self._send_json(info)
            elif path == "/api/results":
                self._send_json({"results": results_index()})
            elif path.startswith("/api/results/"):
                name = path[len("/api/results/"):]
                try:
                    self._send_json(load_result_file(name))
                except ValueError:
                    self._send_json({"error": "invalid file name"}, 400)
                except FileNotFoundError:
                    self._send_json({"error": "not found"}, 404)
                except (OSError, ValueError):
                    self._send_json({"error": "unreadable result file"}, 500)
            else:
                self._send_json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as exc:  # the UI must always get JSON back
            self._send_json({"error": f"internal: {exc}"}, 500)

    def do_POST(self) -> None:
        path = self.path.partition("?")[0]
        try:
            if path == "/api/run":
                self._handle_run()
            elif path == "/api/run/stop":
                stopped = self.run_manager.stop()
                self._send_json({"stopped": stopped})
            elif path == "/api/recover":
                self._send_json(recover())
            else:
                self._send_json({"error": "not found"}, 404)
        except BrokenPipeError:
            pass
        except Exception as exc:
            self._send_json({"error": f"internal: {exc}"}, 500)

    def _handle_run(self) -> None:
        body = self._read_json_body()
        kind = body.get("kind")
        if kind not in ("demo", "benchmark"):
            self._send_json({"error": "kind must be 'demo' or 'benchmark'"}, 400)
            return
        verbosity = body.get("verbosity", "normal")
        if verbosity not in ("quiet", "normal", "verbose"):
            self._send_json({"error": "invalid verbosity"}, 400)
            return
        scenario = None
        reps = None
        duration = None
        if kind == "benchmark":
            scenario = body.get("scenario")
            try:
                valid = {s["name"] for s in list_scenarios()}
            except Exception:
                valid = set()
            if valid and scenario not in valid:
                self._send_json({"error": f"unknown scenario: {scenario}"}, 400)
                return
            try:
                if body.get("reps") is not None:
                    reps = int(body["reps"])
                    if not 1 <= reps <= 20:
                        raise ValueError
                if body.get("duration") is not None:
                    duration = int(body["duration"])
                    if not 1 <= duration <= 600:
                        raise ValueError
            except (TypeError, ValueError):
                self._send_json(
                    {"error": "reps must be 1-20, duration 1-600 (integers)"},
                    400)
                return
        try:
            log_path = self.run_manager.start(kind, scenario, reps, duration,
                                              verbosity)
        except RuntimeError:
            self._send_json({"error": RUN_LOCK_MSG}, 409)
            return
        except OSError as exc:
            self._send_json({"error": f"spawn failed: {exc}"}, 500)
            return
        self._send_json({"started": True, "log_file": log_path.name})


def serve(port: int = DEFAULT_PORT) -> None:
    manager = RunManager()
    handler = type("BoundHandler", (Handler,), {"run_manager": manager})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    print(f"ebpf-telem web UI on http://127.0.0.1:{port} (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if manager.summary()["running"]:
            manager.stop()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="web.server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    serve(args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

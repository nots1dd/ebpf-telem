"""Tail-reader for the daemon JSONL telemetry stream (contract section 3)."""

import json
from typing import Any


class TelemetryTail:
    """Follows an appended JSONL file; tolerant of a partial last line."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._offset = 0
        self._buf = b""
        self._latest: dict[str, Any] | None = None

    def poll(self) -> dict[str, Any] | None:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read()
                self._offset = fh.tell()
        except OSError:
            return self._latest
        if not chunk:
            return self._latest
        lines = (self._buf + chunk).split(b"\n")
        self._buf = lines.pop()
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except ValueError:
                continue
            if isinstance(obj, dict):
                self._latest = obj
        return self._latest

    def latest(self) -> dict[str, Any] | None:
        return self._latest

    def per_cpu_busy(self) -> list[float | None]:
        sample = self._latest or {}
        cpu = sample.get("cpu") or {}
        busy = cpu.get("per_cpu_busy_pct")
        return busy if isinstance(busy, list) else []

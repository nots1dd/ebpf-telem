"""
Minimal stdlib HTTP client for `llama-server`.

Only needs `urllib` -- no `openai`, no `requests`, no torch. Keeps the
llama.cpp consumer as light as the runtime it targets.

Supported endpoints (llama-server / OpenAI-compatible subset):
- GET  /health        -- is the model loaded and ready?
- POST /completion    -- raw text completion with server-side timings
"""

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class LlamaServerError(RuntimeError):
    pass


class LlamaCppClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8080,
        timeout: float = 10.0,
        retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self._base = f"http://{host}:{port}"
        self._timeout = timeout
        self._retries = retries
        self._retry_delay = retry_delay

    # -- endpoints ---------------------------------------------------------

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"{self._base}/health", timeout=self._timeout
            ) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def complete(self, prompt: str, n_predict: int = 128, **sampling: Any) -> Dict[str, Any]:
        """POST /completion and return the decoded JSON body.

        llama-server returns a `timings` object (prompt_ms, predicted_ms,
        prompt_n, predicted_n) that benchmarks use to compute tokens/sec
        without wall-clock measurement of a streaming socket.

        Transient connection failures (URLError, OSError -- connection
        refused, connection reset, "remote end closed connection", which
        llama-server produces while the controller restarts it) are retried
        `retries` times. HTTP-level errors are raised immediately: a 4xx/5xx
        response means the server is up but the request was rejected.
        """
        payload = {"prompt": prompt, "n_predict": n_predict, "stream": False}
        payload.update(sampling)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_err: Optional[Exception] = None
        for attempt in range(self._retries):
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                raise LlamaServerError(
                    f"llama-server /completion returned HTTP {e.code}: {e.read().decode('utf-8', 'replace')}"
                ) from e
            except (urllib.error.URLError, OSError) as e:
                last_err = e
                if attempt < self._retries - 1:
                    time.sleep(self._retry_delay)
        raise LlamaServerError(
            f"cannot reach llama-server at {self._base} after {self._retries} "
            f"attempts: {last_err}"
        ) from last_err

    def props(self) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self._base}/props", timeout=self._timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def timings_to_tokens_per_sec(timings: Optional[Dict[str, Any]]) -> Optional[float]:
    """Extract generation tokens/sec from a /completion `timings` object."""
    if not timings:
        return None
    predicted_ms = timings.get("predicted_ms", 0.0) or 0.0
    predicted_n = timings.get("predicted_n", 0) or 0
    if predicted_ms <= 0 or predicted_n <= 0:
        return None
    return predicted_n / (predicted_ms / 1000.0)

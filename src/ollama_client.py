"""Talk to the local Ollama server. Uses only the Python standard library."""
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass

from config import LLM_MODEL, OLLAMA_HOST, OLLAMA_TIMEOUT_S


class OllamaError(Exception):
    """Base class for every problem with the local model server."""


class OllamaUnavailable(OllamaError):
    """Ollama is not running or cannot be reached."""


class OllamaModelMissing(OllamaError):
    """Ollama is running, but the requested model has not been downloaded."""


@dataclass(frozen=True)
class OllamaStatus:
    running: bool
    model_ready: bool
    models: tuple = ()
    message: str = ""


def _with_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class OllamaClient:
    def __init__(self, host: str = OLLAMA_HOST, model: str = LLM_MODEL, timeout: int = OLLAMA_TIMEOUT_S):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, path: str, payload: dict | None = None, timeout: int | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.host + path,
            data=data,
            method="GET" if payload is None else "POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            lowered = detail.lower()
            if exc.code == 404 and ("not found" in lowered or "model" in lowered):
                raise OllamaModelMissing(
                    f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
                ) from exc
            raise OllamaError(f"Ollama returned an error (HTTP {exc.code}): {detail}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaError(
                "Ollama did not answer in time. The model may still be loading. Try again in a moment."
            ) from exc
        except OSError as exc:
            raise OllamaUnavailable(
                f"Cannot reach Ollama at {self.host}. Start the Ollama app, or run 'ollama serve'."
            ) from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama sent a response that could not be read.") from exc

    def list_models(self) -> list[str]:
        data = self._request("/api/tags", timeout=5)
        return [m.get("model") or m.get("name", "") for m in data.get("models", [])]

    def status(self) -> OllamaStatus:
        """Check the server and the model without raising, so the UI can show a clear status."""
        try:
            models = self.list_models()
        except OllamaUnavailable:
            return OllamaStatus(False, False, (), f"Ollama is not running at {self.host}.")
        except OllamaError as exc:
            return OllamaStatus(True, False, (), str(exc))

        installed = {_with_tag(name) for name in models}
        ready = _with_tag(self.model) in installed
        message = "Ready" if ready else f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
        return OllamaStatus(True, ready, tuple(models), message)

    def generate(self, prompt: str, temperature: float = 0.1) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 4096},
        }
        data = self._request("/api/generate", payload)
        text = (data.get("response") or "").strip()
        if not text:
            raise OllamaError("The model returned an empty response. Try rephrasing the question.")
        return text

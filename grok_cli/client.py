"""Minimal xAI Grok API HTTP/SSE client built on the Python standard library."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-3-mini"


class GrokConfigError(ValueError):
    """Raised when required client configuration is missing or invalid."""


class GrokAPIError(RuntimeError):
    """Raised when the Grok API returns an HTTP or network error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def load_dotenv(path: str | Path = ".env") -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a .env file without mutating os.environ."""
    env_path = Path(path)
    if not env_path.is_file():
        return {}

    parsed: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            parsed[key] = value
    return parsed


def resolve_api_key(explicit_key: str | None = None, env_path: str | Path = ".env") -> str:
    """Resolve the API key from explicit flag, environment variable, or .env file."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    env_val = os.environ.get("XAI_API_KEY", "").strip()
    if env_val:
        return env_val

    dotenv_val = load_dotenv(env_path).get("XAI_API_KEY", "").strip()
    if dotenv_val:
        return dotenv_val

    raise GrokConfigError(
        "Missing XAI_API_KEY. Set the XAI_API_KEY environment variable, add it to .env, or pass --api-key."
    )


def extract_error_message(body: bytes, fallback: str) -> str:
    """Extract a readable error string from a JSON or plain-text API error payload."""
    text = body.decode("utf-8", errors="replace").strip()
    if not text:
        return fallback
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text

    error = payload.get("error")
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"]
    if isinstance(error, str):
        return error
    if isinstance(payload.get("message"), str):
        return payload["message"]
    return text


def iter_sse_deltas(lines: Iterator[bytes]) -> Iterator[str]:
    """Yield incremental content deltas from an SSE response byte stream."""
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue

        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str) and content:
            yield content


class GrokClient:
    """Lightweight OpenAI-compatible client targeting the xAI Grok API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise GrokConfigError("API key must not be empty.")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _build_request(
        self,
        path: str,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
    ) -> urllib.request.Request:
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": "grok-terminal-kit/0.1.0",
        }
        data: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(url, data=data, headers=headers, method=method)

    def _open(self, request: urllib.request.Request) -> Any:
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp else b""
            detail = extract_error_message(body, str(exc.reason))
            raise GrokAPIError(
                f"API request failed ({exc.code}): {detail}",
                status_code=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            raise GrokAPIError(f"Network error contacting Grok API: {exc.reason}") from exc

    def list_models(self) -> list[dict[str, Any]]:
        """Return available model descriptors from GET /models."""
        request = self._build_request("models", method="GET")
        with self._open(request) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = payload.get("data")
        return models if isinstance(models, list) else []

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Execute a non-streaming POST /chat/completions call and return parsed JSON."""
        payload = self._chat_payload(messages, model, temperature, max_tokens, stream=False)
        request = self._build_request("chat/completions", method="POST", payload=payload)
        with self._open(request) as response:
            return json.loads(response.read().decode("utf-8"))

    def stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str = DEFAULT_MODEL,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield streamed text chunks from POST /chat/completions with stream=True."""
        payload = self._chat_payload(messages, model, temperature, max_tokens, stream=True)
        request = self._build_request("chat/completions", method="POST", payload=payload)
        with self._open(request) as response:
            yield from iter_sse_deltas(response)

    @staticmethod
    def _chat_payload(
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload

    @staticmethod
    def extract_reply_text(response_json: dict[str, Any]) -> str:
        """Extract assistant text from a non-streaming chat completion payload."""
        choices = response_json.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content")
        return content if isinstance(content, str) else ""

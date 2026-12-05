"""End-to-end tests for grok-terminal-kit using an in-process HTTP/SSE mock server."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from grok_cli.cli import main
from grok_cli.client import (
    GrokAPIError,
    GrokClient,
    GrokConfigError,
    iter_sse_deltas,
    load_dotenv,
    resolve_api_key,
)
from grok_cli.session import ChatSession


class _FakeStream(io.StringIO):
    """StringIO supporting isatty() for piped vs interactive CLI testing."""

    def __init__(self, initial_value: str = "", tty: bool = False) -> None:
        super().__init__(initial_value)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class _MockGrokHandler(BaseHTTPRequestHandler):
    recorded_requests: list[dict[str, object]] = []

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.headers.get("Authorization") != "Bearer test-secret-key":
            self._send_json(401, {"error": {"message": "Invalid API key"}})
            return

        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "grok-3-mini", "owned_by": "xai"},
                        {"id": "grok-3", "owned_by": "xai"},
                    ],
                },
            )
            return

        self._send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.headers.get("Authorization") != "Bearer test-secret-key":
            self._send_json(401, {"error": {"message": "Invalid API key"}})
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).recorded_requests.append(payload)

        if payload.get("model") == "bad-model":
            self._send_json(400, {"error": {"message": "Unknown model bad-model"}})
            return

        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"content": "Hello "}}]},
                {"choices": [{"delta": {"content": "from Grok!"}}]},
            ]
            for event in events:
                line = f"data: {json.dumps(event)}\n\n".encode("utf-8")
                self.wfile.write(line)
            self.wfile.write(b"data: [DONE]\n\n")
            return

        self._send_json(
            200,
            {
                "id": "chatcmpl-test",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Non-stream reply"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )


class GrokCLITests(unittest.TestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockGrokHandler)
        port = cls.server.server_port
        cls.base_url = f"http://127.0.0.1:{port}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        _MockGrokHandler.recorded_requests.clear()

    def test_dotenv_and_resolve_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text('# comment\nXAI_API_KEY="from-dotenv"\n', encoding="utf-8")

            loaded = load_dotenv(env_file)
            self.assertEqual(loaded["XAI_API_KEY"], "from-dotenv")

            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_api_key(env_path=env_file), "from-dotenv")
                self.assertEqual(resolve_api_key("explicit-key", env_path=env_file), "explicit-key")

            missing_file = Path(tmpdir) / "missing.env"
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(GrokConfigError):
                    resolve_api_key(env_path=missing_file)

    def test_iter_sse_deltas_ignores_comments_and_done(self) -> None:
        raw_lines = [
            b": keep-alive\n",
            b"\n",
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Part 1 "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Part 2"}}]}\n',
            b"data: [DONE]\n",
            b'data: {"choices":[{"delta":{"content":"Should not yield"}}]}\n',
        ]
        self.assertEqual("".join(iter_sse_deltas(iter(raw_lines))), "Part 1 Part 2")

    def test_client_streaming_and_errors(self) -> None:
        client = GrokClient(api_key="test-secret-key", base_url=self.base_url)
        models = client.list_models()
        self.assertEqual([m["id"] for m in models], ["grok-3-mini", "grok-3"])

        streamed = "".join(
            client.stream_chat_completion([{"role": "user", "content": "hi"}], model="grok-3-mini")
        )
        self.assertEqual(streamed, "Hello from Grok!")

        with self.assertRaises(GrokAPIError) as ctx:
            client.chat_completion([{"role": "user", "content": "hi"}], model="bad-model")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Unknown model bad-model", str(ctx.exception))

    def test_cli_ask_piped_stdin_and_save_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transcript = Path(tmpdir) / "out.md"
            stdin = _FakeStream("diff --git a/app.py b/app.py", tty=False)
            stdout = io.StringIO()
            stderr = io.StringIO()

            code = main(
                [
                    "ask",
                    "--api-key",
                    "test-secret-key",
                    "--base-url",
                    self.base_url,
                    "--system",
                    "Be brief",
                    "--save",
                    str(transcript),
                    "Review",
                    "this",
                ],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(code, 0)
            self.assertEqual(stdout.getvalue(), "Hello from Grok!\n")
            sent = _MockGrokHandler.recorded_requests[-1]
            self.assertEqual(sent["messages"][0], {"role": "system", "content": "Be brief"})
            self.assertIn("diff --git a/app.py b/app.py", sent["messages"][1]["content"])

            md = transcript.read_text(encoding="utf-8")
            self.assertIn("# Grok Chat Transcript (`grok-3-mini`)", md)
            self.assertIn("Hello from Grok!", md)

    def test_cli_ask_json_non_stream(self) -> None:
        stdin = _FakeStream("", tty=True)
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            [
                "ask",
                "--api-key",
                "test-secret-key",
                "--base-url",
                self.base_url,
                "--json",
                "Ping",
            ],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(code, 0)
        parsed = json.loads(stdout.getvalue())
        self.assertEqual(parsed["choices"][0]["message"]["content"], "Non-stream reply")

    def test_cli_chat_repl_slash_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "chat.md"
            stdin = _FakeStream(
                f"/model grok-3\nhello\n/save {save_path}\n/clear\n/exit\n",
                tty=True,
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            code = main(
                ["chat", "--api-key", "test-secret-key", "--base-url", self.base_url],
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(code, 0)
            out = stdout.getvalue()
            self.assertIn("Switched model to: grok-3", out)
            self.assertIn("Hello from Grok!", out)
            self.assertIn("Conversation history cleared.", out)
            self.assertEqual(_MockGrokHandler.recorded_requests[-1]["model"], "grok-3")
            self.assertIn("## Assistant\n\nHello from Grok!", save_path.read_text(encoding="utf-8"))

    def test_session_clear_retains_system_prompt(self) -> None:
        session = ChatSession(model="grok-3-mini", system_prompt="Always test")
        session.add_turn("q1", "a1")
        self.assertEqual(len(session.build_messages()), 3)
        session.clear()
        self.assertEqual(session.build_messages("q2"), [
            {"role": "system", "content": "Always test"},
            {"role": "user", "content": "q2"},
        ])


if __name__ == "__main__":
    unittest.main()

"""Command-line interface for grok-terminal-kit."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence, TextIO

from . import __version__
from .client import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    GrokAPIError,
    GrokClient,
    GrokConfigError,
    resolve_api_key,
)
from .session import ChatSession

REPL_HELP = """Commands:
  /help            Show this help message
  /model <id>      Switch model for subsequent turns
  /system <text>   Update system prompt
  /history         Print current conversation turns
  /save <path.md>  Export transcript to a Markdown file
  /clear           Clear conversation history
  /exit            Quit the chat session"""


def _build_common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--api-key", help="xAI API key (defaults to XAI_API_KEY env or .env)")
    common.add_argument(
        "--base-url",
        default=os.environ.get("XAI_BASE_URL", DEFAULT_BASE_URL),
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    common.add_argument(
        "--model",
        default=os.environ.get("GROK_MODEL", DEFAULT_MODEL),
        help=f"Model ID (default: {DEFAULT_MODEL})",
    )
    common.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    common.add_argument("--max-tokens", type=int, default=None, help="Maximum completion tokens")
    common.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds")
    return common


def build_parser() -> argparse.ArgumentParser:
    """Create the root CLI argument parser."""
    common = _build_common_parser()
    parser = argparse.ArgumentParser(
        prog="grok-cli",
        description="Zero-dependency CLI and chat workbench for the xAI Grok API.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", parents=[common], help="Send a single prompt")
    ask_parser.add_argument("prompt", nargs="*", help="Prompt text (can also read from stdin)")
    ask_parser.add_argument("--system", default=None, help="Optional system prompt")
    ask_parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")
    ask_parser.add_argument("--json", action="store_true", help="Print raw JSON API response")
    ask_parser.add_argument("--save", default=None, help="Save transcript to a Markdown file")

    chat_parser = subparsers.add_parser("chat", parents=[common], help="Start an interactive chat")
    chat_parser.add_argument("--system", default=None, help="Optional initial system prompt")
    chat_parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming")

    subparsers.add_parser("models", parents=[common], help="List available models")
    return parser


def _create_client(args: argparse.Namespace) -> GrokClient:
    api_key = resolve_api_key(args.api_key)
    return GrokClient(api_key=api_key, base_url=args.base_url, timeout=args.timeout)


def _compose_ask_prompt(prompt_words: list[str], stdin: TextIO) -> str:
    cli_prompt = " ".join(prompt_words).strip()
    piped_text = "" if stdin.isatty() else stdin.read().strip()

    if cli_prompt and piped_text:
        return f"{cli_prompt}\n\n```text\n{piped_text}\n```"
    return cli_prompt or piped_text


def _stream_or_complete(
    client: GrokClient,
    messages: list[dict[str, str]],
    args: argparse.Namespace,
    stdout: TextIO,
    force_no_stream: bool = False,
) -> tuple[str, dict[str, object] | None]:
    if args.no_stream or force_no_stream:
        response = client.chat_completion(
            messages=messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        reply = client.extract_reply_text(response)
        if not force_no_stream:
            stdout.write(reply + "\n")
            stdout.flush()
        return reply, response

    chunks: list[str] = []
    for chunk in client.stream_chat_completion(
        messages=messages,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    ):
        chunks.append(chunk)
        stdout.write(chunk)
        stdout.flush()
    stdout.write("\n")
    stdout.flush()
    return "".join(chunks), None


def _run_ask(args: argparse.Namespace, stdin: TextIO, stdout: TextIO, stderr: TextIO) -> int:
    prompt = _compose_ask_prompt(args.prompt, stdin)
    if not prompt:
        stderr.write("Error: provide a prompt argument or pipe text via stdin.\n")
        return 2

    client = _create_client(args)
    session = ChatSession(model=args.model, system_prompt=args.system)
    messages = session.build_messages(prompt)

    reply, raw_json = _stream_or_complete(
        client, messages, args, stdout, force_no_stream=bool(args.json)
    )
    if args.json and raw_json is not None:
        stdout.write(json.dumps(raw_json, indent=2, ensure_ascii=False) + "\n")
        stdout.flush()

    session.add_turn(prompt, reply)
    if args.save:
        saved_path = session.save_markdown(args.save)
        stderr.write(f"Saved transcript to {saved_path}\n")
    return 0


def _handle_slash_command(
    raw_input: str,
    session: ChatSession,
    args: argparse.Namespace,
    stdout: TextIO,
) -> bool:
    """Process a REPL slash command. Returns False when the session should exit."""
    parts = raw_input.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit"}:
        return False
    if cmd == "/help":
        stdout.write(REPL_HELP + "\n")
    elif cmd == "/clear":
        session.clear()
        stdout.write("Conversation history cleared.\n")
    elif cmd == "/model":
        if not arg:
            stdout.write(f"Current model: {session.model}\n")
        else:
            session.model = arg
            args.model = arg
            stdout.write(f"Switched model to: {session.model}\n")
    elif cmd == "/system":
        if not arg:
            stdout.write(f"System prompt: {session.system_prompt or '(none)'}\n")
        else:
            session.system_prompt = arg
            stdout.write("System prompt updated.\n")
    elif cmd == "/history":
        stdout.write(session.to_markdown())
    elif cmd == "/save":
        target = arg or "grok-session.md"
        saved_path = session.save_markdown(target)
        stdout.write(f"Saved transcript to {saved_path}\n")
    else:
        stdout.write(f"Unknown command: {cmd}. Type /help for available commands.\n")

    stdout.flush()
    return True


def _run_chat(args: argparse.Namespace, stdin: TextIO, stdout: TextIO, stderr: TextIO) -> int:
    client = _create_client(args)
    session = ChatSession(model=args.model, system_prompt=args.system)
    stdout.write(f"grok-cli interactive session (model: {session.model}). Type /help or /exit.\n")
    stdout.flush()

    while True:
        stdout.write("you> ")
        stdout.flush()
        line = stdin.readline()
        if not line:
            stdout.write("\n")
            break

        user_input = line.strip()
        if not user_input:
            continue
        if user_input.startswith("/"):
            if not _handle_slash_command(user_input, session, args, stdout):
                break
            continue

        messages = session.build_messages(user_input)
        stdout.write("grok> ")
        stdout.flush()
        try:
            reply, _ = _stream_or_complete(client, messages, args, stdout)
        except GrokAPIError as exc:
            stderr.write(f"\nError: {exc}\n")
            stderr.flush()
            continue

        session.add_turn(user_input, reply)
    return 0


def _run_models(args: argparse.Namespace, stdout: TextIO) -> int:
    client = _create_client(args)
    models = client.list_models()
    if not models:
        stdout.write("No models returned.\n")
        return 0
    for item in models:
        model_id = item.get("id", "<unknown>")
        owner = item.get("owned_by", "")
        suffix = f" ({owner})" if owner else ""
        stdout.write(f"- {model_id}{suffix}\n")
    stdout.flush()
    return 0


def main(
    argv: Sequence[str] | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entry point returning a standard process exit code."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "ask":
            return _run_ask(args, in_stream, out_stream, err_stream)
        if args.command == "chat":
            return _run_chat(args, in_stream, out_stream, err_stream)
        if args.command == "models":
            return _run_models(args, out_stream)
    except (GrokConfigError, GrokAPIError) as exc:
        err_stream.write(f"Error: {exc}\n")
        err_stream.flush()
        return 1
    return 0

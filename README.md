# grok-terminal-kit

A lightweight, zero-dependency Python CLI and interactive chat workbench for the xAI Grok API (`api.x.ai`).

## Features

- **Zero third-party runtime dependencies** — built purely on the Python 3.10+ standard library (`urllib`, `json`, `argparse`).
- **One-shot prompts & Unix piping** — run `grok-cli ask "..."` or pipe files/diffs directly via `stdin`.
- **Interactive multi-turn REPL** — `grok-cli chat` with slash commands (`/model`, `/system`, `/history`, `/save`, `/clear`, `/exit`).
- **Real-time SSE streaming** — incremental token streaming with automatic fallback to standard JSON responses.
- **Session Markdown export** — save any conversation cleanly to a `.md` transcript.
- **Model discovery** — query available models with `grok-cli models`.

## Requirements

- Python `3.10+`
- An xAI API key (`XAI_API_KEY`)

## Installation

Run directly from source without installing dependencies:

```bash
python3 -m grok_cli --help
```

Or install in editable mode to register the `grok-cli` command:

```bash
pip install -e .
```

## Quick Start

Set your API key via environment variable or a local `.env` file:

```bash
export XAI_API_KEY="your-xai-api-key"
```

### Single-shot question

```bash
python3 -m grok_cli ask "Explain Server-Sent Events in 3 bullet points."
```

### Pipe input from stdin

```bash
git diff | python3 -m grok_cli ask "Review this diff for potential bugs"
```

### Interactive chat session

```bash
python3 -m grok_cli chat --model grok-3-mini --system "You are a concise coding assistant."
```

Available slash commands inside `chat`:

| Command | Description |
| :--- | :--- |
| `/help` | Show available REPL commands |
| `/model <id>` | Switch the active model for subsequent turns |
| `/system <prompt>` | Update the system prompt |
| `/history` | Print the current conversation turns |
| `/save <path.md>` | Export the session transcript to Markdown |
| `/clear` | Clear conversation history (keeps system prompt) |
| `/exit` | Exit the chat session |

### List models & JSON output

```bash
python3 -m grok_cli models
python3 -m grok_cli ask --no-stream --json "Return 3 prime numbers"
```

## Configuration Flags

| Flag | Environment / Default | Description |
| :--- | :--- | :--- |
| `--api-key` | `XAI_API_KEY` | Override API key |
| `--base-url` | `XAI_BASE_URL` / `https://api.x.ai/v1` | Custom API base URL |
| `--model` | `GROK_MODEL` / `grok-3-mini` | Model identifier |
| `--temperature` | `0.7` | Sampling temperature |
| `--max-tokens` | `None` | Optional max completion tokens |
| `--timeout` | `60.0` | Request timeout in seconds |

## Running Tests

The test suite spins up an in-process HTTP/SSE mock server and requires no network access or API key:

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).

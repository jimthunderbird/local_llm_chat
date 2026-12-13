#!/usr/bin/env python3
"""A small pi-like coding agent for one repository, backed by qwen3.5:4b.

Usage:
    python code4b_cli.py <directory_of_repo>

The agent talks to the local Ollama model (qwen3.5:4b by default) through the
chat API with read/bash/edit/write tools. All tool paths are resolved inside
the supplied repository, and bash always runs with that repository as its
working directory. The conversation keeps a deliberately small context window:
old turns are dropped into a short memory note, tool output is truncated, reads
are line-limited, and compaction happens before every model call.

The interactive prompt uses the standard readline module, so the up/down arrow
keys move through previously asked questions.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:  # Up/down history in the interactive prompt.
    import readline  # noqa: F401
except ImportError:  # pragma: no cover - non-POSIX terminals
    readline = None

MODEL = os.environ.get("CODE4B_MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
if OLLAMA_HOST and not OLLAMA_HOST.startswith(("http://", "https://")):
    OLLAMA_HOST = f"http://{OLLAMA_HOST}"
OLLAMA_HOST = (OLLAMA_HOST or "http://127.0.0.1:11434").rstrip("/")

MODEL_NUM_CTX = int(os.environ.get("CODE4B_NUM_CTX", "16384"))
MODEL_NUM_PREDICT = int(os.environ.get("CODE4B_NUM_PREDICT", "4096"))
MAX_CONTEXT_CHARS = int(os.environ.get("CODE4B_MAX_CONTEXT_CHARS", "30000"))
MAX_TOOL_OUTPUT_CHARS = 4000
MAX_MESSAGE_CHARS = 8000
MAX_READ_LINES = 200
MAX_READ_CHARS = 12000
MAX_TOOL_ROUNDS = 40
MAX_TOOL_SEGMENTS = 3
DEFAULT_BASH_TIMEOUT = 60
MAX_BASH_TIMEOUT = 120
MAX_MEMORY_CHARS = 2000
MAX_TURNS = 12
MAX_TURN_MESSAGES = 20

# In interactive mode tool progress goes to the terminal (stdout). In
# non-interactive --question mode the server consumes stdout as the answer, so
# tool progress is routed to stderr instead.
TOOL_OUT = sys.stdout


def _tool_print(*args, **kwargs):
    print(*args, file=TOOL_OUT, **kwargs)

SYSTEM_PROMPT = """You are a pi-like coding agent. You work only inside the
repository at {repo}. Use the read, bash, edit, and write tools to inspect and
modify that repository; never operate on files outside it.

Keep the working context small at all times:
- Read only the files and line ranges needed for the current step.
- Prefer bounded searches such as `rg --max-count`, `rg --glob`, or a narrow
  path; always pass a short timeout to bash commands.
- Never dump whole large files, lockfiles, generated output, logs, or
  directories such as .git, node_modules, vendor, dist, build, and temp.
- Summarize tool output before moving on and avoid re-reading the same file.
- Make small, focused edits and verify them with targeted commands.
- When the task is done, answer the user directly with a concise summary.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a text file inside the repository. Returns numbered "
                "lines. Use offset/limit for a small window."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash command inside the repository. Use bounded "
                "searches and pass a short timeout."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Replace one unique occurrence of oldText with newText in a "
                "repository file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                    "replaceAll": {"type": "boolean"},
                },
                "required": ["path", "oldText", "newText"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a text file inside the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


class ToolError(RuntimeError):
    pass


def _resolve_path(repo: Path, value: str) -> Path:
    repo = repo.resolve()
    raw = str(value or "").strip()
    if not raw:
        raise ToolError("missing path")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = repo / path
    resolved = path.resolve()
    try:
        resolved.relative_to(repo)
    except ValueError as exc:
        raise ToolError(
            f"path is outside the repository: {raw}"
        ) from exc
    return resolved


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    head = max(1, limit * 2 // 3)
    tail = max(1, limit - head - 24)
    return f"{value[:head]}\n... [truncated] ...\n{value[-tail:]}"


def _tool_read(repo: Path, args: dict) -> str:
    path = _resolve_path(repo, args.get("path"))
    if not path.exists():
        raise ToolError(f"file does not exist: {args.get('path')}")
    if not path.is_file():
        raise ToolError(f"not a file: {args.get('path')}")
    try:
        offset = int(args.get("offset") or 1)
    except (TypeError, ValueError):
        offset = 1
    try:
        limit = int(args.get("limit") or MAX_READ_LINES)
    except (TypeError, ValueError):
        limit = MAX_READ_LINES
    offset = max(1, offset)
    limit = min(MAX_READ_LINES, max(1, limit))
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    lines = text.splitlines()
    selected = lines[offset - 1: offset - 1 + limit]
    if not selected and lines:
        return f"(no lines at offset {offset}; file has {len(lines)} lines)"
    numbered = [f"{index:>6}\t{line}" for index, line in enumerate(
        selected, start=offset
    )]
    body = "\n".join(numbered)
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS] + "\n... [truncated] ..."
    return body or "(empty file)"


def _tool_bash(repo: Path, args: dict) -> str:
    command = str(args.get("command") or "").strip()
    if not command:
        raise ToolError("bash requires a command")
    try:
        timeout = int(args.get("timeout") or DEFAULT_BASH_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_BASH_TIMEOUT
    timeout = min(MAX_BASH_TIMEOUT, max(1, timeout))
    try:
        completed = subprocess.run(
            ["/bin/bash", "-c", command],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"command timed out after {timeout}s") from exc
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    parts = []
    if completed.stdout.strip():
        parts.append(completed.stdout.rstrip())
    if completed.stderr.strip():
        parts.append("[stderr]\n" + completed.stderr.rstrip())
    if completed.returncode != 0:
        parts.append(f"[exit status {completed.returncode}]")
    return "\n".join(parts) or "(no output)"


def _tool_edit(repo: Path, args: dict) -> str:
    path = _resolve_path(repo, args.get("path"))
    old_text = str(args.get("oldText") or "")
    new_text = str(args.get("newText") or "")
    if not old_text:
        raise ToolError("edit requires oldText")
    if not path.is_file():
        raise ToolError(f"file does not exist: {args.get('path')}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    count = text.count(old_text)
    if count == 0:
        raise ToolError("oldText was not found in the file")
    if count > 1 and not args.get("replaceAll"):
        raise ToolError(
            f"oldText appears {count} times; provide a longer unique "
            "snippet or set replaceAll to true"
        )
    updated = text.replace(old_text, new_text) if args.get("replaceAll") \
        else text.replace(old_text, new_text, 1)
    try:
        path.write_text(updated, encoding="utf-8")
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    return f"edited {args.get('path')} ({count if args.get('replaceAll') else 1} replacement(s))"


def _tool_write(repo: Path, args: dict) -> str:
    path = _resolve_path(repo, args.get("path"))
    content = str(args.get("content") or "")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise ToolError(str(exc)) from exc
    return f"wrote {len(content)} characters to {args.get('path')}"


def execute_tool(repo: Path, name: str, args: dict) -> str:
    handlers = {
        "read": _tool_read,
        "bash": _tool_bash,
        "edit": _tool_edit,
        "write": _tool_write,
    }
    handler = handlers.get(name)
    if handler is None:
        raise ToolError(f"unknown tool: {name}")
    if not isinstance(args, dict):
        raise ToolError("tool arguments must be an object")
    return handler(repo, args)


def _message_chars(message: dict) -> int:
    total = len(str(message.get("content") or ""))
    calls = message.get("tool_calls")
    if calls:
        try:
            total += len(json.dumps(calls))
        except (TypeError, ValueError):
            total += 200
    return total


def _remember_dropped(memory: str, messages: list[dict]) -> str:
    question = ""
    answer = ""
    tools: list[str] = []
    last_tool_output = ""
    for message in messages:
        role = message.get("role")
        if role == "user" and not question:
            question = str(message.get("content") or "").strip()
        elif role == "assistant":
            text = str(message.get("content") or "").strip()
            if text:
                answer = text
        elif role == "tool":
            name = str(message.get("tool_name") or "tool").strip()
            if name and name not in tools:
                tools.append(name)
            output = str(message.get("content") or "").strip()
            if output:
                last_tool_output = output
    snippet = " | ".join(
        part for part in (
            f"Q: {question[:180]}" if question else "",
            f"A: {answer[:260]}" if answer else "",
            f"tools: {', '.join(tools)}" if tools else "",
            f"last tool output: {last_tool_output[:220]}"
            if last_tool_output else "",
        ) if part
    )
    if not snippet:
        return memory
    combined = f"{memory}\n{snippet}".strip()
    return combined[-MAX_MEMORY_CHARS:]


def trim_history(history: list[dict], memory: str) -> tuple[list[dict], str]:
    """Drop the oldest complete user turns until the context is small enough."""
    while len(history) > 1:
        total = sum(_message_chars(message) for message in history)
        user_indexes = [
            index for index, message in enumerate(history)
            if message.get("role") == "user"
        ]
        if total <= MAX_CONTEXT_CHARS and len(user_indexes) <= MAX_TURNS:
            break
        if not user_indexes:
            break
        # Keep the current (last) user turn; drop the oldest one.
        if len(user_indexes) <= 1:
            break
        start = user_indexes[0]
        end = user_indexes[1]
        memory = _remember_dropped(memory, history[start:end])
        del history[start:end]

    # Keep the current turn itself bounded too: a long tool loop can otherwise
    # grow past the budget with a single user message.
    total = sum(_message_chars(message) for message in history)
    user_indexes = [
        index for index, message in enumerate(history)
        if message.get("role") == "user"
    ]
    if total > MAX_CONTEXT_CHARS and user_indexes:
        start = user_indexes[-1]
        tail = history[start + 1:]
        user_chars = _message_chars(history[start])
        while len(tail) > 1 and (
            len(tail) > MAX_TURN_MESSAGES
            or user_chars + sum(_message_chars(message) for message in tail)
            > MAX_CONTEXT_CHARS
        ):
            memory = _remember_dropped(memory, [tail.pop(0)])
            # Never leave a tool result without its assistant call.
            while tail and tail[0].get("role") == "tool":
                memory = _remember_dropped(memory, [tail.pop(0)])
        history[start + 1:] = tail
        # A trim must never leave a tool result without its assistant call.
        while (
            len(history) > start + 1
            and history[start + 1].get("role") == "tool"
        ):
            del history[start + 1]
    return history, memory


def _system_message(repo: Path, memory: str) -> dict:
    content = SYSTEM_PROMPT.format(repo=repo)
    if memory:
        content += f"\n\nEarlier conversation notes:\n{memory}"
    return {"role": "system", "content": content}


def _normalize_tool_call(call: dict) -> dict | None:
    if not isinstance(call, dict):
        return None
    function = call.get("function") or {}
    name = str(function.get("name") or call.get("name") or "").strip()
    args = function.get("arguments", call.get("arguments", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not name:
        return None
    if not isinstance(args, dict):
        args = {}
    return {"name": name, "arguments": args}


def stream_chat(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    emit=None,
    num_predict: int | None = None,
) -> tuple[str, list[dict]]:
    """Stream one model reply and return (text, normalized tool calls)."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS if tools is None else tools,
        "stream": True,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.2,
            "num_ctx": MODEL_NUM_CTX,
            "num_predict": num_predict or MODEL_NUM_PREDICT,
        },
    }
    request = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                message = event.get("message") or {}
                chunk = str(message.get("content") or "")
                if chunk:
                    text_parts.append(chunk)
                    if emit is not None:
                        emit(chunk)
                    else:
                        print(chunk, end="", flush=True)
                for call in message.get("tool_calls") or []:
                    normalized = _normalize_tool_call(call)
                    if normalized:
                        tool_calls.append(normalized)
                if event.get("done"):
                    break
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            pass
        raise RuntimeError(
            f"Ollama returned HTTP {exc.code}: {detail[:500]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_HOST}: {exc.reason}"
        ) from exc
    if text_parts and emit is None:
        print()
    # Some servers repeat the same call across chunks; keep the first.
    unique: list[dict] = []
    seen: set[str] = set()
    for call in tool_calls:
        key = f"{call['name']}:{json.dumps(call['arguments'], sort_keys=True)}"
        if key in seen:
            continue
        seen.add(key)
        unique.append(call)
    return "".join(text_parts), unique


PLAN_PROMPT = """You are a coding agent working inside {repo}. This is the
planning step only. Do not call tools and do not modify files. In the next step
you will have read, bash, edit, and write tools and you will be able to inspect
the repository, so assume those actions are possible. Write a concise numbered
plan of 3-7 actions you will take to answer the user's question. Output only the
plan, one action per line, and do not say that you cannot access the filesystem."""


def make_plan(repo: Path, question: str) -> str:
    """Ask the model for a no-tool action plan before the agent starts."""
    _tool_print("\n[plan]")
    text, _calls = stream_chat(
        [
            {"role": "system", "content": PLAN_PROMPT.format(repo=repo)},
            {"role": "user", "content": question},
        ],
        tools=[],
        emit=lambda chunk: _tool_print(chunk, end="", flush=True),
        num_predict=600,
    )
    _tool_print("")
    return text.strip()


def _assistant_message(text: str, tool_calls: list[dict]) -> dict:
    message: dict = {
        "role": "assistant",
        "content": _truncate(text, MAX_MESSAGE_CHARS),
    }
    if tool_calls:
        message["tool_calls"] = [
            {"function": {"name": call["name"], "arguments": call["arguments"]}}
            for call in tool_calls
        ]
    return message


def _tool_message(call: dict, result: str) -> dict:
    return {
        "role": "tool",
        "tool_name": call["name"],
        "content": _truncate(result, MAX_TOOL_OUTPUT_CHARS),
    }


def compact_turn(history: list[dict], memory: str) -> tuple[list[dict], str]:
    """Collapse the current turn into a memory note before continuing."""
    user_indexes = [
        index for index, message in enumerate(history)
        if message.get("role") == "user"
    ]
    if not user_indexes:
        return history, memory
    start = user_indexes[-1]
    dropped = history[start + 1:]
    if dropped:
        memory = _remember_dropped(memory, [history[start], *dropped])
        del history[start + 1:]
    return history, memory


def run_turn(
    repo: Path,
    history: list[dict],
    memory: str,
    question: str,
    plan: str = "",
) -> str:
    content = question
    if plan:
        content = (
            f"Plan:\n{plan}\n\n"
            f"Question: {question}\n\n"
            "Execute this plan now using the available tools, starting with "
            "step 1."
        )
    history.append(
        {"role": "user", "content": _truncate(content, MAX_MESSAGE_CHARS)}
    )
    for segment in range(MAX_TOOL_SEGMENTS):
        for _round in range(MAX_TOOL_ROUNDS):
            history, memory = trim_history(history, memory)
            messages = [_system_message(repo, memory), *history]
            text, tool_calls = stream_chat(messages)
            history.append(_assistant_message(text, tool_calls))
            if not tool_calls:
                if not text.strip():
                    _tool_print("[no answer text returned]")
                return memory
            for call in tool_calls:
                _tool_print(
                    f"\n[tool] {call['name']} "
                    f"{json.dumps(call['arguments'], ensure_ascii=False)[:300]}"
                )
                try:
                    result = execute_tool(repo, call["name"], call["arguments"])
                except ToolError as exc:
                    result = f"Tool error: {exc}"
                except Exception as exc:  # never abort the session on one tool
                    result = f"Tool error: {exc}"
                _tool_print(_truncate(result, 1200))
                history.append(_tool_message(call, result))
        if segment + 1 < MAX_TOOL_SEGMENTS:
            history, memory = compact_turn(history, memory)
            _tool_print(
                "\n[context compacted; continuing the same task]"
            )
    _tool_print(
        "\n[agent stopped after reaching the extended tool-round limit; "
        "the context was compacted. Ask a narrower question to continue]"
    )
    return memory


def _preview_memory(memory: str) -> str:
    return memory.strip() or "(none)"


def main(argv: list[str]) -> int:
    args = list(argv[1:])
    question = ""
    if "--question" in args:
        index = args.index("--question")
        if index + 1 >= len(args):
            print("--question requires a value", file=sys.stderr)
            return 2
        question = args[index + 1]
        del args[index:index + 2]
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("Usage: python code4b_cli.py [--question TEXT] <directory_of_repo>")
        print(f"Model: {MODEL} (Ollama at {OLLAMA_HOST})")
        print("Tools: read, bash, edit, write")
        print("--question runs one turn non-interactively; assistant text goes\n"
              "to stdout and tool progress goes to stderr.")
        return 0
    if len(args) != 1:
        print(
            "Usage: python code4b_cli.py [--question TEXT] "
            "<directory_of_repo>",
            file=sys.stderr,
        )
        return 2
    repo = Path(args[0]).expanduser().resolve()
    if not repo.is_dir():
        print(f"Not a directory: {repo}", file=sys.stderr)
        return 2
    if question:
        global TOOL_OUT
        TOOL_OUT = sys.stderr
        try:
            plan = make_plan(repo, question)
            run_turn(repo, [], "", question, plan=plan)
        except KeyboardInterrupt:
            return 130
        except RuntimeError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 1
        return 0
    if readline is not None:
        try:
            readline.set_history_length(1000)
        except Exception:
            pass

    history: list[dict] = []
    memory = ""
    print(
        f"code4b agent · {MODEL} · repo {repo}\n"
        "Tools: read, bash, edit, write. Up/down = previous questions.\n"
        "Commands: /help, /clear, /memory, /exit\n"
    )
    while True:
        try:
            question = input("you> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue
        if not question:
            continue
        lowered = question.lower()
        if lowered in ("/exit", "/quit"):
            break
        if lowered == "/help":
            print(
                "Ask a coding question. The agent reads and edits only inside "
                "the repository. /clear resets the conversation, /memory "
                "shows the small context note, /exit quits."
            )
            continue
        if lowered == "/clear":
            history = []
            memory = ""
            print("Conversation cleared.")
            continue
        if lowered == "/memory":
            print(_preview_memory(memory))
            continue
        try:
            plan = make_plan(repo, question)
            memory = run_turn(repo, history, memory, question, plan=plan)
        except KeyboardInterrupt:
            print("\n[turn interrupted]")
        except RuntimeError as exc:
            print(f"\n[error] {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

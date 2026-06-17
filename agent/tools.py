"""Tool registry and the built-in tool set.

A "tool" bundles three things that you keep in sync by hand:

  1. A schema (name + description + JSON Schema for the input) — this is what
     Claude sees and reasons about. The description is load-bearing: it's how
     the model decides *when* to call the tool.
  2. A Python function (the handler) that actually does the work — this is what
     your program runs when the model asks for the tool.
  3. Registration, so the agent loop can look a tool up by name.

We define this by hand instead of using the SDK's @beta_tool decorator so the
mechanism is visible. The schema you send and the function you run are two
separate things — that gap is the whole point of "from scratch".
"""

from __future__ import annotations

import ast
import operator
import os
import subprocess
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    """One tool: its schema, its handler, and whether it needs confirmation."""

    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict], str]
    # Tools that change the world (write files, run commands) are gated behind a
    # user confirmation in the loop. Read-only tools run automatically.
    requires_confirmation: bool = False

    def spec(self) -> dict:
        """The JSON the API expects in the `tools` array."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    """A name -> Tool map with helpers for the agent loop."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[dict]:
        """All tool schemas, for the `tools=` parameter of the API call."""
        return [t.spec() for t in self._tools.values()]

    def __iter__(self):
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)


# --------------------------------------------------------------------------- #
# Built-in tool handlers.
#
# Each handler takes the parsed input dict and returns a string (the content
# that goes back to the model as the tool result). Handlers raise on failure;
# the agent loop catches the exception and reports it to the model as an error
# result, so the model can recover instead of the program crashing.
# --------------------------------------------------------------------------- #


def _read_file(args: dict) -> str:
    path = args["path"]
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Guard against dumping a huge file into the context window.
    limit = 40_000
    if len(content) > limit:
        return content[:limit] + f"\n\n[... truncated, {len(content)} chars total]"
    return content or "[file is empty]"


def _write_file(args: dict) -> str:
    path = args["path"]
    content = args["content"]
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Wrote {len(content)} chars to {path}"


def _list_files(args: dict) -> str:
    directory = args.get("directory", ".")
    entries = sorted(os.listdir(directory))
    if not entries:
        return f"{directory} is empty"
    lines = []
    for name in entries:
        full = os.path.join(directory, name)
        marker = "/" if os.path.isdir(full) else ""
        lines.append(f"{name}{marker}")
    return "\n".join(lines)


def _run_command(args: dict) -> str:
    command = args["command"]
    # 60s timeout so a hung command can't wedge the agent forever.
    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = result.stdout.strip()
    err = result.stderr.strip()
    parts = [f"exit code: {result.returncode}"]
    if out:
        parts.append(f"stdout:\n{out}")
    if err:
        parts.append(f"stderr:\n{err}")
    return "\n".join(parts)


# A tiny safe arithmetic evaluator. We do NOT use eval() — that would let the
# model run arbitrary Python. Instead we walk the AST and only allow numbers
# and basic math operators.
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def _calculator(args: dict) -> str:
    expression = args["expression"]
    tree = ast.parse(expression, mode="eval")
    return str(_eval_node(tree.body))


def build_default_registry() -> ToolRegistry:
    """Construct the registry with the built-in tools wired up."""
    registry = ToolRegistry()

    registry.register(Tool(
        name="read_file",
        description="Read a UTF-8 text file from the local filesystem and return its contents.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to read."}
            },
            "required": ["path"],
        },
        handler=_read_file,
    ))

    registry.register(Tool(
        name="write_file",
        description=(
            "Write text to a file, creating parent directories as needed. "
            "Overwrites the file if it already exists."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to write to."},
                "content": {"type": "string", "description": "Text to write."},
            },
            "required": ["path", "content"],
        },
        handler=_write_file,
        requires_confirmation=True,  # mutates the filesystem
    ))

    registry.register(Tool(
        name="list_files",
        description="List the entries in a directory. Directories are suffixed with '/'.",
        input_schema={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory to list. Defaults to the current directory.",
                }
            },
            "required": [],
        },
        handler=_list_files,
    ))

    registry.register(Tool(
        name="run_command",
        description=(
            "Run a shell command and return its exit code, stdout, and stderr. "
            "Use for tasks the other tools don't cover (git, grep, etc.)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to run."}
            },
            "required": ["command"],
        },
        handler=_run_command,
        requires_confirmation=True,  # can do anything — always confirm
    ))

    registry.register(Tool(
        name="calculator",
        description="Evaluate a basic arithmetic expression, e.g. '2 * (3 + 4) ** 2'.",
        input_schema={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The expression to evaluate."}
            },
            "required": ["expression"],
        },
        handler=_calculator,
    ))

    return registry

# AI agent from scratch (Python)

A small, readable AI agent built directly on the [Anthropic Python SDK] — no
LangChain, no framework. The point is to make the moving parts of an agent
visible: a model, a set of tools, and a loop that ties them together.

It runs on **Claude Opus 4.8** with adaptive thinking, streams responses to your
terminal, calls local tools, and asks for confirmation before doing anything
destructive.

```
you › how many Python files are in this project, and how many lines total?

💭 I'll list the files, then count lines in the .py ones.

→ calling list_files
  ✓ done
→ calling run_command
⚠ run_command wants to run with: {'command': 'wc -l agent/*.py main.py'}
  allow? [y/N] y
  ✓ done

There are 5 Python files totaling 412 lines.
```

## What an "agent" actually is

Strip away the buzzwords and an agent is one loop:

1. Send the conversation (plus the list of available tools) to the model.
2. If the model replies with a normal message → show it, done.
3. If the model asks to **use a tool** → run the tool, append the result to the
   conversation, and go back to step 1.

That loop lives in [`agent/loop.py`](agent/loop.py) and is ~40 lines of real
logic. Everything else is presentation and safety.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."     # or copy .env.example to .env
python main.py
```

In-chat commands: `/tools`, `/reset`, `/exit`.

## Project layout

| File | Responsibility |
|------|----------------|
| [`main.py`](main.py) | The REPL: read input, dispatch commands, print errors. |
| [`agent/loop.py`](agent/loop.py) | The agentic loop, streaming, and tool dispatch. |
| [`agent/tools.py`](agent/tools.py) | The tool registry and the built-in tools. |
| [`agent/config.py`](agent/config.py) | Model, token limits, and the system prompt. |

## Built-in tools

- `read_file` / `list_files` — read-only, run automatically.
- `calculator` — safe arithmetic (parses an AST, never `eval`s).
- `write_file` / `run_command` — change the world, so the loop **asks before
  running them**.

## How the tool protocol works

Each tool is three things kept in sync by hand (see `Tool` in
[`agent/tools.py`](agent/tools.py)):

1. **A schema** — `name`, `description`, and a JSON Schema for the input. This
   is what the model sees. The description is how it decides *when* to call the
   tool, so it's worth writing well.
2. **A handler** — the Python function that does the work and returns a string.
3. **Registration** — so the loop can find the handler by name.

When the model wants a tool, the API response contains a `tool_use` block with
an `id`, the tool `name`, and the `input`. You run the matching handler and send
back a `tool_result` block carrying the **same `id`** — that's how the model
pairs your result with its request. If the handler raises, we send the error
back with `is_error: true` so the model can recover instead of the program
crashing.

## Add your own tool

In `build_default_registry()` (in [`agent/tools.py`](agent/tools.py)):

```python
def _get_weather(args: dict) -> str:
    return f"It's always sunny in {args['city']}."

registry.register(Tool(
    name="get_weather",
    description="Get the current weather for a city. Call this when the user asks about weather.",
    input_schema={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name."}},
        "required": ["city"],
    },
    handler=_get_weather,
    # requires_confirmation=True,   # set this for anything with side effects
))
```

That's the whole extension model — no registration boilerplate, no base classes.

## Design notes

- **Why a hand-written loop?** The SDK also ships a `tool_runner` that runs this
  loop for you. Writing it by hand is what makes the human-in-the-loop
  confirmation, the live streaming, and the per-tool error handling yours to
  control. For production, the built-in runner is a fine batteries-included
  alternative.
- **State lives on the client.** The Messages API is stateless — the agent
  holds `self.messages` and resends the full history every turn. The assistant
  turn is appended *verbatim* (thinking + tool_use blocks included) because the
  API needs them intact on the next request.
- **Safety by default.** Read-only tools run freely; side-effecting tools are
  gated behind a confirmation prompt. The `calculator` parses an AST rather than
  calling `eval`, so the model can't smuggle code through it.

## Where to take it next

- Add a `web_search` server-side tool (Anthropic runs it; just declare it).
- Persist `self.messages` to disk so conversations survive restarts.
- Add prompt caching on the system prompt to cut cost on long sessions.
- Swap `AGENT_MODEL=claude-sonnet-4-6` for a faster, cheaper loop.

[Anthropic Python SDK]: https://github.com/anthropics/anthropic-sdk-python

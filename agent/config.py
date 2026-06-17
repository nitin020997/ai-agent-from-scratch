"""Model and runtime configuration for the agent.

Everything tunable lives here so the rest of the code reads cleanly.
"""

import os

# The model the agent talks to. Opus 4.8 is Anthropic's most capable Opus-tier
# model and the right default for agentic work. Override with the AGENT_MODEL
# env var (e.g. "claude-sonnet-4-6" for a cheaper/faster loop).
MODEL = os.environ.get("AGENT_MODEL", "claude-opus-4-8")

# Hard ceiling on tokens per assistant turn. We stream, so this can be generous
# without risking an HTTP timeout. The model isn't told this number; it's an
# enforced cap.
MAX_TOKENS = int(os.environ.get("AGENT_MAX_TOKENS", "16000"))

# Safety valve: the maximum number of tool round-trips in a single user turn
# before we stop and hand control back. Prevents a runaway loop from spinning
# forever (and burning tokens) if the model keeps calling tools.
MAX_TOOL_ITERATIONS = int(os.environ.get("AGENT_MAX_ITERATIONS", "25"))

# The system prompt defines who the agent is and how it should behave.
# Keep it lean: state context and boundaries, and let the model act. Over-
# prescriptive "YOU MUST ALWAYS..." prompting tends to backfire on recent models.
SYSTEM_PROMPT = """\
You are a helpful command-line assistant with access to tools for working with \
the local filesystem and running calculations.

Guidelines:
- Use tools when they let you give a grounded, correct answer instead of guessing.
- Prefer reading a file over assuming its contents.
- When a task is several steps, do them — don't just describe what you would do.
- For minor choices (a filename, a default), pick a sensible option and mention \
it rather than stopping to ask. For anything destructive or irreversible, the \
harness will ask the user to confirm before your tool runs.
- Keep replies short and direct. Lead with the answer, then any detail.\
"""

"""The agentic loop — the core of the agent.

The whole "agent" is one idea: call the model in a loop, and whenever it asks
to use a tool, run the tool and feed the result back, until it stops asking.
That's it. Everything else (tools, streaming, confirmation) is detail around
this loop.

    user message
        │
        ▼
   ┌─────────────┐   stop_reason == "tool_use"
   │ call model  │ ───────────────────────────┐
   └─────────────┘                            │
        │ stop_reason == "end_turn"           ▼
        ▼                              run the tool(s),
   done — return to user               append results, loop
"""

from __future__ import annotations

import anthropic

from . import config
from .tools import ToolRegistry

# Minimal ANSI colors for a readable terminal transcript.
DIM = "\033[2m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"
RESET = "\033[0m"


class Agent:
    """A stateful, multi-turn agent over the Anthropic Messages API."""

    def __init__(self, client: anthropic.Anthropic, registry: ToolRegistry) -> None:
        self.client = client
        self.registry = registry
        # The conversation. The API is stateless, so WE hold the history and
        # resend it every turn. Each entry is a {"role", "content"} dict.
        self.messages: list[dict] = []

    def reset(self) -> None:
        """Clear the conversation history (start a fresh chat)."""
        self.messages = []

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #
    def send(self, user_input: str) -> None:
        """Handle one user message: run the loop until the model is done."""
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(config.MAX_TOOL_ITERATIONS):
            response = self._stream_turn()

            # Preserve the assistant turn verbatim — including any thinking and
            # tool_use blocks. Dropping or editing them breaks the next request.
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                tool_results = self._run_tools(response)
                self.messages.append({"role": "user", "content": tool_results})
                continue  # back to the model with the tool results

            if response.stop_reason == "pause_turn":
                # Server-side tool paused mid-run; re-send to resume.
                continue

            if response.stop_reason == "refusal":
                print(f"\n{RED}[The model declined to continue this request.]{RESET}")
                return

            # end_turn (or max_tokens / stop_sequence): the model is done.
            return

        print(f"\n{YELLOW}[Stopped: hit the {config.MAX_TOOL_ITERATIONS}-tool-call "
              f"limit for one turn.]{RESET}")

    # ------------------------------------------------------------------ #
    # One model turn, streamed to the terminal
    # ------------------------------------------------------------------ #
    def _stream_turn(self):
        """Make one streaming API call and render it live. Returns the final message."""
        with self.client.messages.stream(
            model=config.MODEL,
            max_tokens=config.MAX_TOKENS,
            system=config.SYSTEM_PROMPT,
            tools=self.registry.specs(),
            # Adaptive thinking lets the model decide how much to reason; the
            # "summarized" display streams a readable summary instead of nothing.
            thinking={"type": "adaptive", "display": "summarized"},
            messages=self.messages,
        ) as stream:
            in_thinking = False
            for event in stream:
                if event.type == "content_block_start":
                    block = event.content_block
                    if block.type == "thinking":
                        print(f"\n{DIM}💭 ", end="", flush=True)
                        in_thinking = True
                    elif block.type == "text":
                        if in_thinking:
                            print(RESET, end="")
                            in_thinking = False
                        print()  # blank line before the answer
                    elif block.type == "tool_use":
                        if in_thinking:
                            print(RESET, end="")
                            in_thinking = False
                        print(f"\n{CYAN}→ calling {block.name}{RESET}", flush=True)

                elif event.type == "content_block_delta":
                    delta = event.delta
                    if delta.type == "thinking_delta":
                        print(delta.thinking, end="", flush=True)
                    elif delta.type == "text_delta":
                        print(delta.text, end="", flush=True)

            if in_thinking:
                print(RESET, end="")
            print()  # newline after the turn
            return stream.get_final_message()

    # ------------------------------------------------------------------ #
    # Tool execution
    # ------------------------------------------------------------------ #
    def _run_tools(self, response) -> list[dict]:
        """Execute every tool_use block in the response, return tool_result blocks."""
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            content, is_error = self._run_one_tool(block.name, block.input)
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,  # must match the tool_use block's id
                "content": content,
                "is_error": is_error,
            })
        return results

    def _run_one_tool(self, name: str, args: dict) -> tuple[str, bool]:
        """Run a single tool. Returns (result_text, is_error)."""
        tool = self.registry.get(name)
        if tool is None:
            return f"Unknown tool: {name}", True

        # Human-in-the-loop gate for tools that change the world. This is the
        # payoff of a hand-written loop: you control exactly when side effects
        # happen.
        if tool.requires_confirmation and not self._confirm(name, args):
            return "User declined to run this tool.", False

        print(f"{DIM}  args: {args}{RESET}")
        try:
            output = tool.handler(args)
            print(f"{GREEN}  ✓ done{RESET}")
            return output, False
        except Exception as exc:  # surface the error to the model, don't crash
            print(f"{RED}  ✗ {exc}{RESET}")
            return f"Error running {name}: {exc}", True

    def _confirm(self, name: str, args: dict) -> bool:
        """Ask the user to approve a side-effecting tool call."""
        print(f"\n{YELLOW}⚠ {name} wants to run with:{RESET} {args}")
        answer = input(f"{YELLOW}  allow? [y/N] {RESET}").strip().lower()
        return answer in ("y", "yes")

"""Command-line chat loop for the agent.

Run it:
    python main.py

Commands inside the chat:
    /reset   start a fresh conversation
    /tools   list the available tools
    /exit    quit  (Ctrl-D or Ctrl-C also work)
"""

import os
import sys

# Load a local .env if python-dotenv is installed. Optional — if the key is
# already exported, this does nothing.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import anthropic

from agent import Agent, build_default_registry
from agent import config

CYAN = "\033[36m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        print("Set it with:  export ANTHROPIC_API_KEY='sk-ant-...'", file=sys.stderr)
        print("or copy .env.example to .env and fill it in.", file=sys.stderr)
        return 1

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    registry = build_default_registry()
    agent = Agent(client, registry)

    print(f"{BOLD}AI agent from scratch{RESET}  ({config.MODEL})")
    print(f"{DIM}{len(registry)} tools loaded. Type /tools, /reset, or /exit.{RESET}\n")

    while True:
        try:
            user_input = input(f"{CYAN}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return 0

        if not user_input:
            continue

        if user_input in ("/exit", "/quit"):
            print("bye")
            return 0
        if user_input == "/reset":
            agent.reset()
            print(f"{DIM}conversation cleared{RESET}\n")
            continue
        if user_input == "/tools":
            for tool in registry:
                gated = " (asks for confirmation)" if tool.requires_confirmation else ""
                print(f"  {BOLD}{tool.name}{RESET}{gated} — {tool.description}")
            print()
            continue

        try:
            agent.send(user_input)
        except anthropic.APIError as exc:
            print(f"\nAPI error: {exc}", file=sys.stderr)
        print()


if __name__ == "__main__":
    raise SystemExit(main())

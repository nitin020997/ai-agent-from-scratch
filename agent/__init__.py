"""A minimal AI agent built from scratch on the raw Anthropic SDK.

Public surface:
    Agent          - the agentic loop (agent.loop)
    ToolRegistry   - registry of callable tools (agent.tools)
    build_default_registry - the built-in tool set
"""

from .loop import Agent
from .tools import Tool, ToolRegistry, build_default_registry

__all__ = ["Agent", "Tool", "ToolRegistry", "build_default_registry"]

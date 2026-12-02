"""Framework-independent, persisted research session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pipeline.trace import TurnTrace


@dataclass
class AgentState:
    """Session data committed once after a complete LangGraph invocation.

    The field names preserve compatibility with existing saved sessions.
    LangGraph node checkpoints are stored separately and use a stable execution ID.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    turn_count: int = 0
    turn_traces: list[TurnTrace] = field(default_factory=list)
    semantic_state: dict[str, Any] = field(default_factory=dict)
    retrieval_state: dict[str, Any] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    research_memory: dict[str, Any] = field(default_factory=dict)
    memory_mode: str = "compressed"
    last_execution_id: str = ""

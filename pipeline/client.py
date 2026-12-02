"""Adapter from the inherited Provider stream API to stage completions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pipeline.usage import estimate_text_tokens
from providers import AssistantTurn, TextChunk, stream


class NativeProviderClient:
    """Expose the repository's streaming Provider as a stage completion client."""

    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        model = self.config.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Provider config requires a non-empty model")
        self.model = model.strip()
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_calls: list[dict[str, Any]] = []
        self.on_event = None

    def _emit(self, kind, **data):
        if self.on_event is not None:
            self.on_event({"type": kind, **data})

    def complete(self, stage: str, prompt: str) -> str:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("stage must be a non-empty string")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        completed: AssistantTurn | None = None
        system = (
            "You are one stage inside a research-paper QA pipeline. "
            f"Execute only the {stage.strip()} contract in the user message. "
            "Never use tools. Follow the stage knowledge policy. Never invent paper evidence or citations."
        )
        call = {"stage": stage, "model": self.model, "input_tokens": None, "output_tokens": None,
                "estimated_input_tokens": estimate_text_tokens(system + "\n" + prompt), "status": "error"}
        self.usage_calls.append(call)
        if stage == "Generate":
            self._emit("progress", message="正在生成回答")
            self._emit("answer_start")
        elif stage == "Grounding":
            self._emit("progress", message="正在核对回答中的引用和论断")
        try:
            for event in stream(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                tool_schemas=[],
                config=self.config,
            ):
                if stage == "Generate" and isinstance(event, TextChunk):
                    self._emit("answer_delta", text=event.text)
                elif isinstance(event, AssistantTurn):
                    completed = event
        finally:
            if completed is not None and completed.usage_reported:
                call.update(input_tokens=int(completed.in_tokens), output_tokens=int(completed.out_tokens))
                self.input_tokens += call["input_tokens"]
                self.output_tokens += call["output_tokens"]
        if completed is None:
            raise RuntimeError(f"Provider returned no AssistantTurn for {stage}")
        if not isinstance(completed.text, str):
            raise TypeError(f"Provider returned non-string text for {stage}")
        call["status"] = "completed"
        return completed.text

"""Durable LangGraph node boundaries; no credentials or arbitrary pickle payloads."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver


class CheckpointConflict(ValueError):
    """A saved execution belongs to a different request, session or configuration."""


class ExecutionInterrupted(RuntimeError):
    """An invocation stopped at a durable node boundary and can be resumed."""


class CheckpointStore:
    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False, timeout=30)
        serde = JsonPlusSerializer(allowed_msgpack_modules=[
            ("pipeline.trace", "TurnTrace"), ("pipeline.trace", "StageTrace"),
            ("pipeline.memory", "ResearchMemory"), ("pipeline.stages", "RetrievalAttempt"),
        ])
        self.saver = SqliteSaver(self.connection, serde=serde)
        self.saver.setup()

    def exists(self, execution_id: str) -> bool:
        return self.saver.get_tuple({"configurable": {"thread_id": execution_id}}) is not None

    def delete(self, execution_id: str) -> None:
        self.saver.delete_thread(execution_id)

    def close(self) -> None:
        self.connection.close()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def session_fingerprint(state) -> str:
    # Traces may be omitted by the web store; the durable conversation and memory
    # are the authority for detecting a late retry after another turn was committed.
    return digest({k: v for k, v in asdict(state).items() if k != "turn_traces"})


def execution_fingerprint(config, retrieval) -> str:
    public_keys = ("model", "custom_base_url", "temperature", "max_tokens", "thinking", "online_enabled")
    public = {k: config.get(k) for k in public_keys}
    root = Path(__file__).parent.parent
    files = [*sorted((root / "pipeline").glob("*.py")), root / "providers.py", root / "retrieval/literature.py",
             retrieval.manifest_path, retrieval.papers_meta_path, retrieval.chunks_path,
             retrieval.dense_index_path, retrieval.dense_ids_path, retrieval.sparse_index_path]
    return digest({"schema": 1, "runtime": public, "retrieval": retrieval.to_dict(),
                   "files": {str(p.relative_to(root)) if p.is_relative_to(root) else str(p):
                             hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
                             for p in files}})

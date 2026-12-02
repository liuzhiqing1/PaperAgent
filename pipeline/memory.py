"""Evidence-backed domain memory, separate from generic message compaction."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from pipeline.usage import estimate_text_tokens

MEMORY_MODES = frozenset({"off", "on", "compressed"})
_ACTIVE_FIELDS = {
    "confirmed_papers": "papers",
    "entities": "entities",
    "constraints": "constraints",
    "comparison_targets": "comparison_targets",
    "unresolved_questions": "unresolved_questions",
    "citations": "citations",
}
_LIST_FIELDS = (*_ACTIVE_FIELDS, "verified_facts")


def _marker(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _unique(values: Sequence[Any]) -> list[Any]:
    seen: set[str] = set()
    result: list[Any] = []
    for value in values:
        marker = _marker(value)
        if marker not in seen:
            seen.add(marker)
            result.append(value)
    return result


def _normalize(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold(), flags=re.UNICODE).strip()


def _is_traceable(value: str, source: str) -> bool:
    needle = _normalize(value)
    return bool(needle and f" {needle} " in f" {source} ")


def _valid_evidence(evidence: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    valid: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in evidence:
        chunk_id = item.get("chunk_id")
        paper_id = item.get("paper_id")
        title = item.get("title")
        text = item.get("text")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (chunk_id, paper_id, title, text)
        ):
            continue
        assert isinstance(chunk_id, str)
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        valid.append(dict(item))
    return valid


@dataclass
class ResearchMemory:
    """Structured research memory with evidence-only writes and bounded compression."""

    mode: str = "compressed"
    confirmed_papers: list[dict[str, Any]] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    comparison_targets: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    verified_facts: list[dict[str, Any]] = field(default_factory=list)
    summary: list[dict[str, Any]] = field(default_factory=list)
    compressed: bool = False
    update_count: int = 0
    compression_count: int = 0
    compression_token_threshold: int = 512
    hard_item_limit: int = 1024
    recent_fact_limit: int = 4
    last_compression: dict[str, Any] = field(default_factory=dict)
    last_semantic_compression: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in MEMORY_MODES:
            raise ValueError(f"memory mode must be one of {sorted(MEMORY_MODES)}")
        for name in ("compression_token_threshold", "hard_item_limit", "recent_fact_limit"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.update_count, int) or self.update_count < 0:
            raise ValueError("update_count must be a non-negative integer")
        if not isinstance(self.compression_count, int) or self.compression_count < 0:
            raise ValueError("compression_count must be a non-negative integer")
        for name in ("last_compression", "last_semantic_compression"):
            if not isinstance(getattr(self, name), dict):
                raise TypeError(f"{name} must be a dict")
        for name in (*_LIST_FIELDS, "summary"):
            if not isinstance(getattr(self, name), list):
                raise TypeError(f"{name} must be a list")
        for name in ("entities", "constraints", "comparison_targets",
                     "unresolved_questions", "citations"):
            if not all(isinstance(item, str) for item in getattr(self, name)):
                raise TypeError(f"{name} items must be strings")
        for name in ("confirmed_papers", "verified_facts", "summary"):
            if not all(isinstance(item, dict) for item in getattr(self, name)):
                raise TypeError(f"{name} items must be dictionaries")
        for fact in self.verified_facts:
            for name in ("source_chunk_ids", "source_paper_ids"):
                sources = fact.get(name, [])
                if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
                    raise TypeError(f"{name} must be a list of strings")

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any] | None,
        mode: str = "compressed",
    ) -> ResearchMemory:
        if value is not None and not isinstance(value, Mapping):
            raise TypeError("memory value must be a mapping or None")
        payload = deepcopy(dict(value or {}))
        if "schema_version" in payload and payload["schema_version"] != 2:
            raise ValueError("unsupported memory schema_version")
        if payload.get("schema_version") == 2 and not all(
            name in payload for name in ("active", "facts", "summary")
        ):
            raise ValueError("memory v2 requires active, facts and summary")
        if "active" in payload:
            active = payload.pop("active")
            if not isinstance(active, Mapping):
                raise TypeError("active must be a mapping")
            for name, key in _ACTIVE_FIELDS.items():
                payload[name] = active.get(key, [])
            payload["verified_facts"] = payload.pop("facts", [])
        elif isinstance(payload.get("verified_facts"), list):
            # Old excerpts are not audited answer claims. Preserve their provenance.
            payload["verified_facts"] = [
                {"id": "legacy-" + hashlib.sha256(_marker(item).encode()).hexdigest()[:16],
                 "text": item.get("excerpt", ""), "kind": "legacy_excerpt",
                 "source_chunk_ids": [item["chunk_id"]] if item.get("chunk_id") else [],
                 "source_paper_ids": [item["paper_id"]] if item.get("paper_id") else [],
                 "created_turn": None, "last_used_turn": None}
                for item in payload["verified_facts"] if isinstance(item, Mapping)
            ]
        payload["mode"] = mode
        allowed = set(cls.__dataclass_fields__)
        return cls(**{key: item for key, item in payload.items() if key in allowed})

    def _traceable_values(
        self,
        values: Any,
        source: str,
    ) -> list[str]:
        if not isinstance(values, list):
            return []
        return _unique(
            [
                item.strip()
                for item in values
                if isinstance(item, str)
                and item.strip()
                and _is_traceable(item, source)
            ]
        )

    def _protected_fact_indexes(self) -> set[int]:
        """Protect recent writes and facts supporting the current cited chunks."""
        recent = set(range(max(0, len(self.verified_facts) - self.recent_fact_limit),
                           len(self.verified_facts)))
        current = set(self.citations)
        return recent | {
            index for index, fact in enumerate(self.verified_facts)
            if current.intersection(fact.get("source_chunk_ids", []))
        }

    def _enforce_hard_limit(self) -> dict[str, int]:
        """Emergency storage cap, separate from normal token-budget compaction."""
        dropped: dict[str, int] = {}
        for name in (*_LIST_FIELDS, "summary"):
            values = getattr(self, name)
            if len(values) <= self.hard_item_limit:
                continue
            if name == "verified_facts":
                protected = self._protected_fact_indexes()
                priority = [i for i in range(len(values)) if i not in protected]
                priority += sorted(protected)
                keep = set(priority[-self.hard_item_limit:])
                retained = [value for i, value in enumerate(values) if i in keep]
            else:
                retained = values[-self.hard_item_limit:]
            dropped[name] = len(values) - len(retained)
            setattr(self, name, retained)
        return dropped

    def update(
        self,
        *,
        user_message: str,
        nlu: Mapping[str, Any],
        evidence: Sequence[Mapping[str, Any]],
        citations: Sequence[str],
        unresolved: bool = False,
        partial_answer: bool = False,
        traceable_context: Sequence[Any] = (),
        generated: Mapping[str, Any] | None = None,
        turn_number: int | None = None,
    ) -> None:
        """Update from traceable NLU values and evidence actually cited by generation."""
        if self.mode == "off":
            return
        if not isinstance(nlu, Mapping):
            raise TypeError("nlu must be a mapping")
        if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
            raise TypeError("evidence must be a sequence")
        if not isinstance(citations, Sequence) or isinstance(citations, (str, bytes)):
            raise TypeError("citations must be a sequence")

        valid_evidence = _valid_evidence(
            [item for item in evidence if isinstance(item, Mapping)]
        )
        evidence_by_id = {item["chunk_id"]: item for item in valid_evidence}
        valid_citations = _unique(
            [
                citation.strip()
                for citation in citations
                if isinstance(citation, str) and citation.strip() in evidence_by_id
            ]
        )
        used = [evidence_by_id[citation] for citation in valid_citations]

        source_payload = {
            "user_message": user_message,
            "prior_memory": self.context(),
            "evidence": valid_evidence,
            "history": list(traceable_context),
        }
        source = _normalize(
            json.dumps(source_payload, ensure_ascii=False, sort_keys=True, default=str)
        )
        # Reuse the existing intent classifier to reset focus on a new task.
        # Historical claims remain available in facts, independently of active.
        if nlu.get("intent") == "new_search":
            for name in _ACTIVE_FIELDS:
                setattr(self, name, [])
        # On follow-ups, omitted fields preserve the preceding focus.
        for name, key in (("entities", "resolved_references"),
                          ("constraints", "constraints"),
                          ("comparison_targets", "comparison_targets")):
            values = self._traceable_values(nlu.get(key, []), source)
            if values:
                setattr(self, name, values)
        if used:
            self.confirmed_papers = _unique(
                [{"paper_id": item["paper_id"], "title": item["title"]} for item in used]
            )
            self.citations = valid_citations
        if not unresolved or partial_answer:
            self._record_claims(generated or {}, evidence_by_id, valid_citations,
                                turn_number if turn_number is not None else self.update_count + 1)
        message = (user_message or "").strip()
        if unresolved and message:
            self.unresolved_questions = _unique(self.unresolved_questions + [message])
        elif message:
            self.unresolved_questions = [
                question
                for question in self.unresolved_questions
                if question != message
            ]
        self.update_count += 1
        self.maybe_compress()

    def _record_claims(
        self, generated: Mapping[str, Any], evidence: Mapping[str, Mapping[str, Any]],
        citations: Sequence[str], turn: int,
    ) -> None:
        """Reuse the generation audit; never turn arbitrary evidence prefixes into facts."""
        audit = generated.get("grounding_validation", {})
        if not isinstance(audit, Mapping) or audit.get("valid") is not True:
            return
        if audit.get("action") not in {"answer", "partial_answer"} or audit.get("all_claims_covered") is not True:
            return
        answer = generated.get("answer", "")
        claims = audit.get("claims", [])
        if not isinstance(answer, str) or not isinstance(claims, list):
            return
        for claim in claims:
            if (not isinstance(claim, Mapping) or claim.get("supported") is not True
                    or claim.get("kind", "paper") != "paper"):
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text.strip() or text not in answer:
                continue
            refs = re.findall(r"\[([^\[\]/\s]+)/([^\[\]/\s]+)\]", text)
            if not refs or any(chunk not in citations or chunk not in evidence
                               or evidence[chunk]["paper_id"] != paper for paper, chunk in refs):
                continue
            chunks = sorted({chunk for _, chunk in refs})
            fact_id = "f-" + hashlib.sha256(_marker([text, chunks]).encode()).hexdigest()[:16]
            previous = next((f for f in self.verified_facts if f.get("id") == fact_id), None)
            if previous is not None:
                previous["last_used_turn"] = turn
                self.verified_facts.remove(previous)
                self.verified_facts.append(previous)
            else:
                self.verified_facts.append({
                    "id": fact_id, "text": text, "kind": "audited_claim",
                    "source_chunk_ids": chunks,
                    "source_paper_ids": sorted({paper for paper, _ in refs}),
                    "created_turn": turn, "last_used_turn": turn,
                })

    def _deduplicate(self) -> None:
        """Remove exact duplicates without merging different claims or sources."""
        for name in (*_LIST_FIELDS, "summary"):
            if name != "verified_facts":
                # Keep the latest occurrence, retaining recency ordering.
                setattr(self, name, list(reversed(_unique(list(reversed(getattr(self, name)))))))
        facts: dict[str, dict[str, Any]] = {}
        for fact in self.verified_facts:
            key = _marker({key: value for key, value in fact.items()
                           if key not in {"id", "created_turn", "last_used_turn"}})
            previous = facts.pop(key, None)
            merged = dict(fact)
            if previous is not None:
                if "id" in previous:
                    merged["id"] = previous["id"]
                for field_name, aggregate in (("created_turn", min), ("last_used_turn", max)):
                    turns = [item.get(field_name) for item in (previous, fact)
                             if isinstance(item.get(field_name), int)
                             and not isinstance(item.get(field_name), bool)]
                    if turns:
                        merged[field_name] = aggregate(turns)
            facts[key] = merged
        self.verified_facts = list(facts.values())

    def maybe_compress(self) -> bool:
        """Run rules only over budget; always enforce the emergency storage cap."""
        if self.mode == "off":
            return False
        run_rules = (self.mode == "compressed"
                     and self.estimated_tokens() > self.compression_token_threshold)
        return self._apply_rules(run_rules=run_rules)

    def compress(self) -> bool:
        """Explicit rule pass. Unique old facts are reserved for semantic compression."""
        if self.mode != "compressed":
            return False
        return self._apply_rules(run_rules=True)

    def _apply_rules(self, *, run_rules: bool) -> bool:
        before = self.estimated_tokens()
        original = self.context()
        if run_rules:
            self._deduplicate()
        dropped = self._enforce_hard_limit()
        after = self.estimated_tokens()
        changed = self.context() != original
        # Only real content reduction counts, never threshold crossings or no-ops.
        if changed:
            self.compressed = True
            self.compression_count += 1
        self.last_compression = {
            "rules_attempted": run_rules,
            "changed": changed,
            "before_tokens": before,
            "after_tokens": after,
            "tokens_saved": max(0, before - after),
            "hard_limit_dropped": dropped,
        }
        return changed

    def semantic_candidates(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return only sourced, audited history; legacy excerpts cannot be upgraded."""
        protected = self._protected_fact_indexes()

        def sourced(item: Mapping[str, Any]) -> bool:
            return (isinstance(item.get("id"), str) and bool(item["id"])
                    and isinstance(item.get("text"), str) and bool(item["text"].strip())
                    and all(isinstance(item.get(key), list) and item[key]
                            and all(isinstance(value, str) and value for value in item[key])
                            for key in ("source_chunk_ids", "source_paper_ids")))

        facts = [fact for index, fact in enumerate(self.verified_facts)
                 if index not in protected and fact.get("kind") == "audited_claim"
                 and sourced(fact)]
        current = set(self.citations)
        summaries = [item for item in self.summary
                     if item.get("kind") == "semantic_summary" and sourced(item)
                     and not current.intersection(item["source_chunk_ids"])
                     and isinstance(item.get("source_fact_ids"), list)
                     and item["source_fact_ids"]
                     and all(isinstance(value, str) and value for value in item["source_fact_ids"])]
        return facts, summaries

    def budget_status(self) -> dict[str, Any]:
        """Expose a pending semantic step without claiming the budget was met."""
        tokens = self.estimated_tokens()
        over = tokens > self.compression_token_threshold
        protected = self._protected_fact_indexes() if self.mode != "off" else set()
        facts, summaries = self.semantic_candidates()
        candidate_ids = [fact["id"] for fact in facts]
        summary_ids = [item["id"] for item in summaries]
        if self.mode != "compressed":
            status = "disabled"
        elif not over:
            status = "within_budget"
        elif candidate_ids or summary_ids:
            status = "needs_semantic_compression"
        else:
            status = "no_eligible_facts"
        return {
            "estimated_tokens": tokens,
            "token_budget": self.compression_token_threshold,
            "estimator": "ascii4_nonascii1",
            "over_budget": over,
            "excess_tokens": max(0, tokens - self.compression_token_threshold),
            "status": status,
            "protected_fact_count": len(protected),
            "semantic_candidate_ids": candidate_ids if over and self.mode == "compressed" else [],
            "semantic_summary_ids": summary_ids if over and self.mode == "compressed" else [],
        }

    def to_dict(self) -> dict[str, Any]:
        # Legacy Python attribute names remain for caller compatibility; the wire
        # format has one authoritative representation, shared by prompts and saves.
        value = asdict(self)
        active = {key: value.pop(name) for name, key in _ACTIVE_FIELDS.items()}
        facts = value.pop("verified_facts")
        return {"schema_version": 2, **value, "active": active, "facts": facts,
                "budget": self.budget_status()}

    def context(self) -> dict[str, Any]:
        """Prompt content only; lifecycle metadata stays in the saved memory/trace."""
        if self.mode == "off":
            return {}
        active = {key: getattr(self, name) for name, key in _ACTIVE_FIELDS.items()}
        facts = [{key: value for key, value in fact.items()
                  if key not in {"id", "created_turn", "last_used_turn"}}
                 for fact in self.verified_facts]
        summaries = [{key: value for key, value in item.items()
                      if key not in {"id", "created_turn", "source_fact_ids", "input_summary_ids"}}
                     for item in self.summary]
        return deepcopy({"active": active, "facts": facts, "summary": summaries})

    def estimated_tokens(self) -> int:
        """Estimate the full stored context for budgeting, before stage projections."""
        if self.mode == "off":
            return 0
        serialized = json.dumps(
            self.context(), ensure_ascii=False, sort_keys=True, default=str
        )
        return max(1, estimate_text_tokens(serialized))

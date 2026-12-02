"""Stage-specific views of memory; stored facts and dialogue remain unchanged."""

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from pipeline.citations import CITATION_PATTERN


def prompt_json(value: Any) -> str:
    """Serialize model data without whitespace outside strings; preserve every value."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def scope_memory(memory: Mapping[str, Any]) -> dict[str, Any]:
    """Topic routing needs entities and constraints, not the full claim archive."""
    active = memory.get("active", {})
    return {key: value for key, value in active.items() if key != "citations"}


def _without_citations(text: str) -> str:
    # Only remove citation markup and whitespace. Preserve numbers, negation,
    # qualifiers and punctuation so different statements cannot collapse together.
    text = CITATION_PATTERN.sub("", text)
    return re.sub(r"\s+", "", re.sub(r"\[\d+\]", "", text))


def nlu_memory(memory: Mapping[str, Any], history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Refer to verbatim recent claims instead of sending their text twice.

    Keep provenance on each reference. Older facts and summaries still carry their
    complete text, including when a similarly worded claim belongs to another paper.
    """
    titles = {p["paper_id"]: p["title"] for p in memory.get("active", {}).get("papers", [])}
    messages = [(i, str(m.get("content", ""))) for i, m in enumerate(history)
                if m.get("role") == "assistant"]
    result = dict(memory)
    for field in ("facts", "summary"):
        if field not in memory:
            continue
        entries = []
        for fact in memory[field]:
            entry = dict(fact)
            text = _without_citations(fact["text"])
            papers = fact.get("source_paper_ids", [])
            for index, content in reversed(messages):
                # A paper's title or raw citation must be present in this answer,
                # not merely somewhere else in the conversation.
                attributed = papers and all(
                    (titles.get(paper) and titles[paper] in content)
                    or any(p == paper for p, _ in CITATION_PATTERN.findall(content))
                    for paper in papers
                )
                if attributed and text and text in _without_citations(content):
                    entry.pop("text")
                    entry["history_message"] = index
                    break
            entries.append(entry)
        result[field] = entries
    return result


def question_context(user_message: str, history: Sequence[Mapping[str, Any]], *,
                     nlu: Mapping[str, Any] | None = None,
                     memory: Mapping[str, Any] | None = None,
                     paper_titles: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Route downstream context using NLU's independent/follow-up contract.

    Independent questions need no old dialogue. Follow-ups retain the recent
    window and recall older claims about the resolved papers, not the entire archive.
    These claims identify what was said; retrieved passages still establish support.
    """
    intent = (nlu or {}).get("intent")
    context = {"user_message": user_message,
               "history": [] if intent == "new_search" else list(history[-6:])}
    if intent != "follow_up" or not memory:
        return context

    def identity(text: str) -> str:
        return re.sub(r"[\W_]+", "", text.casefold())

    references = {identity(value) for field in ("resolved_references", "comparison_targets")
                  for value in nlu.get(field, [])}
    query = identity(nlu.get("standalone_query", ""))
    titles = dict(paper_titles or {})
    titles.update({p['paper_id']: p['title'] for p in memory.get('active', {}).get('papers', [])})
    known_ids = {paper for field in ('facts', 'summary') for fact in memory.get(field, [])
                 for paper in fact.get('source_paper_ids', [])}
    known = [{'paper_id': paper, 'title': titles.get(paper, paper)} for paper in sorted(known_ids)]
    papers = [p for p in known
              if identity(p["paper_id"]) in references or identity(p["title"]) in references
              or (identity(p["title"]) and identity(p["title"]) in query)]
    paper_ids = {p["paper_id"] for p in papers}
    projected = nlu_memory({**memory, 'active': {**memory.get('active', {}), 'papers': known}}, context["history"])
    recalled = [
        {"text": CITATION_PATTERN.sub("", item["text"]).strip(),
         "source_paper_ids": item["source_paper_ids"]}
        for field in ("facts", "summary") for item in projected.get(field, [])
        if "text" in item and paper_ids.intersection(item.get("source_paper_ids", []))
    ]
    if recalled:
        context.update(recalled_papers=papers, recalled_facts=recalled)
    return context

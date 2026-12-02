"""Deterministic Cross-Encoder reranking; model errors propagate to the caller."""

from __future__ import annotations

from pathlib import Path

from sentence_transformers import CrossEncoder

from retrieval.model_versions import MODEL_REVISIONS

_models: dict[tuple[str, str, str], CrossEncoder] = {}


def passage_with_context(chunk: dict) -> str:
    return f"Title: {chunk['title']}\nSection: {chunk.get('section', '')}\nPassage: {chunk['text']}"


def blend_ranks(initial, ranked, retrieval_weight=0.5):
    """Combine one-based ranks. Break equal scores by chunk ID."""
    positions = {cid: rank for rank, cid in enumerate(initial, 1)}
    scores = [(cid, (1 - retrieval_weight) / (5 + rank) + retrieval_weight / (5 + positions[cid]))
              for rank, cid in enumerate(ranked, 1)]
    return sorted(scores, key=lambda hit: (-hit[1], hit[0]))


def get_reranker(
    model_name: str = "BAAI/bge-reranker-base",
    device: str = "cpu",
    cache_dir: Path | None = None,
) -> CrossEncoder:
    key = (model_name, device, str(cache_dir or ""))
    if key not in _models:
        _models[key] = CrossEncoder(
            model_name,
            device=device,
            cache_folder=str(cache_dir) if cache_dir else None,
            revision=MODEL_REVISIONS.get(model_name),
        )
    return _models[key]


def rerank(
    query: str,
    candidates: list[tuple[str, str]],
    top_k: int = 5,
    *,
    model_name: str = "BAAI/bge-reranker-base",
    device: str = "cpu",
    cache_dir: Path | None = None,
    model=None,
) -> list[tuple[str, float]]:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for chunk_id, text in candidates:
        if chunk_id not in seen:
            unique.append((chunk_id, text))
            seen.add(chunk_id)
    if not query.strip() or not unique:
        return []
    scorer = model or get_reranker(model_name, device, cache_dir)
    raw_scores = scorer.predict([(query, text) for _, text in unique])
    scored = [
        (chunk_id, float(score)) for (chunk_id, _), score in zip(unique, raw_scores)
    ]
    scored.sort(key=lambda hit: (-hit[1], hit[0]))
    return scored[:top_k]

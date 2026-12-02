from __future__ import annotations

import pytest

import retrieval.hybrid_search as hybrid_module
from retrieval.config import RetrievalConfig
from retrieval.fuse import reciprocal_rank_fusion
from retrieval.hybrid_search import HybridSearcher
from retrieval.rerank import rerank


def test_rrf_deduplicates_within_each_ranking_and_is_deterministic():
    first = reciprocal_rank_fusion([["a", "a", "b"], ["b", "a"]], k=60)
    second = reciprocal_rank_fusion([["a", "a", "b"], ["b", "a"]], k=60)
    assert first == second
    assert [item[0] for item in first] == ["a", "b"]
    expected_a = 1 / 61 + 1 / 62
    assert first[0][1] == pytest.approx(expected_a)


def test_rrf_rejects_invalid_constant():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], 0)


class FakeReranker:
    def predict(self, pairs):
        return [len(text) for _, text in pairs]


class BrokenReranker:
    def predict(self, _pairs):
        raise RuntimeError("model failed")


def test_cross_encoder_rerank_order_dedup_and_explicit_error():
    candidates = [("short", "x"), ("long", "xxxx"), ("long", "duplicate")]
    assert rerank("q", candidates, 2, model=FakeReranker())[0][0] == "long"
    with pytest.raises(RuntimeError, match="model failed"):
        rerank("q", candidates, 2, model=BrokenReranker())


def test_hybrid_metadata_filter_and_scores(monkeypatch, tmp_path):
    config = RetrievalConfig(corpus_dir=tmp_path, rerank_top_n=5)
    searcher = HybridSearcher(config)
    searcher._chunks = {
        "a": {"chunk_id": "a", "paper_id": "p1", "title": "A", "section": "Method", "source": "s1", "chunk_index": 0, "text": "alpha"},
        "b": {"chunk_id": "b", "paper_id": "p2", "title": "B", "section": "Results", "source": "s2", "chunk_index": 0, "text": "beta"},
    }
    monkeypatch.setattr(hybrid_module, "search_dense", lambda *a, **k: [("a", .9), ("b", .8)])
    monkeypatch.setattr(hybrid_module, "search_sparse", lambda *a, **k: [("b", 4.0), ("a", 2.0)])
    results = searcher.candidates("query", filters={"paper_ids": ["p2"]})
    assert [item["chunk_id"] for item in results] == ["b"]
    assert results[0]["dense_score"] == .8
    assert results[0]["sparse_score"] == 4.0


def test_retrieve_invalid_id_and_context(monkeypatch, tmp_path):
    searcher = HybridSearcher(RetrievalConfig(corpus_dir=tmp_path))
    searcher._chunks = {}
    assert searcher.retrieve("missing") is None
    with pytest.raises(ValueError):
        searcher.retrieve("missing", -1)


@pytest.mark.parametrize('field,value', [
    ('dense_top_k', 99), ('sparse_top_k', 99), ('rrf_k', 30),
    ('rerank_top_n', 25), ('result_top_k', 9), ('random_seed', 123),
    ('max_second_retrievals', 2), ('batch_size', 4),
])
def test_searcher_cache_uses_complete_configuration(tmp_path, field, value):
    from dataclasses import replace

    config = RetrievalConfig(corpus_dir=tmp_path)
    original = hybrid_module.get_searcher(config)
    changed = hybrid_module.get_searcher(replace(config, **{field: value}))
    assert changed is not original
    assert getattr(changed.config, field) == value
    assert hybrid_module.get_searcher(replace(config)) is original


def test_fusion_keeps_a_strong_single_channel_hit_above_shared_tail_hits():
    dense = ['semantic-best'] + [f'd{i}' for i in range(18)] + ['shared-tail']
    sparse = ['keyword-best'] + [f's{i}' for i in range(18)] + ['shared-tail']
    old = dict(reciprocal_rank_fusion([dense, sparse], k=60))
    assert old['shared-tail'] > old['semantic-best']
    ranked = dict(reciprocal_rank_fusion([dense, sparse], k=RetrievalConfig().rrf_k))
    assert ranked['semantic-best'] > ranked['shared-tail']
    assert ranked['keyword-best'] > ranked['shared-tail']


def test_default_hybrid_retains_both_channels_until_reranking(monkeypatch, tmp_path):
    searcher = HybridSearcher(RetrievalConfig(corpus_dir=tmp_path))
    dense_ids = [f'd{i}' for i in range(20)]
    sparse_ids = [f's{i}' for i in range(20)]
    searcher._chunks = {cid: {'chunk_id': cid, 'paper_id': 'p', 'title': 'Example', 'text': cid}
                        for cid in dense_ids + sparse_ids}
    monkeypatch.setattr(hybrid_module, 'search_dense', lambda *a, **kw: [(c, 1) for c in dense_ids])
    monkeypatch.setattr(hybrid_module, 'search_sparse', lambda *a, **kw: [(c, 1) for c in sparse_ids])

    def rerank(query, candidates, top_k, **kwargs):
        assert query == 'English query' and top_k == 40
        assert all(text.startswith('Title: Example\nSection: ') for _, text in candidates)
        assert {cid for cid, _ in candidates} == set(dense_ids + sparse_ids)
        # Evidence ranked last by one channel can still be best for the reranker.
        return [('d19', 10), ('s19', 9)]

    monkeypatch.setattr(hybrid_module, 'rerank', rerank)
    hits = searcher.search('query', sparse_query='English query', top_k=2)
    assert [hit['chunk_id'] for hit in hits] == ['d19', 's19']


def test_hybrid_rerank_combines_both_ranks_before_taking_top_k(monkeypatch):
    searcher = HybridSearcher(RetrievalConfig())
    pool = [dict(chunk_id=cid, title=cid, text='source text', rrf_score=1/rank)
            for rank, cid in enumerate('abcdef', 1)]
    def score(query, pairs, top_k, **kwargs):
        return list(zip('cbdefa', range(6, 0, -1)))[:top_k]
    monkeypatch.setattr(hybrid_module, 'rerank', score)
    hits = searcher.rerank_candidates('question', pool, 2)
    assert [hit['chunk_id'] for hit in hits] == ['c', 'b']
    assert hits[0]['rerank_score'] == 6
    assert hits[0]['score'] == pytest.approx(.5 / 6 + .5 / 8)
    assert hits[0]['text'] == 'source text'

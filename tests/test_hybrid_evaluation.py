"""Retrieval tuning must keep papers together and exclude validation labels."""

from copy import deepcopy
import json

from eval.compare_hybrid_fusion import paper_split, read_source, summarize, tune


def test_public_report_reuses_the_same_frozen_queries_as_local_results(tmp_path):
    rows = [{'id': 'r1', 'query': 'question', 'sparse_query_en': 'question', 'gold': ['p:c1']}]
    (tmp_path / 'per_sample.jsonl').write_text(json.dumps(rows[0]) + '\n')
    report = tmp_path / 'component.json'
    report.write_text(json.dumps({'cases': {'retrieval': rows}, 'retrieval_optimization': {'later': True}}))
    assert read_source(tmp_path) == read_source(report) == rows


def test_split_keeps_all_questions_about_the_same_paper_together():
    rows = [{'id': f'{paper}-{i}', 'gold': [f'{paper}:{i}']}
            for paper in ('p1', 'p2', 'p3', 'p4') for i in range(3)]
    split = paper_split(rows)
    assert split == paper_split(list(reversed(rows)))
    assert sum(value == 'development' for value in split.values()) == 6
    for paper in ('p1', 'p2', 'p3', 'p4'):
        assert len({split[f'{paper}-{i}'] for i in range(3)}) == 1


def test_validation_gold_and_rankings_cannot_change_tuned_parameter():
    rows = [
        {'id': 'dev', 'gold': ['d1'], 'rankings': {'dense': ['d1', 'd2'], 'bm25_en': ['d2']}},
        {'id': 'test', 'gold': ['old'], 'rankings': {'dense': ['old'], 'bm25_en': ['old']}},
    ]
    split = {'dev': 'development', 'test': 'validation'}
    result = tune(rows, split)
    changed = deepcopy(rows)
    changed[1].update(gold=['new'], rankings={'dense': [], 'bm25_en': []})
    assert tune(changed, split) == result
    assert all(trial['queries'] == 1 for trial in result['trials'])


def test_summary_counts_losses_and_does_not_drop_missed_questions():
    rows = [
        {'id': 'a', 'gold': ['gold'], 'split': 'development',
         'rankings': {'dense': ['gold'], 'hybrid': ['other']}},
        {'id': 'b', 'gold': ['gold'], 'split': 'validation',
         'rankings': {'dense': [], 'hybrid': ['gold']}},
    ]
    result = summarize(rows)
    assert result['all']['queries'] == 2
    assert result['all']['metrics']['hybrid']['recall@5'] == .5
    assert result['all']['hybrid_gains_vs_dense'] == ['b']
    assert result['all']['hybrid_losses_vs_dense'] == ['a']
    assert result['validation']['metrics']['dense']['recall@5'] == 0

import pytest

from eval.compare_reranking import document, metrics, validate_labels


def test_relevant_labels_require_real_support_not_invented_quotes():
    chunks = [{'text': 'The validation function checks the goal.'}]
    valid = {'labels': [{'id': 0, 'grade': 2, 'sentences': [0]}]}
    assert validate_labels(valid, chunks)[0]['quotes'] == [chunks[0]['text']]
    with pytest.raises(ValueError, match='sentence'):
        validate_labels({'labels': [{'id': 0, 'grade': 2, 'sentences': [99]}]}, chunks)
    with pytest.raises(ValueError, match='exactly once'):
        validate_labels({'labels': []}, chunks)


def test_alternative_evidence_counts_without_erasing_original_gold_metric():
    result = metrics(['alternative', 'unrelated'], {'gold': 2, 'alternative': 2, 'unrelated': 0}, ['gold'])
    assert result['hit@5'] == 1
    assert result['original_hit@5'] == 0
    assert result['recall@5'] == .5
    assert 0 < result['ndcg@5'] < 1


def test_metadata_does_not_replace_or_truncate_evidence():
    chunk = {'title': 'Paper A', 'section': 'Results', 'text': 'Only under condition X: 34%.'}
    text = document(chunk, True)
    assert text.endswith(chunk['text'])
    assert 'Paper A' in text and 'Results' in text
    assert document(chunk, False) == chunk['text']


def test_repair_calls_and_resumed_runs_share_the_annotation_budget(tmp_path):
    from types import SimpleNamespace
    from eval.compare_reranking import JudgeBudget

    client = SimpleNamespace(config={'max_tokens': 1024}, usage_calls=[])
    def complete(stage, prompt):
        client.usage_calls.append({'input_tokens': 2000, 'output_tokens': 300})
        return 'ok'

    budget = JudgeBudget(tmp_path, .05)
    assert budget.complete(client, complete, 'judge', 'question') == 'ok'
    resumed = JudgeBudget(tmp_path, .05)
    assert resumed.spent == pytest.approx(.0261)
    with pytest.raises(RuntimeError, match='budget'):
        resumed.complete(client, complete, 'judge', 'repair')
    assert len(client.usage_calls) == 1

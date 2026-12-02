"""Token comparisons must include all task calls and keep judge cost separate."""

import pytest

from eval.run_token_efficiency import (
    ROOT, build_fixture, conversation_bootstrap, evaluation_groups, read_jsonl, summarize_records,
)


def call(stage, inputs, outputs):
    return {'stage': stage, 'input_tokens': inputs, 'output_tokens': outputs}


def test_accounting_counts_repairs_compression_and_failed_turns_without_double_counting():
    records = [
        {'calls': [call('Generate', 100, 20), call('Generate', 120, 30),
                   call('MemoryCompress', 40, 10), call('MemoryCompressAudit', 50, 10)],
         'trace_status': 'ok', 'elapsed_seconds': 3, 'expected_action': 'answer', 'action': 'answer'},
        {'calls': [call('Grounding', 70, 10)], 'trace_status': 'degraded', 'elapsed_seconds': 1,
         'expected_action': 'answer', 'action': 'refuse'},
    ]
    judgments = [{'correct': True, 'grounded': True, 'calls': [call('Judge', 200, 20)]},
                 {'correct': False, 'grounded': True, 'calls': [call('Judge', 100, 10)]}]
    summary = summarize_records(records, judgments)
    assert summary['total_tokens'] == 460
    assert summary['mean_tokens_per_turn'] == 230
    assert summary['api_calls'] == 5
    assert summary['judge_tokens'] == 330
    assert summary['correct_and_grounded_turns'] == 1
    assert summary['trace_ok_turns'] == 1
    assert summary['stages']['Generate']['calls'] == 2


def test_missing_provider_usage_cannot_be_reported_as_savings():
    with pytest.raises(ValueError, match='Missing API usage'):
        summarize_records([{'calls': [call('Generate', None, None)],
                            'trace_status': 'degraded', 'elapsed_seconds': 1}], [])


def test_judge_cannot_reward_refusing_an_answerable_question():
    records = [{'calls': [call('Reflect', 100, 20)], 'trace_status': 'ok', 'elapsed_seconds': 1,
                'expected_action': 'answer', 'action': 'clarify'}]
    judgments = [{'correct': True, 'grounded': True, 'calls': [call('Judge', 100, 20)]}]
    summary = summarize_records(records, judgments)
    assert summary['raw_judge_passes'] == 1
    assert summary['correct_and_grounded_turns'] == 0
    assert summary['expected_action_turns'] == 0


def test_full_fixture_has_complete_dialogues_and_does_not_double_count_e70():
    # Fixture construction needs the downloaded public chunks, not model inference.
    if not (ROOT / 'corpus/chunks.jsonl').exists():
        pytest.skip('public corpus has not been prepared')
    fixture = build_fixture(ROOT, 'full')
    rows = fixture['rows']
    assert len(rows) == len({r['id'] for r in rows}) == 220
    assert sum(r['id'].startswith('M-') for r in rows) == 120
    assert sum(r['id'].startswith('LM-') for r in rows) == 96
    members = {r['source_turn_id'] for r in read_jsonl(ROOT / 'eval/data/E.jsonl')}
    assert len(members) == 70 and members <= {r['id'] for r in rows}
    assert not any(r['id'].startswith('E-') for r in rows)
    groups = evaluation_groups(rows, members)
    assert [len(groups[k]) for k in ('main_dialogues', 'long_dialogues', 'auxiliary', 'e70_subset')] == [120, 96, 4, 70]
    assert set(groups['e70_subset']) <= set(groups['main_dialogues'])
    assert sorted(groups['main_dialogues'] + groups['long_dialogues'] + groups['auxiliary']) == list(range(220))


def test_uncertainty_resamples_whole_paired_dialogues_not_individual_turns():
    rows = [{'dialogue': 'a'}, {'dialogue': 'a'}, {'dialogue': 'b'}, {'dialogue': 'b'}]
    # Each complete conversation saves 20%; its individual turns vary greatly.
    records = {
        'baseline': [{'calls': [call('Generate', n, 0)]} for n in (90, 10, 30, 70)],
        'optimized': [{'calls': [call('Generate', n, 0)]} for n in (5, 75, 75, 5)],
    }
    result = conversation_bootstrap(rows, records, samples=200)
    assert result['conversations'] == 2
    assert result['percentile_95_interval'] == pytest.approx([.2, .2])

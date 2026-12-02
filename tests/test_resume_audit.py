"""Audit accounting must preserve failures and match the current stage API."""
import json
from pathlib import Path

from eval.resume_audit import AuditClient, FixedGuard, FixedNLU, NoReflect, save, summarize


def test_component_controls_accept_current_pipeline_keywords():
    row = {'intent': 'new_search', 'standalone_query': 'Self-RAG 的贡献？',
           'resolved_references': [], 'required_constraints': [], 'comparison_targets': []}
    assert FixedGuard().run('question', {}, [])['request']['search_source'] == 'local'
    nlu = FixedNLU(row, 'What are the contributions of Self-RAG?').run(
        'question', [], {}, request_scope={}, online_enabled=False)
    assert nlu['knowledge_mode'] == 'paper'
    assert nlu['sparse_query_en']
    assert NoReflect().run('question', [{'chunk_id': 'c'}], 1, 0, context={})['action'] == 'answer'


def test_failed_retrieval_stays_in_denominator(tmp_path):
    rows = [{'id': 'r1', 'task': 'retrieval_audit', 'status': 'ok',
             'gold': ['c1'], 'rankings': {'dense': ['c1']}},
            {'id': 'r2', 'task': 'retrieval_audit', 'status': 'failed', 'gold': ['c2']}]
    save(tmp_path / 'units' / 'retrieval.json', {'predictions': rows})
    report = summarize(tmp_path, {'R': [{}, {}], 'M': [], 'E': []})
    assert report['retrieval_paired']['metrics']['dense'] == {'hits': 1, 'rate': .5}
    assert report['retrieval_paired']['failed'] == 1


def test_cache_replay_restores_logical_usage_without_billing_twice(tmp_path, monkeypatch):
    class Backend:
        def __init__(self, config):
            self.model = config['model']
            self.usage_calls = []

        def complete(self, stage, prompt):
            self.usage_calls.append({'stage': stage, 'model': self.model,
                                     'input_tokens': 10, 'output_tokens': 2, 'status': 'completed'})
            return 'answer'

    monkeypatch.setattr('eval.resume_audit.NativeProviderClient', Backend)
    config = {'model': 'test', 'custom_api_key': 'private-value'}
    first = AuditClient(config, tmp_path)
    second = AuditClient(config, tmp_path)
    assert first.complete('Generate', 'question') == second.complete('Generate', 'question') == 'answer'
    assert first.input_tokens == second.input_tokens == 10
    assert second.usage_calls[0]['cache_replay']
    assert not second.backend.usage_calls
    assert 'private-value' not in next(tmp_path.glob('*.json')).read_text(encoding='utf-8')

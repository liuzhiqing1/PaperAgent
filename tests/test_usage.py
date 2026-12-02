"""Meter provider-reported tokens without confusing calls, history and estimates."""

import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent import AgentState
from pipeline.client import NativeProviderClient
from pipeline.memory import ResearchMemory
from pipeline.orchestrator import ResearchPipeline
from pipeline.usage import summarize_usage
from providers import AssistantTurn, stream_anthropic, stream_openai_compat
from tests.support import WEB_HEADERS, allow_guard, general_nlu, wait_web_job
from web.app import create_app
from web.presentation import session_metrics


def test_repair_calls_count_once_and_turn_totals_do_not_accumulate_twice(monkeypatch, tmp_path):
    outputs = [(json.dumps(allow_guard()), 100, 10), ('invalid JSON', 200, 20),
               (json.dumps(general_nlu()), 300, 30), ('RAG 结合检索资料生成回答。', 400, 40)] * 2
    def stream(**kwargs):
        text, inputs, outputs_count = outputs.pop(0)
        yield AssistantTurn(text, [], inputs, outputs_count)
    monkeypatch.setattr('pipeline.client.stream', stream)
    client = NativeProviderClient({'model': 'deepseek-flash'})
    pipeline = ResearchPipeline({'retrieval': {'corpus_dir': str(tmp_path)}}, client=client)
    state = AgentState()
    for _ in range(2):
        usage = pipeline.run('RAG 是什么？', state).usage
        assert (usage['input_tokens'], usage['output_tokens'], usage['total_tokens']) == (1000, 100, 1100)
        assert usage['peak_input_tokens'] == 400  # A context length is not all calls summed.
        assert usage['call_count'] == usage['reported_calls'] == 4
        assert [call['stage'] for call in usage['calls']] == ['Guardrails', 'NLU', 'NLU', 'Generate']
        assert not usage['peak_input_estimated']
        assert 'invalid JSON' not in json.dumps(usage)
    assert (state.total_input_tokens, state.total_output_tokens) == (2000, 200)


def test_missing_usage_and_failed_calls_stay_unknown_not_zero(monkeypatch):
    def unreported(**kwargs):
        yield AssistantTurn('done', [], 0, 0, usage_reported=False)
    monkeypatch.setattr('pipeline.client.stream', unreported)
    client = NativeProviderClient({'model': 'deepseek-flash'})
    client.complete('Generate', '中英 mixed request')
    usage = summarize_usage(client.usage_calls)
    assert usage['call_count'] == 1 and usage['reported_calls'] == 0
    assert usage['input_tokens'] is None and usage['output_tokens'] is None
    assert usage['total_tokens'] is None
    assert usage['peak_input_tokens'] > 0 and usage['peak_input_estimated']

    def failure(**kwargs):
        raise ConnectionError('API unavailable')
    monkeypatch.setattr('pipeline.client.stream', failure)
    with pytest.raises(ConnectionError):
        client.complete('Memory', 'compress memory')
    usage = summarize_usage(client.usage_calls)
    assert usage['call_count'] == 2 and usage['failed_calls'] == 1
    assert usage['total_tokens'] is None


def test_partial_reports_preserve_known_consumption_and_zero_calls(monkeypatch):
    responses = iter([AssistantTurn('one', [], 7, 3), AssistantTurn('two', [], 0, 0, usage_reported=False)])
    monkeypatch.setattr('pipeline.client.stream', lambda **kwargs: iter([next(responses)]))
    client = NativeProviderClient({'model': 'deepseek-flash'})
    client.complete('Generate', 'answer')
    client.complete('Grounding', 'audit')
    usage = summarize_usage(client.usage_calls)
    assert (usage['input_tokens'], usage['output_tokens'], usage['reported_calls']) == (7, 3, 1)
    assert usage['call_count'] == 2 and usage['peak_input_estimated']
    unused = summarize_usage([])
    assert unused['total_tokens'] == unused['call_count'] == unused['peak_input_tokens'] == 0


@pytest.mark.parametrize('reported', [False, True])
def test_openai_adapter_distinguishes_missing_usage_from_reported_zero(monkeypatch, reported):
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='done', tool_calls=[]))], usage=None)
        if reported:
            yield SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0))
    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=lambda **kwargs:
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))))
    events = list(stream_openai_compat('test', 'https://example.invalid', 'gpt-4o', 'system', [], [], {}))
    completed = next(event for event in events if isinstance(event, AssistantTurn))
    assert completed.usage_reported is reported
    assert calls[0]['stream_options'] == {'include_usage': True}


def test_anthropic_context_includes_cached_input(monkeypatch):
    class Reply:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def __iter__(self):
            return iter([])
        def get_final_message(self):
            return SimpleNamespace(content=[], usage=SimpleNamespace(
                input_tokens=100, cache_creation_input_tokens=50, cache_read_input_tokens=200, output_tokens=25))
    monkeypatch.setitem(sys.modules, 'anthropic', SimpleNamespace(Anthropic=lambda **kwargs:
        SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Reply()))))
    completed = list(stream_anthropic('test', 'claude-test', 'system', [], [], {}))[-1]
    assert (completed.in_tokens, completed.out_tokens) == (350, 25)


def test_context_uses_recent_messages_and_prompt_memory_not_all_history():
    memory = ResearchMemory(mode='compressed', entities=['RAG'])
    messages = [{'role': 'user' if i % 2 == 0 else 'assistant', 'content': '近期内容'} for i in range(6)]
    state = asdict(AgentState(messages=messages, research_memory=memory.to_dict()))
    recent = session_metrics(state, [])['context']
    state['messages'] = [{'role': 'assistant', 'content': '很早的长对话' * 5000}] + messages
    assert session_metrics(state, [])['context'] == recent
    assert recent['recent_messages'] == 6 and recent['memory_tokens'] == memory.estimated_tokens()
    assert recent['estimated_tokens'] == recent['history_tokens'] + recent['memory_tokens']
    state['memory_mode'] = 'off'
    state['research_memory'] = ResearchMemory(mode='off').to_dict()
    context = session_metrics(state, [])['context']
    assert context['memory_tokens'] == 0 and context['memory_budget'] is None


def test_legacy_sessions_keep_totals_without_inventing_call_counts():
    metrics = session_metrics({'total_input_tokens': 70, 'total_output_tokens': 30},
                              [{'status': 'completed', 'result': {'answer_html': 'old answer'}}])
    assert metrics['usage']['total_tokens'] == 100
    assert metrics['usage']['untracked_turns'] == 1
    assert metrics['usage']['call_count'] == 0


def test_web_metrics_survive_restart_and_session_isolation(monkeypatch, tmp_path):
    def stream(**kwargs):
        system = kwargs['system']
        text = (json.dumps(allow_guard()) if 'Guardrails contract' in system else
                json.dumps(general_nlu()) if 'NLU contract' in system else 'RAG 结合检索资料生成回答。')
        yield AssistantTurn(text, [], 10, 5)
    monkeypatch.setattr('pipeline.client.stream', stream)
    config = {'model': 'deepseek-flash', 'retrieval': {'corpus_dir': str(tmp_path / 'corpus')}}
    root = tmp_path / 'data'
    def app():
        return create_app(config, root, pipeline_factory=ResearchPipeline.with_native_provider)
    with TestClient(app(), headers=WEB_HEADERS) as client:
        sid = client.post('/api/sessions').json()['id']
        for _ in range(2):
            job = wait_web_job(client, client.post(f'/api/sessions/{sid}/messages', json={'question': 'RAG 是什么'}).json())
            assert job['result']['usage']['total_tokens'] == 45
            assert job['result']['usage']['peak_input_tokens'] == 10
        metrics = client.get(f'/api/sessions/{sid}').json()['metrics']
        assert metrics['usage']['total_tokens'] == 90
        assert metrics['usage']['call_count'] == 6
        assert metrics['usage']['untracked_turns'] == 0
        assert metrics['context']['recent_messages'] == 4
        assert 'RAG' not in json.dumps(metrics)  # Numbers only, no private prompt text.
        other = client.post('/api/sessions').json()['id']
        assert client.get(f'/api/sessions/{other}').json()['metrics']['usage']['total_tokens'] == 0
    with TestClient(app(), headers=WEB_HEADERS) as client:
        assert client.get(f'/api/sessions/{sid}').json()['metrics'] == metrics

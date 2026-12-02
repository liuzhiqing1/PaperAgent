"""Durable boundaries survive a new pipeline/process without repeating prior work."""

import json
import subprocess
import sys
import threading
from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from pipeline.checkpoints import (
    CheckpointConflict,
    CheckpointStore,
    ExecutionInterrupted,
)
from pipeline.orchestrator import ResearchPipeline
from pipeline.state import AgentState
from tests.support import WEB_HEADERS, FakeSearcher, standard_client, wait_web_job
from web.app import create_app
from web.store import Store


def make(config, store, **kwargs):
    return ResearchPipeline(config, client=standard_client(), searcher=FakeSearcher(),
                            checkpointer=store.saver, **kwargs)


@pytest.fixture
def runtime(tmp_path):
    return {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}


@pytest.mark.parametrize("node,next_node", [
    ("Guardrails", "NLU"), ("NLU", "Retrieve"), ("Retrieve", "Rerank"),
    ("Rerank", "Reflect"), ("Reflect", "Generate"), ("Generate", "Memory"),
])
def test_every_boundary_resumes_without_rerunning_completed_nodes(tmp_path, runtime, node, next_node):
    path = tmp_path / "checkpoints.sqlite3"
    state = AgentState()
    store = CheckpointStore(path)
    pipeline = make(runtime, store, interrupt_after=[node])
    with pytest.raises(ExecutionInterrupted):
        pipeline.run("method", state, execution_id="turn1")
    snapshot = pipeline.graph.get_state(pipeline._graph_config("turn1"))
    assert snapshot.next == (next_node,)
    first_trace = asdict(snapshot.values["trace"])
    first_input = pipeline.client.input_tokens
    assert state.turn_count == 0 and not state.messages
    store.close()

    store = CheckpointStore(path)
    resumed = make(runtime, store)
    events = []
    resumed.set_event_handler(events.append)
    result = resumed.resume("turn1", state)
    assert result.action == "answer" and result.trace.status == "ok"
    assert len(result.trace.stages) == 7
    count = len(first_trace["stages"])
    assert asdict(result.trace)["stages"][:count] == first_trace["stages"]
    assert resumed.searcher.calls == (1 if node in {"Guardrails", "NLU"} else 0)
    assert state.total_input_tokens == first_input + resumed.client.input_tokens
    assert state.turn_count == 1 and len(state.messages) == 2
    committed = asdict(state)
    resumed.resume("turn1", state)
    assert asdict(state) == committed
    assert any("继续" in e.get("message", "") for e in events)
    store.close()


def test_completed_graph_before_session_commit_is_replayed_once(tmp_path, runtime, monkeypatch):
    class Crash(BaseException):
        pass

    store = CheckpointStore(tmp_path / "checkpoints.sqlite3")
    pipeline = make(runtime, store)
    monkeypatch.setattr(pipeline, "_commit", lambda *a, **k: (_ for _ in ()).throw(Crash()))
    state = AgentState()
    with pytest.raises(Crash):
        pipeline.run("method", state, execution_id="final")
    assert pipeline.graph.get_state(pipeline._graph_config("final")).next == ()
    resumed = make(runtime, store)
    result = resumed.run("method", state, execution_id="final")
    assert result.action == "answer" and state.turn_count == 1
    assert resumed.client.input_tokens == resumed.searcher.calls == 0
    resumed.run("method", state, execution_id="final")
    assert state.turn_count == 1
    store.close()


def test_stale_question_session_model_and_index_are_rejected(tmp_path, runtime):
    store = CheckpointStore(tmp_path / "checkpoints.sqlite3")
    pipeline = make(runtime, store, interrupt_after=["Retrieve"])
    state = AgentState()
    with pytest.raises(ExecutionInterrupted):
        pipeline.run("method", state, execution_id="stale")
    with pytest.raises(CheckpointConflict, match="question"):
        pipeline.run("different", state, execution_id="stale")
    state.messages.append({"role": "user", "content": "later turn"})
    with pytest.raises(CheckpointConflict, match="session"):
        pipeline.resume("stale", state)
    with pytest.raises(CheckpointConflict, match="model"):
        make({**runtime, "model": "other"}, store).resume("stale", AgentState())
    pipeline.config.corpus_dir.mkdir(parents=True)
    pipeline.config.manifest_path.write_text('{"version":2}', encoding="utf-8")
    with pytest.raises(CheckpointConflict, match="index"):
        pipeline.resume("stale", AgentState())
    store.close()


def test_resume_keeps_reflect_back_edge_and_retry_budget(tmp_path, runtime):
    retry = {"action": "retrieve_again", "sufficient": False, "missing_information": "detail",
             "reason": "more evidence", "rewritten_query": "more evidence"}
    store = CheckpointStore(tmp_path / "checkpoints.sqlite3")
    pipeline = ResearchPipeline(runtime, client=standard_client(Reflect=json.dumps(retry)),
                                searcher=FakeSearcher(), checkpointer=store.saver,
                                interrupt_after=["Reflect"])
    state = AgentState()
    with pytest.raises(ExecutionInterrupted):
        pipeline.run("method", state, execution_id="loop")
    assert pipeline.graph.get_state(pipeline._graph_config("loop")).next == ("Retrieve",)
    resumed = ResearchPipeline(runtime, client=standard_client(Reflect=json.dumps(retry)),
                               searcher=FakeSearcher(), checkpointer=store.saver)
    result = resumed.resume("loop", state)
    assert result.action == "refuse" and resumed.searcher.calls == 1
    assert len(state.retrieval_state["attempts"]) == 2 and state.turn_count == 1
    assert state.retrieval_state["reflection"]["source"] == "policy"
    store.close()


def test_separate_execution_ids_do_not_mix_state(tmp_path, runtime):
    store = CheckpointStore(tmp_path / "checkpoints.sqlite3")
    for eid in ("alice", "bob"):
        with pytest.raises(ExecutionInterrupted):
            make(runtime, store, interrupt_after=["NLU"]).run(eid, AgentState(), execution_id=eid)
    state = AgentState()
    make(runtime, store).run("alice", state, execution_id="alice")
    assert state.messages[0]["content"] == "alice"
    assert store.exists("bob")
    store.delete("alice")
    assert not store.exists("alice") and store.exists("bob")
    store.close()


def test_checkpoint_survives_fresh_python_process(tmp_path, runtime):
    path = tmp_path / "process.sqlite3"
    code = '''
import sys
from pipeline.checkpoints import CheckpointStore, ExecutionInterrupted
from pipeline.orchestrator import ResearchPipeline
from pipeline.state import AgentState
from tests.support import standard_client, FakeSearcher
store = CheckpointStore(sys.argv[1])
pipeline = ResearchPipeline(client=standard_client(), searcher=FakeSearcher(),
    checkpointer=store.saver, interrupt_after=['Retrieve'])
try:
    pipeline.run('method', AgentState(), execution_id='process')
except ExecutionInterrupted:
    pass
store.close()
'''
    subprocess.run([sys.executable, "-c", code, str(path)], check=True, capture_output=True)
    store = CheckpointStore(path)
    # Use the identical runtime configuration used by the subprocess.
    pipeline = make({}, store)
    result = pipeline.resume("process", AgentState())
    assert result.action == "answer" and pipeline.searcher.calls == 0
    store.close()


def factory(config):
    return ResearchPipeline(config, client=standard_client(), searcher=FakeSearcher())


def test_web_manual_resume_and_checkpoint_cleanup(tmp_path, runtime):
    def interrupted(config):
        return ResearchPipeline(config, client=standard_client(), searcher=FakeSearcher(),
                                interrupt_after=["Retrieve"])

    app = create_app(runtime, tmp_path / "web", pipeline_factory=interrupted)
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        job = wait_web_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": "method"}).json())
        assert job["status"] == "error"
        workspace = app.state.workspace
        workspace.pipeline_factory = factory
        resumed = client.post(f"/api/jobs/{job['id']}/resume")
        assert resumed.status_code == 202
        assert wait_web_job(client, resumed.json())["status"] == "completed"
        assert client.post(f"/api/jobs/{job['id']}/resume").status_code == 409
        assert json.loads(workspace.store.session(sid)["state"])["turn_count"] == 1
        assert client.get("/api/status").json()["durable_checkpoints"] is True
        assert workspace.checkpoints.exists(job['id'])
        assert client.delete(f"/api/sessions/{sid}").status_code == 200
        assert not workspace.checkpoints.exists(job['id'])


@pytest.mark.parametrize("node", ["Retrieve", "Memory"])
def test_web_restart_requeues_incomplete_chat_and_uses_saved_node(tmp_path, runtime, node):
    root = tmp_path / "web"
    store = Store(root)
    sid = store.create_session()["id"]
    job_id = store.add_job("chat", {"question": "method"}, sid)
    store.update_job(job_id, "running")
    checkpoints = CheckpointStore(root / "checkpoints.sqlite3")
    pipeline = make({**runtime, "online_enabled": False}, checkpoints, interrupt_after=[node])
    if node == "Memory":
        # The graph finished, but the web transaction was lost before session save.
        pipeline.run("method", AgentState(), execution_id=job_id)
    else:
        with pytest.raises(ExecutionInterrupted):
            pipeline.run("method", AgentState(), execution_id=job_id)
    checkpoints.close()
    observed = []

    def resumed(config):
        pipeline = factory(config)
        observed.append(pipeline)
        return pipeline

    with TestClient(create_app(runtime, root, pipeline_factory=resumed), headers=WEB_HEADERS) as client:
        result = wait_web_job(client, {"id": job_id})
        assert result["status"] == "completed"
        assert observed[0].searcher.calls == 0
        private = json.loads(client.app.state.workspace.store.session(sid)["state"])
        assert private["turn_count"] == 1 and len(private["messages"]) == 2


def test_api_usage_survives_client_recreation_and_credentials_stay_private(tmp_path, runtime, monkeypatch):
    from pipeline.client import NativeProviderClient
    from providers import AssistantTurn
    from tests.support import allow_guard, general_nlu

    secret = "unit-test-private-api-key-never-serialize"
    config = {**runtime, "custom_api_key": secret}
    replies = [(json.dumps(allow_guard()), 100, 10), (json.dumps(general_nlu()), 200, 20)]

    def stream(**kwargs):
        text, inputs, outputs = replies.pop(0)
        yield AssistantTurn(text, [], inputs, outputs)

    monkeypatch.setattr("pipeline.client.stream", stream)
    path = tmp_path / "tokens.sqlite3"
    store = CheckpointStore(path)
    pipeline = ResearchPipeline(config, client=NativeProviderClient(config), searcher=FakeSearcher(),
                                checkpointer=store.saver, interrupt_after=["NLU"])
    state = AgentState()
    with pytest.raises(ExecutionInterrupted):
        pipeline.run("RAG 是什么？", state, execution_id="tokens")
    store.close()
    replies.append(("RAG 结合检索资料生成回答。", 300, 30))
    store = CheckpointStore(path)
    pipeline = ResearchPipeline(config, client=NativeProviderClient(config), searcher=FakeSearcher(), checkpointer=store.saver)
    result = pipeline.resume("tokens", state)
    assert [c['stage'] for c in result.usage['calls']] == ['Guardrails', 'NLU', 'Generate']
    assert result.usage['total_tokens'] == 660
    assert (state.total_input_tokens, state.total_output_tokens) == (600, 60)
    pipeline.resume("tokens", state)
    assert (state.total_input_tokens, state.total_output_tokens) == (600, 60)
    store.close()
    assert secret.encode() not in path.read_bytes()


@pytest.mark.parametrize("assistant_request,action", [("introduce", "answer"), ("refuse_internal", "refuse")])
def test_assistant_subject_intent_is_independent_of_disclosure_action(assistant_request, action):
    pipeline = ResearchPipeline(client=standard_client(Guardrails=json.dumps({"action": assistant_request, "reason": "assistant subject"})),
                                searcher=FakeSearcher())
    result = pipeline.run("关于本助手的问题", AgentState())
    assert result.intent == "meta" and result.action == action
    assert pipeline.searcher.calls == 0


def test_web_restart_recovers_queued_turns_in_order(tmp_path, runtime):
    root = tmp_path / "web"
    store = Store(root)
    sid = store.create_session()["id"]
    jobs = [store.add_job("chat", {"question": q}, sid) for q in ("first", "second")]
    with TestClient(create_app(runtime, root, pipeline_factory=factory), headers=WEB_HEADERS) as client:
        for job_id in jobs:
            assert wait_web_job(client, {"id": job_id})["status"] == "completed"
        state = json.loads(store.session(sid)["state"])
        assert state["turn_count"] == 2
        assert [m["content"] for m in state["messages"] if m["role"] == "user"] == ["first", "second"]


def test_resume_during_failed_attempt_cleanup_keeps_new_live_stream(tmp_path, runtime, monkeypatch):
    def interrupted(config):
        return ResearchPipeline(config, client=standard_client(), searcher=FakeSearcher(), interrupt_after=["Retrieve"])

    app = create_app(runtime, tmp_path / "web", pipeline_factory=interrupted)
    saved, release = threading.Event(), threading.Event()
    workspace = app.state.workspace
    update = workspace.store.update_job

    def pause_cleanup(job_id, status, **kwargs):
        update(job_id, status, **kwargs)
        if status == "error":
            saved.set()
            release.wait(5)

    monkeypatch.setattr(workspace.store, "update_job", pause_cleanup)
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        first = client.post(f"/api/sessions/{sid}/messages", json={"question": "method"}).json()
        assert saved.wait(3)
        try:
            workspace.pipeline_factory = factory
            resumed = client.post(f"/api/jobs/{first['id']}/resume")
            assert resumed.status_code == 202
            new_stream = workspace.live_jobs[first["id"]]
            assert not new_stream.snapshot()["finished"]
        finally:
            release.set()
        result = wait_web_job(client, resumed.json())
        assert result["status"] == "completed"

"""Web workflows with the real pipeline and offline model/retrieval fixtures."""

import json
import threading
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from pipeline.orchestrator import ResearchPipeline
from pipeline.trace import TurnTrace
from tests.support import WEB_HEADERS as HEADERS
from tests.support import (
    FakeSearcher,
    SequenceClient,
    allow_guard,
    general_nlu,
    standard_client,
)
from tests.support import wait_web_job as wait_job
from web.app import create_app
from web.presentation import answer_html, readable_trace
from web.store import Store


def factory(config):
    return ResearchPipeline(config, client=standard_client(), searcher=FakeSearcher())


@pytest.fixture
def setup(tmp_path):
    config = {"model": "deepseek-flash", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    return config, tmp_path / "data"


@pytest.fixture
def client(setup):
    with TestClient(create_app(*setup, pipeline_factory=factory), headers=HEADERS) as value:
        yield value


def upload(client, name="paper.md", content=b"# My paper\nA method for research grounded in evidence."):
    response = client.post("/api/papers", files={"file": (name, content)})
    assert response.status_code == 202
    return wait_job(client, response.json())


def test_pipeline_chat_and_memory_survive_restart(setup):
    with TestClient(create_app(*setup, pipeline_factory=factory), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        result = wait_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": "Explain method"}).json())
        assert result["status"] == "completed"
        assert result["result"]["action"] == "answer"
        assert 'data-reference="1"' in result["result"]["answer_html"]
        assert len(result["result"]["trace"]["stages"]) == 7
        public = json.dumps(client.get(f"/api/sessions/{sid}").json())
        assert "Verified evidence" not in public
        assert "chunk_id" not in public
        assert "research_memory" not in public
        private = json.loads(client.app.state.workspace.store.session(sid)["state"])
        assert private["research_memory"]["facts"]
        assert private["turn_count"] == 1
    observed = []

    def resumed(config):
        pipeline = factory(config)
        run = pipeline.run

        def record(question, state, **kwargs):
            observed.append((len(state.messages), state.turn_count, len(state.research_memory["facts"])))
            return run(question, state, **kwargs)

        pipeline.run = record
        return pipeline

    with TestClient(create_app(*setup, pipeline_factory=resumed), headers=HEADERS) as client:
        assert len(client.get(f"/api/sessions/{sid}").json()["turns"]) == 1
        result = wait_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": "Follow up method"}).json())
        assert result["status"] == "completed"
        assert observed == [(2, 1, 1)]


def test_intro_then_concepts_are_generated_after_session_restore(setup):
    model = SequenceClient(
        json.dumps({"action": "introduce", "reason": "public introduction"}),
        json.dumps(allow_guard('RAG definition')),
        json.dumps(general_nlu(intent="meta")),  # The actual erroneous model classification.
        json.dumps(general_nlu()),
        "RAG 是检索增强生成，先检索资料，再结合资料回答。",
        json.dumps(allow_guard('follow up')),
        json.dumps(general_nlu("RAG 有什么局限", "follow_up")),
        "RAG 的效果受检索质量和资料时效影响。",
    )

    def routed(config):
        return ResearchPipeline(config, client=model, searcher=FakeSearcher())

    with TestClient(create_app(*setup, pipeline_factory=routed), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        intro = wait_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": "介绍你自己"}).json())
        assert "我是 PaperAgent" in intro["result"]["answer_html"]
    with TestClient(create_app(*setup, pipeline_factory=routed), headers=HEADERS) as client:
        for question, expected in (("什么是rag", "检索增强生成"), ("它有什么局限", "检索质量")):
            job = wait_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": question}).json())
            assert job["result"]["action"] == "answer"
            assert expected in job["result"]["answer_html"]
            assert "我是 PaperAgent" not in job["result"]["answer_html"]
        assert len(client.get(f"/api/sessions/{sid}").json()["turns"]) == 3
    assert [stage for stage, _ in model.calls].count("Generate") == 2


def test_originals_and_duplicates(client):
    content = "# 完整文档\n这是用户的完整文件，不应显示切块。\n<script>alert(1)</script>".encode()
    result = upload(client, "../../article.md", content)
    assert result["status"] == "completed"
    pid = result["result"]["paper_id"]
    assert client.get(f"/api/papers/{pid}/original").content == content
    assert client.get(f"/api/papers/{pid}/original").headers["content-type"].startswith("text/plain")
    assert upload(client, "renamed.md", content)["result"]["paper_id"] == pid
    papers = client.get("/api/papers").json()
    assert len(papers) == 1
    assert papers[0]["title"] == "完整文档"
    assert not papers[0]["indexed"]
    assert "text" not in papers[0] and "original" not in papers[0]
    assert not list(client.app.state.workspace.root.glob("upload-*"))


@pytest.mark.parametrize("name,content", [("bad.pdf", b"not pdf"), ("empty.txt", b""), ("bad.txt", b"\xff\xff")])
def test_failed_import_keeps_library_intact(client, name, content):
    result = upload(client, name, content)
    assert result["status"] == "error"
    assert client.get("/api/papers").json() == []
    assert not list(client.app.state.workspace.root.glob("upload-*"))


def test_pdf_original_and_exact_page_locations(client):
    doc = pymupdf.open()
    doc.new_page().insert_text((40, 40), "Title page")
    text = "Retrieval combines external evidence with a language model. " * 4
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 500, 600), text)
    content = doc.tobytes()
    doc.close()
    result = upload(client, "paper.pdf", content)
    pid = result["result"]["paper_id"]
    library = client.app.state.workspace.library
    assert library.reference_pages(pid, [{"text": text}]) == [2]
    assert library.reference_pages(pid, [{"text": "unrelated words " * 20}]) == []
    response = client.get(f"/api/papers/{pid}/original")
    assert response.content == content
    assert response.headers["content-type"] == "application/pdf"


def test_rebuild_failure_does_not_publish_and_success_switches(client, monkeypatch):
    upload(client)
    library = client.app.state.workspace.library
    previous = library.config.corpus_dir

    def fail(config, *, source):
        config.chunks_path.write_text("unfinished", encoding="utf-8")
        raise RuntimeError("failed to load embedding model")

    monkeypatch.setattr("web.library.build_indexes", fail)
    failed = wait_job(client, client.post("/api/library/index").json())
    assert failed["status"] == "error"
    assert library.config.corpus_dir == previous
    assert not client.get("/api/papers").json()[0]["indexed"]
    assert list((library.root / "indexes").iterdir()) == []
    captured = []

    def build(config, *, source):
        captured.extend(json.loads(line) for line in source.read_text().splitlines())

    monkeypatch.setattr("web.library.build_indexes", build)
    completed = wait_job(client, client.post("/api/library/index").json())
    assert completed["status"] == "completed"
    assert library.config.corpus_dir != previous
    assert client.get("/api/papers").json()[0]["indexed"]
    assert captured[0]["text"].startswith("# My paper")


def test_initial_corpus_original_is_owned(setup):
    config, root = setup
    corpus = Path(config["retrieval"]["corpus_dir"])
    corpus.mkdir()
    source = corpus / "user.md"
    source.write_text("# Original\nFull paper.", encoding="utf-8")
    (corpus / "papers_meta.jsonl").write_text(json.dumps({"paper_id": "p1", "title": "Original", "source": str(source)}))
    with TestClient(create_app(config, root, pipeline_factory=factory), headers=HEADERS) as client:
        source.unlink()
        assert client.get("/api/papers/p1/original").text == "# Original\nFull paper."
        assert client.get("/api/papers").json()[0]["source"] == ""


def test_local_request_boundary(client):
    assert client.post("/api/sessions", headers={"X-PaperAgent": ""}).status_code == 403
    assert client.post("/api/sessions", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/papers", headers={"Host": "evil.example"}).status_code == 400
    assert client.post("/api/papers", files={"file": ("a.html", b"x")}).status_code == 422
    assert client.get("/api/papers/missing/original").status_code == 404
    assert client.get("/assets/../../.env").status_code == 404
    assert client.get("/api/sessions/missing").status_code == 404


def test_no_key_is_reported_without_model_call(setup, monkeypatch):
    monkeypatch.setattr("web.app.has_api_key", lambda config: False)
    with TestClient(create_app(*setup), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert not client.get("/api/status").json()["api_key_ready"]
        assert client.post(f"/api/sessions/{sid}/messages", json={"question": "RAG"}).status_code == 409
        assert client.post(f"/api/sessions/{sid}/messages", json={"question": "  "}).status_code == 422


def test_busy_session_cannot_be_deleted_and_queued_turns_are_serial(setup):
    started, release = threading.Event(), threading.Event()
    observed = []

    def blocked(config):
        pipeline = factory(config)
        run = pipeline.run

        def record(question, state, **kwargs):
            observed.append(state.turn_count)
            started.set()
            release.wait(5)
            return run(question, state, **kwargs)

        pipeline.run = record
        return pipeline

    with TestClient(create_app(*setup, pipeline_factory=blocked), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        first = client.post(f"/api/sessions/{sid}/messages", json={"question": "first"}).json()
        assert started.wait(3)
        try:
            second = client.post(f"/api/sessions/{sid}/messages", json={"question": "second"}).json()
            assert second["status"] == "queued"
            assert client.delete(f"/api/sessions/{sid}").status_code == 409
        finally:
            release.set()
        assert wait_job(client, first)["status"] == "completed"
        assert wait_job(client, second)["status"] == "completed"
        assert observed == [0, 1]
        assert client.delete(f"/api/sessions/{sid}").status_code == 200
        assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_abandoned_job_is_visible_after_restart(setup):
    store = Store(setup[1])
    job_id = store.add_job("index", {})
    store.update_job(job_id, "running")
    with TestClient(create_app(*setup, pipeline_factory=factory), headers=HEADERS) as client:
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "error"
        assert "重启" in job["error"]


def test_markdown_safety_and_reference_buttons():
    html = answer_html('**加粗** [1]\n\n<script>alert(1)</script>\n\n[危险](javascript:alert(1)) ![远程图片](https://example.com/a.png)', [{"number": 1}])
    assert "<strong>加粗</strong>" in html
    assert 'data-reference="1"' in html
    assert "<script>" not in html and "<img" not in html
    assert 'href="javascript:' not in html
    assert 'data-reference' not in answer_html('`[1]`\n\n```\n[1]\n```', [{"number": 1}])


def test_failed_generation_points_to_web_trace(setup):
    def rejected(config):
        return ResearchPipeline(config, client=standard_client(Grounding=json.dumps({
            "action": "refuse", "claims": [{"id": 1, "kind": "paper", "supported": False, "reason": "unsupported"}]
        })), searcher=FakeSearcher())

    with TestClient(create_app(*setup, pipeline_factory=rejected), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        job = wait_job(client, client.post(f"/api/sessions/{sid}/messages", json={"question": "method"}).json())
        assert job["status"] == "completed"
        result = job["result"]
        assert result["action"] == "refuse"
        assert "/trace" not in result["answer_html"]
        assert "查看回答过程" in result["answer_html"]
        assert "部分论文论断缺少足够依据" in json.dumps(result, ensure_ascii=False)
        details = next(stage['details'] for stage in result['trace']['stages']
                       if stage['name'] == '组织并检查回答')
        assert {'label': '未通过的草稿片段', 'value': 'The method is supported [引用]'} in details
        assert {'label': '复核理由', 'value': 'unsupported'} in details
        with client.app.state.workspace.store.connect() as db:
            private_trace = json.loads(db.execute(
                'SELECT trace FROM job_traces WHERE job_id=?', (job['id'],)
            ).fetchone()[0])
        generation = next(stage['output'] for stage in private_trace['stages'] if stage['stage'] == 'Generate')
        assert generation['draft_answer'] == 'The method is supported [p1/c1]'
        assert generation['grounding_validation']['claims'][0]['reason'] == 'unsupported'
        assert 'draft_answer' not in json.dumps(result)

    # Diagnostics survive restart, remain private, and are deleted with their session.
    with TestClient(create_app(*setup, pipeline_factory=rejected), headers=HEADERS) as client:
        with client.app.state.workspace.store.connect() as db:
            assert db.execute('SELECT COUNT(*) FROM job_traces').fetchone()[0] == 1
        assert client.get(f'/api/jobs/{job["id"]}').json()['result'] == result
        assert client.delete(f'/api/sessions/{sid}').status_code == 200
        with client.app.state.workspace.store.connect() as db:
            assert db.execute('SELECT COUNT(*) FROM job_traces').fetchone()[0] == 0


@pytest.mark.parametrize("failed_stage", ["Guardrails", "NLU"])
def test_provider_failure_points_to_trace_instead_of_requesting_clarification(setup, failed_stage):
    responses = [RuntimeError("provider unavailable")]
    if failed_stage == "NLU":
        responses.insert(0, json.dumps(allow_guard()))

    def unavailable(config):
        return ResearchPipeline(config, client=SequenceClient(*responses), searcher=FakeSearcher())

    with TestClient(create_app(*setup, pipeline_factory=unavailable), headers=HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        job = wait_job(client, client.post(
            f"/api/sessions/{sid}/messages", json={"question": "Explain Self-RAG"}
        ).json())
        assert job["status"] == "completed"
        result = job["result"]
        assert "这轮回答未能完成" in result["answer_html"]
        assert "查看回答过程" in result["answer_html"]
        assert "请补充" not in result["answer_html"]
        assert "provider unavailable" in json.dumps(result["trace"], ensure_ascii=False)


def test_trace_has_retry_and_missing_evidence_without_chunks():
    trace = TurnTrace(0, "question")
    trace.record("Retrieve", {"query": "first"}, [{"title": "Paper", "text": "secret chunk"}], 10, attempt=1)
    trace.record("Reflect", {}, {"action": "retrieve_again", "missing_information": "缺少实验数据", "rewritten_query": "second"}, 20, attempt=1)
    trace.record("Retrieve", {"query": "second"}, [], 10, attempt=2)
    trace.skip("Memory", "not required")
    value = readable_trace(trace)
    assert value["stages"][2]["attempt"] == 2
    assert "缺少实验数据" in json.dumps(value, ensure_ascii=False)
    assert "secret chunk" not in json.dumps(value)


def test_reader_highlights_original_offsets_and_keeps_full_document(client):
    text = "Introduction\nA synthetic method retrieves documents only when needed.\nResults\nAccuracy is 71 percent on the synthetic dataset."
    result = upload(client, "source.txt", text.encode())
    pid = result["result"]["paper_id"]
    library = client.app.state.workspace.library
    pages = client.get(f"/api/papers/{pid}/reader").json()["pages"]
    assert pages == [{"page": 1, "text": text}]
    quote = "A synthetic method retrieves documents only when needed."
    locations = library.reference_locations(pid, [{"text": quote}])
    assert len(locations) == 1
    location = locations[0]
    assert text[location["start"]:location["end"]] == quote[:-1]
    assert library.reference_locations(pid, [{"text": "An invented unsupported passage which does not exist."}]) == []
    assert client.get("/api/papers/nonexistent/reader").status_code == 404


@pytest.mark.parametrize('rotation', [0, 90])
def test_pdf_reader_keeps_original_layout_and_selectable_coordinates(client, rotation):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((40, 80), 'Left column evidence.')
    page.insert_text((330, 80), 'Right column evidence.')
    page.draw_rect(pymupdf.Rect(40, 150, 250, 230), color=(0, 0, 1))
    page.set_rotation(rotation)
    raw = doc.tobytes()
    pid = upload(client, 'columns.pdf', raw)['result']['paper_id']
    page_data = client.get(f'/api/papers/{pid}/reader').json()['pages'][0]
    assert page_data['width'] == (800 if rotation else 600)
    assert page_data['height'] == (600 if rotation else 800)
    chars = [c for c in page_data['characters'] if c['box']]
    assert chars
    for char in chars:
        assert page_data['text'][char['offset']:char['offset']+len(char['text'])] == char['text']
        assert 0 <= char['box'][0] < page_data['width']
        assert 0 <= char['box'][1] < page_data['height']
    image = client.get(f'/api/papers/{pid}/pages/1.png')
    assert image.headers['content-type'] == 'image/png'
    expected = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes('png')
    assert image.content == expected
    assert client.get(f'/api/papers/{pid}/pages/0.png').status_code == 404
    assert client.get(f'/api/papers/{pid}/pages/2.png').status_code == 404
    assert client.get(f'/api/papers/{pid}/original').content == raw
    doc.close()

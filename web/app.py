"""Single-user HTTP API. One worker serializes model calls and index publication."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from config import has_api_key
from pipeline.checkpoints import (
    CheckpointConflict,
    CheckpointStore,
    ExecutionInterrupted,
)
from pipeline.orchestrator import ResearchPipeline
from pipeline.state import AgentState
from research_cli import corpus_payload
from retrieval.config import RetrievalConfig
from retrieval.literature import ArxivSearch
from web.library import UPLOAD_SUFFIXES, Library
from web.presentation import answer_html, public_url, readable_trace, session_metrics
from web.store import Store, dumps
from web.streaming import LiveJob, job_events

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=12000)
    online_enabled: bool = Field(default=False, strict=True)


class Workspace:
    def __init__(self, config, data_dir, *, pipeline_factory=None, index_builder=None):
        self.config, self.root = config, Path(data_dir).resolve()
        self.store = Store(self.root)
        self.library = Library(self.store, self.root, RetrievalConfig.from_mapping(config))
        self.library.bootstrap()
        self.pipeline_factory = pipeline_factory or ResearchPipeline.with_native_provider
        self.index_builder = index_builder or self.library.rebuild
        self.literature = ArxivSearch()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paperagent")
        self.live_jobs = {}
        self.job_lock = RLock()
        self.checkpoints = CheckpointStore(self.root / "checkpoints.sqlite3")
        for job in self.store.recover_jobs():
            self.enqueue(job['id'], job['kind'], json.loads(job['input']), job['session_id'], recovering=True)

    def enqueue(self, job_id, kind, payload, session_id, *, recovering=False):
        self.live_jobs[job_id] = LiveJob()
        self.live_jobs[job_id].publish({"type": "progress", "message":
            "服务已重启，正在恢复上次问答" if recovering else "已排队，等待开始处理"})
        self.executor.submit(self.run, job_id, kind, payload, session_id)

    def submit(self, kind, payload, session_id=None):
        with self.job_lock:
            if session_id:
                self.store.session(session_id)
            job_id = self.store.add_job(kind, payload, session_id)
            self.enqueue(job_id, kind, payload, session_id)
        return self.store.job(job_id)

    def public_job(self, job):
        return {**job, "can_resume": job['kind'] == 'chat' and job['status'] == 'error'
                and "无法继续旧任务" not in (job.get('error') or '')
                and self.checkpoints.exists(job['id'])}

    def resume(self, job_id):
        with self.job_lock:
            if not self.checkpoints.exists(job_id):
                raise ValueError("该任务没有可恢复的节点记录，请重新提交问题。")
            row = self.store.resume_job(job_id)
            self.enqueue(job_id, "chat", json.loads(row['input']), row['session_id'], recovering=True)
        return self.store.job(job_id)

    def run(self, job_id, kind, payload, session_id):
        live = self.live_jobs[job_id]
        try:
            self.store.update_job(job_id, "running")
            if kind == "chat":
                self.chat(job_id, session_id, payload["question"], payload.get("online_enabled", False))
                return
            if kind == "import":
                result = self.library.import_file(Path(payload["path"]), payload["filename"])
            else:
                result = self.index_builder()
            self.store.update_job(job_id, "completed", result=result)
        except Exception as exc:
            logger.exception("Task %s failed", job_id)
            if isinstance(exc, CheckpointConflict):
                message = "会话、模型配置、代码或论文索引已变化，无法继续旧任务。请重新提交问题。"
            elif isinstance(exc, ExecutionInterrupted):
                message = "问答已在节点边界保存，可点击继续上次问答。"
            else:
                message = str(exc) if kind != "chat" and isinstance(exc, ValueError) else "任务执行失败，请查看启动网页服务的终端日志。"
            self.store.update_job(job_id, "error", error=message)
        finally:
            with self.job_lock:
                # A resume can be queued immediately after the error is saved.
                # Finish this attempt's stream without removing the new attempt.
                if self.live_jobs.get(job_id) is live:
                    self.live_jobs.pop(job_id)
                live.finish()
            if kind == "import":
                Path(payload["path"]).unlink(missing_ok=True)

    def import_papers(self, papers, *, on_event=None):
        def progress(message):
            if on_event is not None:
                on_event({"type": "progress", "message": message})

        reports, need_index, failed = [], False, False
        added = 0
        for number, paper in enumerate(papers, 1):
            if paper.get("origin") != "web":
                reports.append(f"《{paper['title']}》：已在本地论文库中。")
                progress(reports[-1])
                continue
            existing = self.library.find_arxiv(paper["arxiv_id"])
            if existing and existing["original"]:
                need_index |= not existing["indexed"]
                reports.append(f"《{paper['title']}》：已在论文库中，未重复下载。")
                progress(reports[-1])
                continue
            try:
                with TemporaryDirectory(prefix="paperagent-download-", dir=self.root) as temporary:
                    path = Path(temporary) / 'paper.pdf'
                    progress(f"正在下载第 {number}/{len(papers)} 篇论文：{paper['title']}")
                    self.literature.download(paper["arxiv_id"], path)
                    progress(f"正在解析并加入论文库：{paper['title']}")
                    metadata = {k: v for k, v in paper.items() if k != "introduction_chunks"}
                    if existing:
                        metadata["paper_id"] = existing["id"]
                    self.library.import_file(path, paper["title"] + '.pdf', metadata=metadata)
                need_index = True
                added += 1
                progress(f"已加入 {added} 篇论文，已处理 {number}/{len(papers)} 篇")
                reports.append(f"《{paper['title']}》：原始 PDF 已保存到论文库。")
            except Exception:
                logger.exception("Could not import arXiv paper %s", paper["arxiv_id"])
                failed = True
                reports.append(f"《{paper['title']}》：下载或导入失败，未完成入库。")
                progress(reports[-1])
        if need_index:
            try:
                progress("正在更新检索索引")
                self.index_builder()
                reports.append("检索索引已更新，新导入论文可以用于后续问答。")
            except Exception:
                logger.exception("Index update after online import failed")
                failed = True
                reports.append("原文已保存，但索引更新失败。请在论文库点击“更新检索索引”重试。")
            progress(reports[-1])
        return {"message": "导入结果：\n\n" + "\n\n".join(f"{i}. {text}" for i, text in enumerate(reports, 1)),
                "status": "error" if failed else "ok"}

    def chat(self, job_id, session_id, question, online_enabled=False):
        saved = self.store.session(session_id)
        state = AgentState(**json.loads(saved["state"]))
        runtime = {**self.config, "retrieval": asdict(self.library.config), "online_enabled": online_enabled}
        pipeline = self.pipeline_factory(runtime)
        pipeline.enable_checkpoints(self.checkpoints.saver)
        pipeline.literature = self.literature
        publish = self.live_jobs[job_id].publish
        pipeline.set_event_handler(publish)
        pipeline.paper_importer = lambda papers: self.import_papers(papers, on_event=publish)
        result = pipeline.run(question, state, execution_id=job_id)
        display_answer = result.answer
        for stage in result.trace.stages:
            if stage.status in {"error", "degraded"}:
                output = stage.output if isinstance(stage.output, dict) else {}
                logger.warning("%s / %s: %s", result.trace.turn_id, stage.stage,
                               stage.error or output.get("generation_error") or output.get("reason") or "stage incomplete")
                if stage.stage in {"Guardrails", "NLU", "Reflect", "Generate"}:
                    display_answer = "这轮回答未能完成。请展开下方“查看回答过程”，查看失败步骤和原因。"
        references = []
        for ref in result.references:
            paper_id = ref["paper_id"]
            try:
                if paper_id.startswith("arxiv-"):
                    row = self.library.find_arxiv(ref["source"])
                    if row is None:
                        raise KeyError(paper_id)
                    paper_id = row["id"]
                paper = self.library.public_paper(self.library.paper(paper_id))
                cited = [e for e in result.evidence if e["chunk_id"] in ref["chunk_ids"]]
                pages = self.library.reference_pages(paper_id, cited)
                locations = self.library.reference_locations(paper_id, cited) if paper["has_original"] else []
            except KeyError:
                paper = None
                pages = []
                locations = []
            references.append({"number": ref["number"], "paper_id": paper_id,
                               "title": ref["title"], "source": public_url(ref.get("source")),
                               "published": ref.get("published", ""), "venue": ref.get("venue", ""),
                               "has_original": bool(paper and paper["has_original"]), "pages": pages, "locations": locations})
        public = {"answer_html": answer_html(display_answer, references), "references": references,
                  "action": result.action, "trace": readable_trace(result.trace), "usage": result.usage}
        publish({"type": "progress", "message": "正在保存回答和引用"})
        # The model needs conversational memory, not copies of every previous search result.
        private = asdict(state)
        private["turn_traces"] = []
        private["retrieval_state"] = {}
        with self.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO job_traces(job_id,trace) VALUES (?,?)",
                       (job_id, dumps(result.trace.to_dict())))
            db.execute("UPDATE sessions SET state=?,title=? WHERE id=?",
                       (dumps(private), question[:40] if saved["title"] == "新会话" else saved["title"], session_id))
            db.execute("UPDATE jobs SET status='completed',result=? WHERE id=?", (dumps(public), job_id))


def create_app(config, data_dir, *, pipeline_factory=None, index_builder=None):
    workspace = Workspace(config, data_dir, pipeline_factory=pipeline_factory, index_builder=index_builder)

    @asynccontextmanager
    async def lifespan(app):
        yield
        workspace.executor.shutdown(wait=True)
        workspace.checkpoints.close()

    app = FastAPI(title="PaperAgent", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.workspace = workspace
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        # A different website must not spend the user's API balance or upload files.
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("x-paperagent") != "workspace" or (origin and urlsplit(origin).netloc != request.headers.get("host")):
                return JSONResponse({"detail": "请从本地 PaperAgent 页面提交请求。"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'"
        return response

    @app.exception_handler(KeyError)
    async def not_found(request, exc):
        return JSONResponse({"detail": "没有找到这条记录。"}, status_code=404)

    @app.get("/api/status")
    def status():
        health = corpus_payload({"retrieval": asdict(workspace.library.config)})
        return {"model": config["model"], "api_key_ready": has_api_key(config),
                "orchestrator": "langgraph",
                "durable_checkpoints": True,
                "corpus_status": health["status"], "paper_count": health["paper_count"]}

    @app.get("/api/sessions")
    def sessions():
        return workspace.store.sessions()

    @app.post("/api/sessions", status_code=201)
    def new_session():
        return workspace.store.create_session()

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str):
        row = workspace.store.session(session_id)
        turns = [workspace.public_job(job) for job in workspace.store.jobs(session_id)]
        return {"id": row["id"], "title": row["title"], "turns": turns,
                "metrics": session_metrics(json.loads(row["state"]), turns)}

    @app.delete("/api/sessions/{session_id}")
    def delete_session(session_id: str):
        workspace.store.session(session_id)
        with workspace.job_lock:
            with workspace.store.connect() as db:
                if db.execute("SELECT 1 FROM jobs WHERE session_id=? AND status IN ('queued','running')", (session_id,)).fetchone():
                    raise HTTPException(409, "请等待本轮回答完成后再删除会话。")
                job_ids = [row[0] for row in db.execute("SELECT id FROM jobs WHERE session_id=?", (session_id,))]
                db.execute("DELETE FROM jobs WHERE session_id=?", (session_id,))
                db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            for job_id in job_ids:
                workspace.checkpoints.delete(job_id)
        return {"deleted": True}

    @app.post("/api/sessions/{session_id}/messages", status_code=202)
    def message(session_id: str, body: Question):
        workspace.store.session(session_id)
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "请输入问题。")
        if not has_api_key(config) and pipeline_factory is None:
            raise HTTPException(409, "请在项目 .env 中填写 API 密钥，然后重新启动网页服务。")
        return workspace.submit("chat", {"question": question, "online_enabled": body.online_enabled}, session_id)

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        return workspace.public_job(workspace.store.job(job_id))

    @app.post("/api/jobs/{job_id}/resume", status_code=202)
    def resume_job(job_id: str):
        try:
            return workspace.resume(job_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/jobs/{job_id}/events")
    async def events(job_id: str, request: Request):
        job = workspace.store.job(job_id)
        live = workspace.live_jobs.get(job_id) if job["status"] in {"queued", "running"} else None
        return StreamingResponse(job_events(request, live, lambda: workspace.store.job(job_id)),
                                 media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.get("/api/library/jobs")
    def library_jobs():
        return workspace.store.jobs()

    @app.get("/api/papers")
    def papers():
        return workspace.library.papers()

    @app.get("/api/papers/{paper_id}/reader")
    def reader(paper_id: str):
        return {"pages": workspace.library.reader_pages(paper_id, layout=True)}

    @app.get("/api/papers/{paper_id}/pages/{number}.png")
    def page_image(paper_id: str, number: int):
        return Response(workspace.library.page_image(paper_id, number), media_type="image/png")

    @app.get("/api/papers/{paper_id}/original")
    def original(paper_id: str):
        paper = workspace.library.paper(paper_id)
        if not paper["original"] or not Path(paper["original"]).is_file():
            raise HTTPException(404, "这篇论文尚未保存原文，请使用来源链接。")
        path = Path(paper["original"])
        if path.suffix == ".pdf":
            return FileResponse(path, media_type="application/pdf", filename=f"{paper_id}.pdf", content_disposition_type="inline")
        return PlainTextResponse(path.read_text(encoding="utf-8"))

    @app.post("/api/papers", status_code=202)
    async def upload(file: UploadFile):
        filename = file.filename or ""
        suffix = Path(filename).suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            await file.close()
            raise HTTPException(422, "支持 PDF、Markdown（.md）和 TXT 文件。")
        temporary = workspace.root / ("upload-" + uuid4().hex + suffix)
        try:
            size = 0
            with temporary.open("wb") as output:
                while data := await file.read(1024 * 1024):
                    size += len(data)
                    if size > 50 * 1024 * 1024:
                        raise HTTPException(413, "单个文件不能超过 50 MB。")
                    output.write(data)
            return workspace.submit("import", {"path": str(temporary), "filename": filename})
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

    @app.post("/api/library/index", status_code=202)
    def rebuild():
        return workspace.submit("index", {})

    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    return app

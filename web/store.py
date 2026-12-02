"""SQLite persistence. Model state stays private; jobs store reader-facing results."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


class Store:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "workspace.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, state TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, session_id TEXT,
                    status TEXT NOT NULL DEFAULT 'queued', input TEXT NOT NULL,
                    result TEXT, error TEXT,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS job_traces (
                    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                    trace TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY, metadata TEXT NOT NULL,
                    original TEXT, text TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def recover_jobs(self):
        with self.connect() as db:
            chats = [dict(row) for row in db.execute(
                "SELECT * FROM jobs WHERE kind='chat' AND status IN ('queued','running') ORDER BY rowid")]
            db.execute("UPDATE jobs SET status='queued',error=NULL WHERE kind='chat' AND status IN ('queued','running')")
            db.execute("UPDATE jobs SET status='error', error=? WHERE kind!='chat' AND status IN ('queued','running')",
                       ("服务已重启，本次任务未完成。请重新提交。",))
        return chats

    def resume_job(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row['kind'] != 'chat' or row['status'] != 'error':
                raise ValueError("只能继续已中断的问答任务。")
            db.execute("UPDATE jobs SET status='queued',error=NULL WHERE id=?", (job_id,))
        return dict(row)

    def setting(self, key):
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def sessions(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT id,title,created_at FROM sessions ORDER BY created_at DESC,rowid DESC")]

    def create_session(self):
        session = {"id": uuid4().hex, "title": "新会话"}
        with self.connect() as db:
            db.execute("INSERT INTO sessions(id,title) VALUES (?,?)", tuple(session.values()))
        return session

    def session(self, session_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise KeyError(session_id)
        return dict(row)

    def add_job(self, kind, payload, session_id=None):
        job_id = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO jobs(id,kind,session_id,input) VALUES (?,?,?,?)",
                       (job_id, kind, session_id, dumps(payload)))
        return job_id

    def job(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self.public_job(row)

    @staticmethod
    def public_job(row):
        return {
            "id": row["id"], "kind": row["kind"], "session_id": row["session_id"],
            "status": row["status"], "created_at": row["created_at"],
            "question": json.loads(row["input"]).get("question", ""),
            "online_enabled": json.loads(row["input"]).get("online_enabled", False),
            "result": json.loads(row["result"]) if row["result"] else None,
            "error": row["error"],
        }

    def jobs(self, session_id=None):
        with self.connect() as db:
            if session_id:
                rows = db.execute("SELECT * FROM jobs WHERE session_id=? ORDER BY rowid", (session_id,))
            else:
                rows = db.execute("SELECT * FROM jobs WHERE kind!='chat' ORDER BY rowid DESC LIMIT 20")
            return [self.public_job(row) for row in rows]

    def update_job(self, job_id, status, *, result=None, error=None):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?,result=?,error=? WHERE id=?",
                       (status, dumps(result) if result is not None else None, error, job_id))

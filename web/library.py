"""Original documents and atomic publication of newly built search indexes."""

import hashlib
import json
import re
import shutil
import unicodedata
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from corpus.indexing import build_indexes
from corpus.pdf_text import _order_page_text, extract_text_from_pdf
from retrieval.chunking import load_chunks
from retrieval.config import RetrievalConfig
from retrieval.corpus import load_local_corpus
from retrieval.literature import arxiv_id
from web.presentation import public_url
from web.store import dumps

UPLOAD_SUFFIXES = {".pdf", ".md", ".txt"}


class Library:
    def __init__(self, store, root: Path, config: RetrievalConfig):
        self.store, self.root, self.base_config = store, root, config
        (root / "originals").mkdir(exist_ok=True)
        (root / "indexes").mkdir(exist_ok=True)

    @property
    def config(self):
        active = self.store.setting("active_index")
        return replace(self.base_config, corpus_dir=Path(active)) if active else self.base_config

    def bootstrap(self):
        """Register the existing CLI corpus once, keeping its identifiers and sources."""
        if self.store.setting("library_initialized"):
            return
        cfg = self.base_config
        indexed = {c["paper_id"] for c in load_chunks(cfg.chunks_path)} if cfg.chunks_path.exists() else set()
        metadata = [json.loads(line) for line in cfg.papers_meta_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()] if cfg.papers_meta_path.exists() else []
        with self.store.connect() as db:
            for meta in metadata:
                pid = meta["paper_id"]
                original = cfg.corpus_dir / "papers" / "pdf" / f"{pid}.pdf"
                text_file = cfg.corpus_dir / "papers" / "text" / f"{pid}.txt"
                text = text_file.read_text(encoding="utf-8") if text_file.exists() else ""
                source = str(meta.get("source", ""))
                if source and not public_url(source):
                    candidate = Path(source)
                    if candidate.is_file() and candidate.suffix.lower() in UPLOAD_SUFFIXES:
                        original = candidate.resolve()
                        if not text:
                            report = load_local_corpus(original)
                            text = report.documents[0]["text"] if report.documents else ""
                if not text:
                    text = str(meta.get("text") or meta.get("abstract") or "")
                if original.exists():
                    # Own the bytes so moving a user's source folder doesn't break reading.
                    name = hashlib.sha256(str(pid).encode()).hexdigest()[:24] + original.suffix.lower()
                    destination = self.root / "originals" / name
                    shutil.copyfile(original, destination)
                    original_value = str(destination)
                else:
                    original_value = None
                db.execute("INSERT INTO papers(id,metadata,original,text,indexed) VALUES (?,?,?,?,?)",
                           (pid, dumps(meta), original_value, text, int(pid in indexed)))
            db.execute("INSERT INTO settings VALUES ('library_initialized','1')")

    def papers(self):
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM papers ORDER BY rowid DESC").fetchall()
        return [self.public_paper(row) for row in rows]

    def paper(self, paper_id):
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
        if row is None:
            raise KeyError(paper_id)
        return row

    @staticmethod
    def public_paper(row):
        meta = json.loads(row["metadata"])
        return {"id": row["id"], "title": meta.get("title", row["id"]),
                "authors": meta.get("authors", []), "published": meta.get("published", ""),
                "venue": meta.get("venue", ""),
                "source": public_url(meta.get("source_url") or meta.get("source") or meta.get("pdf_url")),
                "format": Path(row["original"]).suffix[1:] if row["original"] else "",
                "has_original": bool(row["original"]), "indexed": bool(row["indexed"])}

    def find_arxiv(self, identifier):
        identity = re.sub(r'v\d+$', '', arxiv_id(identifier))
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM papers").fetchall()
        for row in rows:
            meta = json.loads(row["metadata"])
            source = meta.get("arxiv_id") or meta.get("source_url") or meta.get("source", "")
            try:
                if re.sub(r'v\d+$', '', arxiv_id(source)) == identity:
                    return row
            except ValueError:
                continue
        return None

    def import_file(self, path: Path, filename: str, *, metadata=None):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pid = metadata["paper_id"] if metadata else "upload-" + digest[:24]
        with self.store.connect() as db:
            exists = db.execute("SELECT id,original,metadata FROM papers WHERE id IN (?,?) OR json_extract(metadata,'$.pdf_sha256')=?",
                                (pid, "upload-" + digest[:24], digest)).fetchone()
        if exists and exists["original"]:
            if metadata:
                enriched = {**json.loads(exists["metadata"]), **metadata, "paper_id": exists["id"], "pdf_sha256": digest}
                with self.store.connect() as db:
                    db.execute("UPDATE papers SET metadata=? WHERE id=?", (dumps(enriched), exists["id"]))
            path.unlink()
            return {"paper_id": exists["id"], "message": "这份文档已在论文库中。"}
        if path.suffix == ".pdf":
            text = extract_text_from_pdf(path)
            title = Path(filename).stem
        else:
            report = load_local_corpus(path)
            if report.errors:
                raise ValueError("无法读取文档，请确认文件为 UTF-8 编码的 Markdown 或 TXT。")
            text = report.documents[0]["text"] if report.documents else ""
            title = Path(filename).stem
            if path.suffix == ".md" and report.documents:
                heading = report.documents[0]["title"]
                if heading != path.stem:
                    title = heading
        if not text.strip():
            raise ValueError("文档中没有可提取的文字。扫描版 PDF 请先进行 OCR。")
        destination = self.root / "originals" / (pid + path.suffix)
        path.replace(destination)
        meta = {"paper_id": pid, "title": title, "source": f"local:{pid}",
                **(metadata or {}), "pdf_sha256": digest}
        with self.store.connect() as db:
            db.execute("INSERT INTO papers(id,metadata,original,text) VALUES (?,?,?,?) "
                       "ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata,original=excluded.original,text=excluded.text,indexed=0",
                       (pid, dumps(meta), str(destination), text))
        return {"paper_id": pid, "message": "原文已保存。点击“更新检索索引”后可用于问答。"}

    def reader_pages(self, paper_id, *, layout=False):
        row = self.paper(paper_id)
        if not row["original"]:
            raise KeyError(paper_id)
        path = Path(row["original"])
        if path.suffix == ".pdf":
            import pymupdf
            with pymupdf.open(path) as document:
                if layout:
                    from web.pdf_reader import page_layout
                    return [page_layout(page) for page in document]
                return [{"page": page.number + 1, "text": _order_page_text(page)} for page in document]
        return [{"page": 1, "text": path.read_text(encoding="utf-8")}]

    def page_image(self, paper_id, number):
        import pymupdf

        row = self.paper(paper_id)
        if not row["original"] or Path(row["original"]).suffix != ".pdf":
            raise KeyError(paper_id)
        with pymupdf.open(row["original"]) as document:
            if not 1 <= number <= len(document):
                raise KeyError(number)
            return document[number - 1].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).tobytes("png")

    def reference_locations(self, paper_id, evidence):
        """Return offsets into original page text, never expose retrieval chunks."""
        def indexed(text):
            chars, offsets = [], []
            for index, char in enumerate(text):
                for normalized in unicodedata.normalize("NFKC", char).casefold():
                    if normalized.isalnum():
                        chars.append(normalized)
                        offsets.append(index)
            return "".join(chars), offsets

        locations = []
        pages = self.reader_pages(paper_id)
        for item in evidence:
            for sentence in re.split(r"(?<=[.!?。！？])\s+", item["text"]):
                needle, _ = indexed(sentence)
                if len(needle) < 25:
                    continue
                for page in pages:
                    haystack, offsets = indexed(page["text"])
                    start = haystack.find(needle)
                    if start < 0:
                        continue
                    location = {"page": page["page"], "start": offsets[start],
                                "end": offsets[start + len(needle) - 1] + 1}
                    if location not in locations:
                        locations.append(location)
                    break
        return locations

    def reference_pages(self, paper_id, evidence):
        """Locate exact text spans in originals; omit page links when unmatched."""
        row = self.paper(paper_id)
        if not row["original"] or Path(row["original"]).suffix != ".pdf":
            return []
        import pymupdf

        def normalize(text):
            text = unicodedata.normalize("NFKC", text)
            text = re.sub(r"([A-Za-z])-\s*\n([A-Za-z])", r"\1\2", text)
            return re.sub(r"\s+", "", text).casefold()

        snippets = []
        for item in evidence:
            text = normalize(item["text"])
            if len(text) >= 100:
                snippets.extend(text[start:start + 100] for start in (0, max(0, len(text)//2 - 50), len(text)-100))
        with pymupdf.open(row["original"]) as document:
            pages = []
            for page in document:
                text = normalize(_order_page_text(page))
                if any(snippet in text for snippet in snippets):
                    pages.append(page.number + 1)
            return pages

    def rebuild(self):
        """Build separately; publish the pointer and indexed flags in one transaction."""
        with self.store.connect() as db:
            rows = db.execute("SELECT * FROM papers").fetchall()
        if not rows:
            raise ValueError("请先导入文档。")
        missing = [json.loads(r["metadata"]).get("title", r["id"]) for r in rows if not r["text"].strip()]
        if missing:
            raise ValueError("以下论文缺少全文，请先下载或重新导入：" + "；".join(missing))
        directory = self.root / "indexes" / uuid4().hex
        directory.mkdir()
        source = directory / "documents.jsonl"
        try:
            records = [{**json.loads(r["metadata"]), "paper_id": r["id"], "text": r["text"]} for r in rows]
            source.write_text("\n".join(dumps(r) for r in records), encoding="utf-8")
            build_indexes(replace(self.base_config, corpus_dir=directory), source=source)
            source.unlink()
            with self.store.connect() as db:
                db.execute("INSERT OR REPLACE INTO settings VALUES ('active_index',?)", (str(directory),))
                db.execute("UPDATE papers SET indexed=1")
        except Exception:
            shutil.rmtree(directory)
            raise
        # Old web snapshots are no longer used. The CLI corpus is never modified.
        for old in directory.parent.iterdir():
            if old != directory and old.is_dir():
                shutil.rmtree(old)
        return {"message": f"索引更新完成，现可检索 {len(rows)} 篇文档。", "paper_count": len(rows)}

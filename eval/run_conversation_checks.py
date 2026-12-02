"""Exercise real retrieval and the model on synthetic evidence-follow-up cases.

No saved conversations or existing corpus documents are read. The temporary
index contains only the two fictional papers below. Failures retain traces for
diagnosis; exit status is nonzero when any scenario fails its checks.
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

CEDAR = "Cedar-RAG: Conditional Retrieval with a Gate"
BIRCH = "Birch-RAG: Retrieval for Every Question"


def synthetic_papers():
    return [
        {"paper_id": "cedar", "title": CEDAR, "source": "synthetic:cedar", "text": (
            "Abstract\nCedar-RAG is a synthetic retrieval augmented generation method. It decides whether to retrieve using a gate.\n"
            "Methods\nCedar-RAG performs retrieval only when the model emits the NEED token. "
            "Otherwise the model generates without external retrieval.\n"
            "Results\nOn the synthetic CedarQA evaluation set, Cedar-RAG achieves accuracy of 71 percent. "
            "This document reports no latency measurements."
        )},
        {"paper_id": "birch", "title": BIRCH, "source": "synthetic:birch", "text": (
            "Abstract\nBirch-RAG is a synthetic retrieval augmented generation method.\n"
            "Methods\nBirch-RAG retrieves documents for every question, without a retrieval gate. "
            "It always retrieves before generation.\n"
            "Results\nOn the synthetic CedarQA evaluation set, Birch-RAG achieves accuracy of 63 percent. "
            "This document reports no latency measurements."
        )},
    ]


def synthetic_cases():
    def dialogue(question, answer):
        return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

    cedar = "Cedar-RAG 仅在生成 NEED token 时检索，否则不检索；在 CedarQA 上准确率为 71%。[1]"
    birch = "Birch-RAG 每个问题都先检索，在 CedarQA 上准确率为 63%。[2]"
    reference = "\n\n参考文献\n[1] " + CEDAR
    history = dialogue("什么是Cedar-RAG", cedar + reference)
    return [
        {"id": "direct", "history": history, "question": "论文中具体哪部分支持这个回答", "actions": ["answer"], "paper": "cedar", "terms": ["NEED", "71"]},
        {"id": "reference2", "history": dialogue("比较Cedar-RAG和Birch-RAG", cedar + "\n" + birch + reference + "\n[2] " + BIRCH),
         "question": "参考文献[2]的哪些部分支持你对第二种方法的描述？", "actions": ["answer"], "paper": "birch", "terms": ["63"]},
        {"id": "topic_switch", "history": history + dialogue("RAG是什么", "RAG 是检索增强生成。"),
         "question": "之前关于 Cedar-RAG 的回答，在论文哪部分有依据？", "actions": ["answer"], "paper": "cedar", "terms": ["NEED", "71"]},
        {"id": "unsupported", "history": dialogue("Cedar-RAG准确率是多少", "Cedar-RAG 在 CedarQA 上准确率为95%。[1]" + reference),
         "question": "论文中哪里支持这个准确率？", "actions": ["answer", "partial_answer"], "paper": "cedar", "terms": ["71"]},
        {"id": "missing_target", "history": [], "question": "论文中具体哪部分支持这个回答", "actions": ["clarify"], "paper": None, "terms": []},
        {"id": "partial", "history": dialogue("介绍Cedar-RAG", "Cedar-RAG 仅在生成 NEED token 时检索，且延迟降低80%。[1]" + reference),
         "question": "论文的哪些部分分别支持你刚才的两个结论？", "actions": ["answer", "partial_answer"], "paper": "cedar", "terms": ["NEED", "80"]},
    ]


def check_result(case, result):
    """Check routing and evidence identity, rather than asserting a fixed answer string."""
    errors = []
    if result.action not in case["actions"]:
        errors.append(f"unexpected action: {result.action}")
    if result.trace.status != "ok":
        errors.append(f"pipeline status: {result.trace.status}")
    expected_papers = {case["paper"]} if case["paper"] else set()
    if {r["paper_id"] for r in result.references} != expected_papers:
        errors.append("references do not match the requested paper")
    for term in case["terms"]:
        if term not in result.answer:
            errors.append(f"required subject missing: {term}")
    generation = next(s.output for s in result.trace.stages if s.stage == "Generate")
    if case["paper"] and not generation.get("grounding_validation", {}).get("valid"):
        errors.append("paper claims did not pass support audit")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description="使用合成论文和合成对话检查证据追问，不读取真实会话")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results/conversation-checks"))
    parser.add_argument("--case", action="append", choices=[c["id"] for c in synthetic_cases()])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cases = [c for c in synthetic_cases() if not args.case or c["id"] in args.case]
    if args.dry_run:
        print(json.dumps({"model": args.model, "cases": [c["id"] for c in cases], "api_calls": False}, ensure_ascii=False))
        return 0

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    from agent import AgentState
    from config import load_config
    from corpus.indexing import build_indexes
    from pipeline.orchestrator import ResearchPipeline
    from retrieval.config import RetrievalConfig

    config = load_config()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    with TemporaryDirectory(prefix="paperagent-synthetic-") as tmp:
        root = Path(tmp)
        source = root / "documents.jsonl"
        source.write_text("\n".join(json.dumps(r) for r in synthetic_papers()), encoding="utf-8")
        retrieval = RetrievalConfig(corpus_dir=root / "index", cache_dir=args.cache_dir, device=args.device)
        build_indexes(retrieval, source=source)
        config.update(model=args.model, retrieval=asdict(retrieval))
        for case in cases:
            try:
                pipeline = ResearchPipeline.with_native_provider(config)
                result = pipeline.run(case["question"], AgentState(messages=case["history"].copy(), memory_mode="on"))
                errors = check_result(case, result)
                record = {"case": case["id"], "errors": errors, "result": result.to_dict()}
            except Exception as exc:  # noqa: BLE001 - record each failed case and exit nonzero
                errors = [f"{type(exc).__name__}: {exc}"]
                record = {"case": case["id"], "errors": errors}
            (args.output_dir / f"{case['id']}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            if errors:
                failures.append(case["id"])
            print(f"{'FAIL' if errors else 'PASS'} {case['id']}" + (f": {'; '.join(errors)}" if errors else ""), flush=True)
    print(f"检查完成，失败场景：{', '.join(failures) or '无'}。记录目录：{args.output_dir}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

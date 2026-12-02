"""Build source-checked 16-turn dialogues without making model annotation claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.datasets import read_jsonl, write_jsonl
from retrieval.config import PROJECT_ROOT, RetrievalConfig

DEFAULT_DATA = PROJECT_ROOT / "eval/data/long_memory.jsonl"
ANCHORS = [
    ("selfrag", 4),
    ("agentbench", 1),
    ("reflexion", 3),
    ("longmemeval", 3),
    ("webarena", 3),
    ("swebench", 2),
]
DESCRIPTORS = [
    "最早谈到训练数据规模上限的那篇工作",
    "最早谈到不使用多次试验或重复生成的智能体评测工作",
    "最早谈到在 AlfWorld 上多次试验的工作",
    "最早谈到两个商业记忆助手性能下降的评测工作",
    "最早谈到网页任务中模型与人类成功率差距的工作",
    "最早谈到训练与评测仓库不重叠的软件工程评测工作",
]


def build(root: Path = PROJECT_ROOT) -> list[dict]:
    banks = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "eval/question_bank").glob("*.json"))
    }
    rows = []
    for index, (paper, question) in enumerate(ANCHORS):
        primary = banks[paper][question]
        other_paper, other_question = ANCHORS[(index + 1) % len(ANCHORS)]
        secondary = banks[other_paper][other_question]
        # Distractors use distinct papers/chunks and never repeat either anchor.
        distractors = [
            values[j]
            for name, values in banks.items()
            if name not in {paper, other_paper}
            for j in range(min(2, len(values)))
        ]
        offset = index * 3
        distractors = distractors[offset:] + distractors[:offset]
        conversation = f"LM-{index + 1:02d}"
        cursor = 0
        for turn in range(1, 17):
            probe = turn in {8, 12, 16}
            if not probe:
                item = (
                    primary
                    if turn == 1
                    else secondary
                    if turn == 2
                    else distractors[cursor]
                )
                if turn > 2:
                    cursor += 1
                sources = [item]
                query = item["query"]
                kind = "seed" if turn <= 2 else "distractor"
            else:
                sources = [primary, secondary] if turn == 16 else [primary]
                kind = {
                    8: "delayed_recall",
                    12: "reference_resolution",
                    16: "cross_paper_attribution",
                }[turn]
                if turn == 8:
                    query = f"回顾先前关于《{primary['title']}》的讨论：请重述当时记录的具体结论、数字或限制条件，附来源，不要扩展成普遍结论。"
                elif turn == 12:
                    query = f"{DESCRIPTORS[index]}具体是哪篇？请说明它当时的结论及适用范围，附来源。"
                else:
                    query = f"请分别回顾《{primary['title']}》与《{secondary['title']}》最初讨论的结论和限定条件，标明归属和来源，不要把两篇结论混用。"
            references = [
                {
                    key: item[key]
                    for key in ("paper_id", "title", "chunk_id", "support_quote")
                }
                for item in sources
            ]
            rows.append(
                {
                    "schema_version": 1,
                    "id": f"{conversation}-T{turn:02d}",
                    "conversation_id": conversation,
                    "turn": turn,
                    "kind": kind,
                    "query": query,
                    "probe": probe,
                    "references": references,
                    "target_turns": [1, 2] if turn == 16 else [1] if probe else [],
                    "criteria": [
                        {
                            "id": f"claim-{i + 1}",
                            "description": f"准确保留该原文的实质结论、数字、否定和限定条件，并归属于《{ref['title']}》。",
                            "source_chunk_id": ref["chunk_id"],
                        }
                        for i, ref in enumerate(references)
                    ]
                    if probe
                    else [],
                    "annotation_status": "source_quote_checked_pending_human_semantic_review",
                    "provenance": "deterministic_long_dialogue_from_existing_question_bank",
                }
            )
    return rows


def validate(rows: list[dict], chunks: dict[str, dict]) -> dict:
    if not rows:
        raise ValueError("empty dataset")
    grouped: dict[str, list[dict]] = {}
    seen = set()
    for row in rows:
        if type(row.get("probe")) is not bool or type(row.get("turn")) is not int:
            raise ValueError("invalid turn/probe types")
        if row["id"] in seen:
            raise ValueError("duplicate turn identity")
        seen.add(row["id"])
        if (
            row.get("schema_version") != 1
            or not isinstance(row.get("query"), str)
            or not row["query"].strip()
        ):
            raise ValueError("invalid turn schema/query")
        grouped.setdefault(row["conversation_id"], []).append(row)
        if not row["references"]:
            raise ValueError("missing evidence")
        for ref in row["references"]:
            chunk = chunks.get(ref["chunk_id"])
            if (
                not chunk
                or chunk["paper_id"] != ref["paper_id"]
                or chunk["title"] != ref["title"]
            ):
                raise ValueError(f"source identity mismatch: {row['id']}")
            if (
                not ref["support_quote"].strip()
                or ref["support_quote"] not in chunk["text"]
            ):
                raise ValueError(f"quote not verbatim in corpus: {row['id']}")
        if row["probe"]:
            if not row["criteria"] or len({c["id"] for c in row["criteria"]}) != len(
                row["criteria"]
            ):
                raise ValueError("missing or duplicate rubric")
            if any(
                c["source_chunk_id"] not in {r["chunk_id"] for r in row["references"]}
                for c in row["criteria"]
            ):
                raise ValueError("rubric has unknown source")
    for dialogue in grouped.values():
        if [row["turn"] for row in dialogue] != list(range(1, 17)):
            raise ValueError("dialogue must have exactly 16 ordered turns")
        if [row["turn"] for row in dialogue if row["probe"]] != [8, 12, 16]:
            raise ValueError("expected probes at turns 8, 12, 16")
        exposed = {}
        for row in dialogue:
            if row["probe"]:
                if any(t >= row["turn"] - 3 for t in row["target_turns"]):
                    raise ValueError(
                        "target is still in the six-message history window"
                    )
                if {r["chunk_id"] for r in row["references"]} != {
                    r["chunk_id"]
                    for t in row["target_turns"]
                    for r in dialogue[t - 1]["references"]
                }:
                    raise ValueError("probe targets do not match seed evidence")
                for ref in row["references"]:
                    if exposed.get(ref["chunk_id"], row["turn"]) >= row["turn"] - 3:
                        raise ValueError("recent distractor leaks target evidence")
            else:
                for ref in row["references"]:
                    exposed[ref["chunk_id"]] = row["turn"]
    return {
        "conversations": len(grouped),
        "turns": len(rows),
        "probes": sum(row["probe"] for row in rows),
        "turns_per_conversation": 16,
        "annotation_status": "pending_human_semantic_review",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--chunks", type=Path, default=RetrievalConfig().chunks_path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    rows = read_jsonl(args.output) if args.validate_only else build()
    chunks = {item["chunk_id"]: item for item in read_jsonl(args.chunks)}
    result = validate(rows, chunks)
    if not args.validate_only:
        write_jsonl(args.output, rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Explicit public projections: no chunks, prompts, model state, or local paths."""

import json
import re
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markdown_it.common.utils import escapeHtml

from pipeline.citations import CITATION_PATTERN
from pipeline.memory import ResearchMemory
from pipeline.stages import question_context
from pipeline.usage import estimate_text_tokens


def session_metrics(state, turns):
    """Expose only counts; conversation text and memory contents remain private."""
    finished = [turn for turn in turns if turn['status'] in {'completed', 'error'}]
    usage = [turn['result']['usage'] for turn in finished if (turn.get('result') or {}).get('usage') is not None]
    input_tokens = state.get('total_input_tokens', 0)
    output_tokens = state.get('total_output_tokens', 0)
    recent = question_context('', state.get('messages', []))['history']
    history_tokens = estimate_text_tokens(json.dumps(recent, ensure_ascii=False, default=str)) if recent else 0
    memory = ResearchMemory.from_dict(state.get('research_memory', {}), state.get('memory_mode', 'compressed'))
    memory_tokens = memory.estimated_tokens()
    return {
        'usage': {'input_tokens': input_tokens, 'output_tokens': output_tokens,
                  'total_tokens': input_tokens + output_tokens,
                  'call_count': sum(item['call_count'] for item in usage),
                  'unreported_calls': sum(item['call_count'] - item['reported_calls'] for item in usage),
                  'untracked_turns': len(finished) - len(usage)},
        'context': {'estimated_tokens': history_tokens + memory_tokens,
                    'history_tokens': history_tokens, 'recent_messages': len(recent),
                    'memory_tokens': memory_tokens, 'memory_mode': memory.mode,
                    'memory_budget': memory.compression_token_threshold if memory.mode == 'compressed' else None},
    }


def public_url(value):
    value = str(value or "")
    parsed = urlsplit(value)
    return value if parsed.scheme in {"https", "http"} and parsed.netloc else ""


def answer_html(answer, references):
    # The browser renders bibliography cards separately from the answer body.
    if references:
        answer = answer.rsplit("\n\n参考文献\n", 1)[0]
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    tokens = md.parse(answer)
    numbers = {str(ref["number"]) for ref in references}

    def link_citation(match):
        number = match[1]
        if number not in numbers:
            return match[0]
        return f'<button class="citation" data-reference="{number}" aria-label="查看参考文献 {number}">[{number}]</button>'

    # Replace only escaped text tokens, never code blocks or HTML attributes.
    def render_text(items, idx, options, env):
        escaped = escapeHtml(items[idx].content)
        return re.sub(r"\[(\d+)\]", link_citation, escaped)

    md.renderer.rules["text"] = render_text
    # External images can leak reading activity; show their alt text instead.
    md.renderer.rules["image"] = lambda items, idx, options, env: "[图片]"
    return md.renderer.render(tokens, md.options, {})


def streaming_answer_html(text):
    """Render a partial answer without exposing internal or half-written citation IDs."""
    # A citation can arrive across multiple network chunks. Hold its unfinished suffix.
    if text.rfind("[") > text.rfind("]"):
        text = text[:text.rfind("[")]
    numbers = {}

    def number(match):
        paper_id = match[1]
        numbers.setdefault(paper_id, len(numbers) + 1)
        return f"[{numbers[paper_id]}]"

    return answer_html(CITATION_PATTERN.sub(number, text), [])


LABELS = {
    "Guardrails": "理解问题范围", "NLU": "整理问题", "Retrieve": "查找论文",
    "Rerank": "筛选相关依据", "Reflect": "检查证据是否足够",
    "Generate": "组织并检查回答", "Memory": "更新会话记忆", "Import": "保存原文并更新索引",
}
ACTIONS = {"answer": "可以回答", "partial_answer": "回答有依据的部分",
           "unsupported": "请求的操作未执行",
           "no_match": "本次查找没有匹配文章", "retrieve_again": "补充检索", "refuse": "无法回答", "clarify": "需要补充信息"}


def readable_trace(trace):
    stages = []
    for stage in trace.to_dict()["stages"]:
        name, output = stage["stage"], stage["output"]
        data = output if isinstance(output, dict) else {}
        fields = []
        if stage["status"] == "skipped":
            summary = "本轮无需执行这一步。"
        elif name == "NLU":
            summary = "使用基础知识解释。" if data.get("knowledge_mode") == "general" else "结合论文回答。"
            intent = {"new_search": "独立问题", "follow_up": "承接上文的追问",
                      "clarification": "需要补充信息", "out_of_scope": "超出问答范围"}.get(data.get("intent"))
            fields = [("问题类型", intent), ("理解后的问题", data.get("standalone_query")), ("英文检索词", data.get("sparse_query_en"))]
            if stage["status"] == "degraded":
                summary = "问题理解步骤执行失败，尚未完成意图判断。"
                fields.append(("失败原因", data.get("reason")))
            if data.get("request_type") == "paper_discovery":
                origin = data.get("effective_source", "local")
                summary = {"web": "请求从网上查找文献。", "both": "请求同时查找网上和本地文献。"}.get(origin, "查找论文库中的相关文章。")
                fields.append(("排除论文", "；".join(data.get("excluded_titles", []))))
            request = data.get("request", {})
            if request:
                fields.extend([("用户指定来源", {"unspecified": "未指定，跟随当前模式", "local": "本地论文库", "web": "互联网", "both": "本地论文库及互联网"}[request["search_source"]]),
                               ("请求篇数", request.get("result_count")),
                               ("自动导入", "用户已要求" if request.get("import_requested") else None)])
        elif name in {"Retrieve", "Rerank"}:
            items = output if isinstance(output, list) else []
            papers = list(dict.fromkeys(i.get("title", "") for i in items))
            summary = f"找到 {len(papers)} 篇论文中的 {len(items)} 处依据。"
            if (stage["input"] or {}).get("mode") == "catalogue":
                summary = f"检查 {len(papers)} 篇已索引论文的标题和简介。"
                if (stage["input"] or {}).get("search_source") in {"web", "both"}:
                    summary = f"查得 {len(papers)} 篇候选论文，按标题和摘要筛选相关性。"
            stage_input = stage["input"] or {}
            fields = [("检索问题", stage_input.get("query")), ("相关论文", "；".join(papers))]
            fields.append(("arXiv 检索式", stage_input.get("web_query")))
            fields.append(("实际搜索来源", {"local": "本地论文库", "web": "arXiv", "both": "本地论文库及 arXiv"}.get(stage_input.get("search_source"))))
            details = stage.get("meta", {}).get("search_details", {})
            if details:
                fields.extend([("检索方式", {"arxiv_api": "arXiv API", "arxiv_html": "arXiv 官方搜索页（备用）"}.get(details.get("backend"))),
                               ("API 请求方式", details.get("api_method")), ("API 错误", details.get("api_error")),
                               ("检索缓存", ("命中缓存" if details["cache_hit"] else "本次联网查询") if "cache_hit" in details else None),
                               ("查询时间", details.get("searched_at")),
                               ("网页检索词", details.get("query")), ("检索范围说明", details.get("scope_note")),
                               ("排序", {"submittedDate": "首次公布日期倒序", "lastUpdatedDate": "最近更新日期倒序"}.get(
                                   details.get("sort_by"), "相关性")),
                               ("来源可用性", details.get("warning"))])
        elif name == "Reflect":
            summary = "证据检查执行失败，并非论文没有依据。" if stage["status"] == "degraded" else ACTIONS.get(data.get("action"), "检查证据覆盖范围。")
            fields = [("判断理由", data.get("reason")), ("仍缺少", data.get("missing_information")),
                      ("补充检索问题", data.get("rewritten_query"))]
            if data.get("source") == "knowledge_policy":
                summary, fields = "基础概念直接回答，本轮无需检查论文证据。", []
            elif data.get("source") == "deterministic_route":
                fields = []
        elif name == "Generate":
            audit = data.get("grounding_validation", {})
            summary = "回答已生成。" if stage["status"] == "ok" else "回答生成或证据审查未通过。"
            if audit.get("valid"):
                summary = "回答已生成，论文论断通过证据审查。"
            elif data.get("source") == "model_knowledge":
                summary = "已由模型生成基础知识回答。"
            elif data.get("source") == "catalogue":
                summary = "已列出匹配论文及相关方向。"
            elif data.get("route") == "meta":
                summary = "已返回助手简介。"
            elif data.get("route") == "clarify":
                summary = "需要补充信息，尚未给出实质回答。"
            elif data.get("route") == "no_match":
                summary = "已说明本次论文查找没有匹配结果。"
            elif data.get("route") == "unsupported":
                summary = "已说明操作未执行的原因和使用方式。"
            elif data.get("route") == "search_error":
                summary = "文献查找失败，尚未取得有效结果。"
            elif data.get("route") == "refuse":
                summary = "本轮未回答，原因见前面的范围或证据判断。"
            reason = {"evidence": "部分论文论断缺少足够依据，未输出这份回答。",
                      "format": "模型返回的审查结果格式不符合要求。",
                      "api": "模型调用失败，请检查网络、密钥和额度。"}.get(audit.get("failure_type"))
            fields = [("原因", reason or data.get("generation_error"))]
            for claim in audit.get("claims", []):
                uncited = claim.get("kind") == "paper" and not CITATION_PATTERN.search(claim["text"])
                if not claim.get("supported") or uncited:
                    text = CITATION_PATTERN.sub("[引用]", claim["text"])
                    fields.append(("未通过的草稿片段", text))
                    fields.append(("复核理由", "该段论文结论没有标注引用。"
                                   if claim.get("supported") and uncited else
                                   CITATION_PATTERN.sub("[引用]", claim.get("reason") or "复核未提供具体理由。")))
            if audit.get("error"):
                fields.append(("复核执行错误", audit["error"]))
            if audit.get("action") in {"refuse", "clarify"}:
                fields.append(("复核判断", "复核将生成的草稿识别为拒答或澄清，而非实质回答。"))
        elif name == "Import":
            summary = data.get("message", "导入未完成。")
        elif name == "Memory":
            compression = data.get("last_semantic_compression", {})
            summary = f"保留 {len(data.get('facts', []))} 条论文结论，供后续追问使用。"
            fields = [("记忆压缩", "已完成语义压缩" if compression.get("status") == "applied" else "本轮已更新记忆")]
            if data.get("mode") == "off":
                summary, fields = "结构化记忆已关闭。", []
        else:
            summary = "已判断问题范围。"
            fields = [("判断理由", data.get("reason"))]
        if stage["status"] == "error":
            summary = "这一步执行失败，请检查终端日志。"
            if name == "Retrieve":
                summary = "文献检索未成功，本次没有有效检索结果。"
        label = LABELS.get(name, name)
        if data.get("source") == "catalogue":
            label = {"Reflect": "筛选相关论文", "Generate": "整理查找结果"}.get(name, label)
        stages.append({"name": label, "status": stage["status"],
                       "duration_ms": stage["duration_ms"], "attempt": stage["meta"].get("attempt"),
                       "summary": summary,
                       "details": [{"label": k, "value": str(v)} for k, v in fields if v]})
    return {"status": trace.status, "duration_ms": sum(s["duration_ms"] for s in stages), "stages": stages}

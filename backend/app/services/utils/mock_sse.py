"""无 LLM 时的 Mock SSE：根据用户 EHR 生成演示事件，避免恒为糖尿病样例。"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncGenerator, Dict, List

from app.schemas.chat import ChatStreamRequest
from app.services.icd import icd_catalog


def _derive_mock_entities(ehr: str) -> List[Dict[str, str]]:
    entities: List[Dict[str, str]] = []
    seen: set[str] = set()
    patterns = [
        (r"初步诊断[：:]\s*([^\n\r]+)", "disease"),
        (r"(?:临床)?诊断[：:]\s*([^\n\r]+)", "disease"),
        (r"主诉[：:]\s*([^\n\r]+)", "symptom"),
        (r"现病史[：:]\s*([^\n\r]{1,160})", "symptom"),
        (r"辅助检查[：:]\s*([^\n\r]{1,160})", "check"),
        (r"治疗方案[：:]\s*([^\n\r]{1,160})", "treatment"),
    ]
    for pat, typ in patterns:
        for m in re.finditer(pat, ehr):
            raw = m.group(1).strip()
            if len(raw) < 2:
                continue
            key = raw[:120]
            if key in seen:
                continue
            seen.add(key)
            entities.append({"raw": raw[:200], "type": typ})
            if len(entities) >= 10:
                return entities
    if not entities and len(ehr.strip()) > 15:
        snippet = re.sub(r"\s+", " ", ehr.strip())[:180]
        entities.append({"raw": snippet, "type": "disease"})
    return entities[:12]


async def mock_sse_events(body: ChatStreamRequest) -> AsyncGenerator[Dict[str, Any], None]:
    delay = 0.05
    ehr = body.ehr_text or ""

    entities = _derive_mock_entities(ehr)
    qs: List[str] = [ehr[:1200]]
    for ent in entities:
        qs.append(ent["raw"])
    candidates = icd_catalog.search_icd(qs, max_total=10)
    if not candidates:
        candidates = icd_catalog.search_icd([ehr[:800], "咳嗽"], max_total=8)

    items = [
        {"code": c["code"], "name": c["name"], "score": float(c.get("score", 0.5))}
        for c in candidates[:8]
    ]
    top = items[:5] if items else [{"code": "Z00.000", "name": "一般健康查体", "score": 0.3}]

    def step(node: str, status: str) -> Dict[str, Any]:
        return {"event": "step", "data": json.dumps({"node": node, "status": status}, ensure_ascii=False)}

    for node in ("ner_node", "standardize_node"):
        yield step(node, "running")
        await asyncio.sleep(delay)
        yield step(node, "done")
        await asyncio.sleep(delay)

    for e in entities:
        yield {"event": "entity", "data": json.dumps(e, ensure_ascii=False)}
        await asyncio.sleep(delay * 0.45)

    yield step("kcr_node", "running")
    await asyncio.sleep(delay)
    yield step("kcr_node", "done")
    await asyncio.sleep(delay)

    for ent in entities[:4]:
        name = ent["raw"][:40]
        md = (
            f"## {name}\n"
            "- **Mock 知识卡**：占位说明；配置 LLM 后将生成医学要点。\n"
            "- **提示**：用于辅助 ICD 候选解释。"
        )
        yield {"event": "card", "data": json.dumps({"entity": name, "markdown": md}, ensure_ascii=False)}
        await asyncio.sleep(delay * 0.45)

    yield step("retrieve_node", "running")
    await asyncio.sleep(delay)
    yield step("retrieve_node", "done")
    await asyncio.sleep(delay)

    for cand in candidates:
        yield {"event": "candidate", "data": json.dumps(cand, ensure_ascii=False)}
        await asyncio.sleep(delay * 0.32)

    rank_nodes = ("expert_node", "clinician_node", "outpatient_node")
    stages = ("expert", "clinician", "outpatient")
    for node, stage in zip(rank_nodes, stages):
        yield step(node, "running")
        await asyncio.sleep(delay * 0.6)
        yield {
            "event": "rank",
            "data": json.dumps({"stage": stage, "items": top}, ensure_ascii=False),
        }
        await asyncio.sleep(delay * 0.4)
        yield step(node, "done")
        await asyncio.sleep(delay * 0.35)

    yield step("coordinator_node", "running")
    await asyncio.sleep(delay * 0.6)

    diag_hint = ""
    for e in entities:
        if e.get("type") == "disease":
            diag_hint = e["raw"][:80]
            break
    expl = (
        f"（Mock）结合病历中的「{diag_hint or '关键片段'}」与检索候选排序。"
        "配置 LLM_API_KEY 后将输出模型生成的编码理由。"
    )
    yield {"event": "token", "data": json.dumps({"text": expl}, ensure_ascii=False)}

    final_codes: List[Dict[str, Any]] = []
    for i, it in enumerate(top[:4]):
        final_codes.append(
            {
                "code": it["code"],
                "name": it["name"],
                "confidence": round(0.88 - i * 0.06, 2),
                "reason": "Mock：由病历关键词检索评分前列候选生成。",
            },
        )
    yield {"event": "final", "data": json.dumps({"codes": final_codes}, ensure_ascii=False)}
    await asyncio.sleep(delay * 0.5)
    yield step("coordinator_node", "done")
    await asyncio.sleep(delay * 0.35)
    yield {"event": "done", "data": "{}"}

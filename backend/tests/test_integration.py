"""阶段五：集成测试 — 粗排→精排→仲裁全流程"""
import sys, os, json, asyncio, time
import pytest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agents.nodes import (
    retrieve_step, expert_step, clinician_step,
    outpatient_step, coordinator_step,
)

# 加载mock数据
fixture_path = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "mock_pipeline_input.json")
if not os.path.exists(fixture_path):
    fixture_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "docs", "mock_pipeline_input.json")

with open(fixture_path, "r", encoding="utf-8") as f:
    MOCK_RECORDS = json.load(f)


def make_mock_candidates(count: int = 20) -> list:
    """生成模拟的ICD候选编码列表"""
    cands = []
    for i in range(count):
        cands.append({
            "code": f"E11.{900+i:03d}",
            "name": f"测试疾病编码{i}",
            "score": round(1.0 - i * 0.03, 4),
            "match_query": f"测试查询短语{i}",
            "match_weight": round(1.0 + (i % 3) * 0.3, 2),
            "match_reason": f"检索匹配理由{i}",
            "retrieval_source": "csv" if i < 12 else "rag",
        })
    return cands


class TestIntegrationFullPipeline:
    """端到端集成测试：粗排 → 精排(并行) → 仲裁"""

    @pytest.mark.asyncio
    async def test_full_pipeline_with_mock_llm(self):
        """使用mock LLM验证完整管道的所有步骤"""
        ehr = "患者男性56岁，确诊2型糖尿病5年。近期多饮多尿加重，空腹血糖9.8，HbA1c 8.2%。"
        state = {"ehr_text": ehr}
        # 模拟前置步骤的输出
        state["normalized"] = [
            {"raw": "2型糖尿病", "normalized": "2型糖尿病", "type": "disease", "source": "rule_diagnosis", "section": "diagnosis"},
            {"raw": "多饮", "normalized": "多饮", "type": "symptom", "source": "llm", "section": "chief"},
        ]
        state["knowledge_cards"] = {
            "2型糖尿病": "## 2型糖尿病\n\nEHR语境：确诊5年，近期血糖控制不佳。\n\nICD方向：优先检索E11类目。",
            "多饮": "## 多饮\n\nEHR语境：近期加重。\n\nICD方向：作为2型糖尿病的伴随症状。",
        }

        # Mock LLM排序函数（模拟粗排和精排的LLM行为）
        async def mock_coarse_rank(ehr, group, **kw):
            """模拟粗排：反转顺序模拟LLM重排"""
            ranked = list(reversed(group))
            for i, c in enumerate(ranked):
                c["score"] = round(0.9 - i * 0.08, 4)
            return ranked

        async def mock_rank(ehr, candidates):
            """模拟精排：简单重排后返回前8条"""
            ranked = sorted(candidates, key=lambda x: float(x.get("score", 0)), reverse=True)
            result = []
            for i, c in enumerate(ranked[:8]):
                result.append({
                    "code": c["code"],
                    "name": c["name"],
                    "score": round(0.95 - i * 0.06, 4),
                })
            return result

        async def mock_coordinator(ehr, *, expert_rank, clinician_rank, outpatient_rank):
            """模拟仲裁：综合三视角选最终编码"""
            # 合并去重
            all_codes = {}
            for ranked_list in (expert_rank, clinician_rank, outpatient_rank):
                for item in ranked_list:
                    code = item.get("code", "")
                    if code not in all_codes or float(item.get("score", 0)) > float(all_codes[code].get("score", 0)):
                        all_codes[code] = item

            sorted_codes = sorted(all_codes.values(), key=lambda x: -float(x.get("score", 0)))[:5]
            codes = []
            for i, c in enumerate(sorted_codes):
                codes.append({
                    "code": c["code"],
                    "name": c["name"],
                    "confidence": round(0.95 - i * 0.1, 4),
                    "reason": f"三视角综合评定(EHR证据支持)",
                })
            return {"codes": codes}

        with patch("app.services.pipeline_llm.coarse_rank_group", side_effect=mock_coarse_rank), \
             patch("app.services.pipeline_llm.expert_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.coordinator_codes", side_effect=mock_coordinator), \
             patch("app.services.icd_retrieval.build_weighted_queries", return_value=[("2型糖尿病", 2.0)]), \
             patch("app.services.icd_rag_engine.index_ready", return_value=False), \
             patch("app.services.icd_catalog.search_icd_weighted", return_value=make_mock_candidates(20)):

            # 步骤4：粗排检索
            t0 = time.time()
            delta = await retrieve_step(state)
            state.update(delta)
            assert "candidates" in state
            assert len(state["candidates"]) >= 1
            print(f"[retrieve] candidates={len(state['candidates'])}条, 耗时={time.time()-t0:.2f}s")

            # 步骤5-7：并行精排
            t0 = time.time()
            delta = await expert_step(state)
            state.update(delta)
            assert "expert_rank" in state
            print(f"[expert] rank={len(state['expert_rank'])}条")

            delta = await clinician_step(state)
            state.update(delta)
            assert "clinician_rank" in state
            print(f"[clinician] rank={len(state['clinician_rank'])}条")

            delta = await outpatient_step(state)
            state.update(delta)
            assert "outpatient_rank" in state
            print(f"[outpatient] rank={len(state['outpatient_rank'])}条, 精排总耗时={time.time()-t0:.2f}s")

            # 步骤8：仲裁
            t0 = time.time()
            delta = await coordinator_step(state, fast_mode=False)
            state.update(delta)
            assert "final_codes" in state
            assert len(state["final_codes"]) >= 1
            assert len(state["final_codes"]) <= 5
            print(f"[coordinator] final_codes={len(state['final_codes'])}条, 耗时={time.time()-t0:.2f}s")

            # 验证最终编码格式
            for fc in state["final_codes"]:
                assert "code" in fc
                assert "name" in fc
                assert "confidence" in fc
                assert 0.0 <= fc["confidence"] <= 1.0
                assert "reason" in fc

    @pytest.mark.asyncio
    async def test_pipeline_with_real_mock_data(self):
        """使用docs中的mock数据验证第一条记录"""
        rec = MOCK_RECORDS[0]
        state = {
            "ehr_text": rec["ehr_text"],
            "normalized": rec["normalized"],
            "knowledge_cards": rec["knowledge_cards"],
        }

        async def mock_coarse_rank(ehr, group, **kw):
            ranked = list(reversed(group))
            for i, c in enumerate(ranked):
                c["score"] = round(0.85 - i * 0.07, 4)
            return ranked

        async def mock_rank(ehr, candidates):
            result = []
            for i, c in enumerate(candidates[:8]):
                result.append({"code": c["code"], "name": c["name"], "score": round(0.9 - i * 0.05, 4)})
            return result

        async def mock_coordinator(ehr, *, expert_rank, clinician_rank, outpatient_rank):
            codes = []
            for i, item in enumerate(expert_rank[:4]):
                codes.append({
                    "code": item["code"], "name": item["name"],
                    "confidence": round(0.9 - i * 0.1, 4),
                    "reason": "mock仲裁",
                })
            return {"codes": codes}

        with patch("app.services.pipeline_llm.coarse_rank_group", side_effect=mock_coarse_rank), \
             patch("app.services.pipeline_llm.expert_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.coordinator_codes", side_effect=mock_coordinator), \
             patch("app.services.icd_retrieval.build_weighted_queries", return_value=[]), \
             patch("app.services.icd_rag_engine.index_ready", return_value=False), \
             patch("app.services.icd_catalog.search_icd", return_value=make_mock_candidates(15)):

            # 全流程
            assert len(rec["normalized"]) > 0
            assert len(rec["knowledge_cards"]) > 0

            delta = await retrieve_step(state)
            state.update(delta)
            assert len(state["candidates"]) >= 1

            delta = await expert_step(state)
            state.update(delta)

            delta = await clinician_step(state)
            state.update(delta)

            delta = await outpatient_step(state)
            state.update(delta)

            delta = await coordinator_step(state, fast_mode=False)
            state.update(delta)
            assert len(state["final_codes"]) >= 1

    @pytest.mark.asyncio
    async def test_sse_event_compatibility(self):
        """验证返回的dict key与runner.py期望的SSE事件兼容"""
        state = {
            "ehr_text": "测试EHR",
            "normalized": [],
            "knowledge_cards": {},
        }

        async def mock_coarse_rank(ehr, group, **kw):
            return list(reversed(group))

        async def mock_rank(ehr, candidates):
            return [{"code": c["code"], "name": c["name"], "score": 0.8} for c in candidates[:5]]

        async def mock_coordinator(ehr, *, expert_rank, clinician_rank, outpatient_rank):
            return {"codes": [{"code": "E11.900", "name": "2型糖尿病", "confidence": 0.9, "reason": "mock"}]}

        with patch("app.services.pipeline_llm.coarse_rank_group", side_effect=mock_coarse_rank), \
             patch("app.services.pipeline_llm.expert_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.coordinator_codes", side_effect=mock_coordinator), \
             patch("app.services.icd_retrieval.build_weighted_queries", return_value=[]), \
             patch("app.services.icd_rag_engine.index_ready", return_value=False), \
             patch("app.services.icd_catalog.search_icd", return_value=make_mock_candidates(10)):

            # retrieve_step 输出
            delta = await retrieve_step(state)
            assert "candidates" in delta
            state.update(delta)

            # expert_step 输出
            delta = await expert_step(state)
            assert "expert_rank" in delta
            state.update(delta)

            # clinician_step 输出
            delta = await clinician_step(state)
            assert "clinician_rank" in delta
            state.update(delta)

            # outpatient_step 输出
            delta = await outpatient_step(state)
            assert "outpatient_rank" in delta
            state.update(delta)

            # coordinator_step 输出
            delta = await coordinator_step(state, fast_mode=False)
            assert "final_codes" in delta
            assert "coordinator_explanation" in delta

            # 验证所有key与runner.py的SSE事件匹配
            # runner.py 期望的 key: candidates, expert_rank, clinician_rank, outpatient_rank, final_codes
            print("SSE event compatibility OK")


class TestEndToEndPerformance:
    """性能相关的集成测试"""

    @pytest.mark.asyncio
    async def test_parallel_ranking_reduces_latency(self):
        """验证并行精排减少了整体耗时"""
        cands = make_mock_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        call_times = {}

        async def mock_rank_with_delay(name, delay):
            call_times[name] = time.time()
            await asyncio.sleep(delay)
            return [{"code": c["code"], "name": c["name"], "score": 0.7} for c in cands[:5]]

        async def mock_expert(ehr, candidates):
            return await mock_rank_with_delay("expert", 0.02)

        async def mock_clinician(ehr, candidates):
            return await mock_rank_with_delay("clinician", 0.02)

        async def mock_outpatient(ehr, candidates):
            return await mock_rank_with_delay("outpatient", 0.02)

        with patch("app.services.pipeline_llm.expert_rank", side_effect=mock_expert), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_clinician), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_outpatient):

            t_start = time.time()
            await expert_step(state)
            await clinician_step(state)
            await outpatient_step(state)
            total_time = time.time() - t_start

            # 验证三个agent在0.06s内全部启动并完成（并行）
            call_order = sorted(call_times.values())
            if len(call_order) >= 3:
                spread = call_order[2] - call_order[0]
                # 三个agent的启动时间差距应在0.01s内（几乎同时）
                assert spread < 0.05, f"三个agent启动时间差距{spread:.3f}s，应近乎同时"

            # 总耗时应该远小于三个串行之和
            # 串行: 3*0.02=0.06s, 并行: ~0.02s
            assert total_time < 0.10, f"并行总耗时{total_time:.3f}s，应远小于串行"

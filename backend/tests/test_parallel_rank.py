"""阶段二测试：三专家并行精排"""
import sys, os, json, asyncio
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agents.nodes import expert_step, clinician_step, outpatient_step


def make_candidates(count: int = 12) -> list:
    cands = []
    for i in range(count):
        cands.append({
            "code": f"E11.{900+i:03d}",
            "name": f"测试疾病{i}",
            "score": round(1.0 - i * 0.04, 4),
            "match_query": f"查询{i}",
            "match_weight": 1.5,
        })
    return cands


class TestParallelRanking:
    """验证三专家并行调用：expert_step启动所有任务，clinician/outpatient取缓存"""

    @pytest.mark.asyncio
    async def test_expert_step_creates_tasks(self):
        """expert_step 应该在 state 中创建 _fine_rank_tasks"""
        cands = make_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        # Mock LLM
        async def mock_rank(ehr, candidates):
            await asyncio.sleep(0.01)
            return [{"code": c["code"], "name": c["name"], "score": 0.8} for c in candidates[:5]]

        with patch("app.services.pipeline_llm.expert_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_rank):
            result = await expert_step(state)
            assert "expert_rank" in result
            assert "_fine_rank_tasks" in state
            tasks = state["_fine_rank_tasks"]
            assert "expert" in tasks
            assert "clinician" in tasks
            assert "outpatient" in tasks

    @pytest.mark.asyncio
    async def test_clinician_uses_cached_task(self):
        """clinician_step 应该从 state 取预创建的task"""
        cands = make_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        async def mock_rank(ehr, candidates):
            await asyncio.sleep(0.01)
            return [{"code": c["code"], "name": c["name"], "score": 0.7} for c in candidates[:5]]

        with patch("app.services.pipeline_llm.expert_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_rank):
            await expert_step(state)
            result = await clinician_step(state)
            assert "clinician_rank" in result
            assert len(result["clinician_rank"]) > 0

    @pytest.mark.asyncio
    async def test_outpatient_uses_cached_task(self):
        """outpatient_step 应该从 state 取预创建的task"""
        cands = make_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        async def mock_rank(ehr, candidates):
            await asyncio.sleep(0.01)
            return [{"code": c["code"], "name": c["name"], "score": 0.6} for c in candidates[:5]]

        with patch("app.services.pipeline_llm.expert_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_rank), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_rank):
            await expert_step(state)
            _ = await clinician_step(state)
            result = await outpatient_step(state)
            assert "outpatient_rank" in result
            assert len(result["outpatient_rank"]) > 0

    @pytest.mark.asyncio
    async def test_three_agents_independent(self):
        """三个agent的结果应该互不影响（各自独立排序），返回值各自不同"""
        cands = make_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        async def mock_expert(ehr, candidates):
            return [{"code": c["code"], "name": c["name"], "score": 0.9} for c in candidates[:4]]

        async def mock_clinician(ehr, candidates):
            return [{"code": c["code"], "name": c["name"], "score": 0.7} for c in candidates[4:8]]

        async def mock_outpatient(ehr, candidates):
            return [{"code": c["code"], "name": c["name"], "score": 0.5} for c in candidates[8:12]]

        with patch("app.services.pipeline_llm.expert_rank", side_effect=mock_expert), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_clinician), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_outpatient):
            e_result = await expert_step(state)
            c_result = await clinician_step(state)
            o_result = await outpatient_step(state)

            # 验证返回结果各自不同（distinct rankings）
            assert e_result["expert_rank"][0]["code"] == cands[0]["code"]
            assert c_result["clinician_rank"][0]["code"] == cands[4]["code"]
            assert o_result["outpatient_rank"][0]["code"] == cands[8]["code"]

    @pytest.mark.asyncio
    async def test_parallel_faster_than_serial(self):
        """并行应比串行快（mock验证调用是并行的）"""
        cands = make_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        call_order = []

        async def mock_rank_with_delay(name, delay):
            call_order.append(f"{name}_start")
            await asyncio.sleep(delay)
            call_order.append(f"{name}_end")
            return [{"code": c["code"], "name": c["name"], "score": 0.5} for c in cands[:5]]

        async def mock_expert(ehr, candidates):
            return await mock_rank_with_delay("expert", 0.01)

        async def mock_clinician(ehr, candidates):
            return await mock_rank_with_delay("clinician", 0.01)

        async def mock_outpatient(ehr, candidates):
            return await mock_rank_with_delay("outpatient", 0.01)

        with patch("app.services.pipeline_llm.expert_rank", side_effect=mock_expert), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=mock_clinician), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=mock_outpatient):
            # 执行expert_step（启动全部三个）
            await expert_step(state)

            # 验证三个都启动了
            assert "expert_start" in call_order
            assert "clinician_start" in call_order
            assert "outpatient_start" in call_order
            # 三个 start 应该在任何一个 end 之前
            first_end_idx = min(
                call_order.index("expert_end") if "expert_end" in call_order else 999,
                call_order.index("clinician_end") if "clinician_end" in call_order else 999,
                call_order.index("outpatient_end") if "outpatient_end" in call_order else 999,
            )
            assert first_end_idx >= 3  # 至少三个start在第一个end之前

    @pytest.mark.asyncio
    async def test_all_three_input_is_candidates(self):
        """验证三个agent的输入都是candidates（非上一视角输出）"""
        cands = make_candidates(12)
        state = {"ehr_text": "测试EHR", "candidates": cands}

        received_inputs = {}

        async def capture_input(ehr, candidates):
            received_inputs[id(asyncio.current_task())] = candidates
            return [{"code": c["code"], "name": c["name"], "score": 0.5} for c in candidates[:5]]

        with patch("app.services.pipeline_llm.expert_rank", side_effect=capture_input), \
             patch("app.services.pipeline_llm.clinician_rank", side_effect=capture_input), \
             patch("app.services.pipeline_llm.outpatient_rank", side_effect=capture_input):
            await expert_step(state)
            await clinician_step(state)
            await outpatient_step(state)

            for task_id, inp in received_inputs.items():
                assert inp == cands, f"agent收到的是candidates而非上一视角输出"

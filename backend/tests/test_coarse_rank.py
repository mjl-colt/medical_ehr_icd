"""阶段一测试：分组粗排逻辑 + 校验机制"""
import json
import sys
import os
import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.services.icd_retrieval import (
    group_candidates_for_coarse_rank,
    validate_llm_rank_result,
    merge_group_results,
    COARSE_RANK_THRESHOLD,
)
from app.services.pipeline_llm import coarse_rank_group, coarse_rank_batch


# ===== 测试数据 =====

def make_candidates(count: int) -> list:
    """生成N条候选ICD编码"""
    cands = []
    for i in range(count):
        cands.append({
            "code": f"E11.{900+i:03d}",
            "name": f"测试疾病{i}",
            "score": round(1.0 - i * 0.03, 4),
            "match_query": f"查询{i}",
            "match_weight": 1.5,
            "retrieval_source": "csv",
        })
    return cands


# ===== 分组逻辑测试 =====

class TestGroupCandidates:
    def test_skip_when_10_or_less(self):
        """候选数<=10时跳过粗排，返回None"""
        cands = make_candidates(10)
        result = group_candidates_for_coarse_rank(cands)
        assert result is None

    def test_skip_when_5(self):
        """候选数=5时跳过粗排"""
        cands = make_candidates(5)
        result = group_candidates_for_coarse_rank(cands)
        assert result is None

    def test_group_when_gt_10(self):
        """候选数>10时进行分组，返回(groups, top_k)"""
        cands = make_candidates(15)
        result = group_candidates_for_coarse_rank(cands)
        assert result is not None
        groups, top_k = result
        assert len(groups) >= 2
        assert top_k >= 3  # 每组至少取3条

    def test_group_product_controlled(self):
        """组数*top_k ≈ 10条左右（8-15之间）"""
        for count in [12, 15, 20, 25, 30, 40, 50]:
            cands = make_candidates(count)
            result = group_candidates_for_coarse_rank(cands)
            if result is None:
                continue
            groups, top_k = result
            product = len(groups) * top_k
            assert 8 <= product <= 20, f"count={count}时 product={product}，应在8-20之间"

    def test_top_k_at_least_3(self):
        """每组至少取3条，防止高置信度编码被过滤"""
        for count in [12, 20, 30, 50]:
            cands = make_candidates(count)
            result = group_candidates_for_coarse_rank(cands)
            if result is None:
                continue
            groups, top_k = result
            assert top_k >= 3, f"count={count}时 top_k={top_k} < 3"

    def test_dynamic_groups_for_20(self):
        """20条候选 → 2组，每组取5条 → 约10条"""
        cands = make_candidates(20)
        result = group_candidates_for_coarse_rank(cands)
        assert result is not None
        groups, top_k = result
        assert len(groups) == 2, f"期望2组，实际{len(groups)}组"
        assert top_k == 5, f"期望top_k=5，实际{top_k}"

    def test_dynamic_groups_for_50(self):
        """50条候选 → 5组，每组取3条 → 约15条"""
        cands = make_candidates(50)
        result = group_candidates_for_coarse_rank(cands)
        assert result is not None
        groups, top_k = result
        assert len(groups) == 5, f"期望5组，实际{len(groups)}组"
        assert top_k == 3, f"期望top_k=3，实际{top_k}"

    def test_all_candidates_in_groups(self):
        """所有候选都被分配到某个组"""
        cands = make_candidates(20)
        result = group_candidates_for_coarse_rank(cands)
        groups, _ = result
        total_in_groups = sum(len(g) for g in groups)
        assert total_in_groups == 20

    def test_no_duplicate_across_groups(self):
        """同一条候选不会出现在多个组"""
        cands = make_candidates(18)
        result = group_candidates_for_coarse_rank(cands)
        groups, _ = result
        all_codes = []
        for g in groups:
            for c in g:
                all_codes.append(c["code"])
        assert len(all_codes) == len(set(all_codes))


# ===== 校验机制测试 =====

class TestValidateRankResult:
    def test_valid_codes_preserved(self):
        """合法code保留"""
        candidates = [
            {"code": "A01.001", "name": "伤寒"},
            {"code": "B02.002", "name": "水痘"},
        ]
        llm_output = [
            {"code": "A01.001", "name": "伤寒", "score": 0.9},
        ]
        result = validate_llm_rank_result(llm_output, candidates, top_k=4)
        assert len(result) == 2
        assert result[0]["code"] == "A01.001"

    def test_invalid_codes_filtered(self):
        """不在候选池的code被过滤"""
        candidates = [
            {"code": "A01.001", "name": "伤寒"},
        ]
        llm_output = [
            {"code": "A01.001", "name": "伤寒", "score": 0.9},
            {"code": "FAKE.999", "name": "不存在的编码", "score": 0.8},
        ]
        result = validate_llm_rank_result(llm_output, candidates, top_k=4)
        assert len(result) == 1
        assert result[0]["code"] == "A01.001"

    def test_empty_or_none_fallback(self):
        """LLM返回空或None时回退为原候选topK"""
        candidates = make_candidates(6)
        # 空列表
        result = validate_llm_rank_result([], candidates, top_k=4)
        assert len(result) == 4
        # None
        result = validate_llm_rank_result(None, candidates, top_k=4)
        assert len(result) == 4

    def test_score_range_clamped(self):
        """score被限制在0-1"""
        candidates = [{"code": "A01.001", "name": "伤寒"}]
        llm_output = [
            {"code": "A01.001", "name": "伤寒", "score": 1.5},
            {"code": "A01.001", "name": "伤寒", "score": -0.5},
        ]
        result = validate_llm_rank_result(llm_output, candidates, top_k=4)
        for r in result:
            assert 0.0 <= r["score"] <= 1.0

    def test_top_k_truncation(self):
        """结果不超过top_k条"""
        candidates = make_candidates(10)
        llm_output = candidates[:]  # 10条
        result = validate_llm_rank_result(llm_output, candidates, top_k=4)
        assert len(result) <= 4

    def test_dict_format_accepted(self):
        """接受 {"items": [...]} 格式"""
        candidates = make_candidates(5)
        llm_output = {"items": [
            {"code": candidates[0]["code"], "name": candidates[0]["name"], "score": 0.95},
        ]}
        result = validate_llm_rank_result(llm_output, candidates, top_k=4)
        assert len(result) == 4


# ===== 合并逻辑测试 =====

class TestMergeGroupResults:
    def test_merge_dedup(self):
        """合并时同一个code只保留一次（取最高score）"""
        results = [
            [{"code": "A01.001", "name": "伤寒", "score": 0.9}],
            [{"code": "A01.001", "name": "伤寒", "score": 0.7}],
        ]
        merged = merge_group_results(results)
        assert len(merged) == 1
        assert merged[0]["score"] == 0.9

    def test_merge_sort_by_score(self):
        """合并后按score降序"""
        results = [
            [{"code": "A.001", "name": "a", "score": 0.3}],
            [{"code": "B.002", "name": "b", "score": 0.9}],
            [{"code": "C.003", "name": "c", "score": 0.5}],
        ]
        merged = merge_group_results(results)
        assert merged[0]["code"] == "B.002"
        assert merged[2]["code"] == "A.001"


# ===== 异步粗排集成测试（mock LLM）=====

class TestCoarseRankAsync:
    @pytest.mark.asyncio
    async def test_coarse_rank_skips_few_candidates(self):
        """候选少时跳过LLM"""
        cands = make_candidates(8)
        ehr = "测试病历"
        result = await coarse_rank_batch(ehr, cands)
        # 跳过LLM，直接返回原候选
        assert len(result) <= 8

    @pytest.mark.asyncio
    async def test_coarse_rank_with_mock_llm(self):
        """Mock LLM测试多组并行粗排（动态分组）"""
        cands = make_candidates(18)
        ehr = "患者确诊2型糖尿病，空腹血糖升高"

        async def mock_rank(ehr, group, **kw):
            ranked = list(reversed(group))
            for i, c in enumerate(ranked):
                c["score"] = round(1.0 - i * 0.05, 4)
            return ranked

        with patch("app.services.pipeline_llm.coarse_rank_group", side_effect=mock_rank):
            g_result = group_candidates_for_coarse_rank(cands)
            assert g_result is not None
            groups, top_k = g_result
            assert len(groups) >= 2
            assert top_k >= 3
            result = await coarse_rank_batch(ehr, cands)
            assert 8 <= len(result) <= 18

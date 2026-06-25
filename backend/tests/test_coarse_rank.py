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
        groups = group_candidates_for_coarse_rank(cands)
        assert groups is None

    def test_skip_when_5(self):
        """候选数=5时跳过粗排"""
        cands = make_candidates(5)
        groups = group_candidates_for_coarse_rank(cands)
        assert groups is None

    def test_group_when_gt_10(self):
        """候选数>10时进行分组"""
        cands = make_candidates(15)
        groups = group_candidates_for_coarse_rank(cands, group_size=6, top_k_per_group=4)
        assert groups is not None
        assert len(groups) >= 2  # 至少2组

    def test_group_product_ge_10(self):
        """组数*top_k >= 10"""
        for count in [11, 15, 20, 30]:
            cands = make_candidates(count)
            groups = group_candidates_for_coarse_rank(cands, group_size=6, top_k_per_group=4)
            if groups is None:
                continue
            product = len(groups) * 4  # top_k_per_group=4
            assert product >= 10, f"count={count}时 product={product} < 10"

    def test_all_candidates_in_groups(self):
        """所有候选都被分配到某个组"""
        cands = make_candidates(20)
        groups = group_candidates_for_coarse_rank(cands, group_size=6, top_k_per_group=4)
        total_in_groups = sum(len(g) for g in groups)
        assert total_in_groups == 20

    def test_no_duplicate_across_groups(self):
        """同一条候选不会出现在多个组"""
        cands = make_candidates(18)
        groups = group_candidates_for_coarse_rank(cands, group_size=6, top_k_per_group=4)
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
        assert len(result) == 1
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
        assert len(result) == 1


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
        result = await coarse_rank_batch(ehr, cands, top_k_per_group=4)
        # 跳过LLM，直接返回原候选
        assert len(result) <= 8

    @pytest.mark.asyncio
    async def test_coarse_rank_with_mock_llm(self):
        """Mock LLM测试多组并行粗排"""
        cands = make_candidates(18)
        ehr = "患者确诊2型糖尿病，空腹血糖升高"

        # Mock coarse_rank_group
        async def mock_rank(ehr, group):
            # 模拟LLM排序：反转组内顺序表示"重排"
            ranked = list(reversed(group))
            for i, c in enumerate(ranked):
                c["score"] = round(1.0 - i * 0.05, 4)
            return ranked

        with patch("app.services.pipeline_llm.coarse_rank_group", side_effect=mock_rank):
            groups = group_candidates_for_coarse_rank(cands, group_size=6, top_k_per_group=4)
            assert groups is not None
            result = await coarse_rank_batch(ehr, cands, top_k_per_group=4)
            assert len(result) >= 10
            assert len(result) <= 18

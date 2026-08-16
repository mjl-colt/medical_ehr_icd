from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing_extensions import Annotated


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    cors_origins: str = "http://localhost:5173,http://localhost:8080,http://127.0.0.1:8080"
    database_url: str = "sqlite:///./icd.db"

    # DeepSeek / OpenAI 兼容：与官方 SDK 一致，默认 DeepSeek
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = "sk-b445979043ce416fb9b79c16708f4690"
    # 可选：与官方示例一致的环境变量名
    deepseek_api_key: str = "sk-b445979043ce416fb9b79c16708f4690"
    llm_model: str = "deepseek-v4-pro"

    # DeepSeek 思考链（与官方 extra_body + reasoning_effort 对齐；若接口报错会自动降级重试）
    llm_deepseek_thinking: bool = True
    llm_deepseek_reasoning_effort: str = "high"

    # JSON 类步骤是否用 stream=True 聚合（仍为一次解析，减轻首字延迟）
    llm_json_use_stream: bool = True

    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"

    chroma_icd_dir: str = "./app/data/chroma_icd10"
    # ICD-10 CSV；相对路径相对于 backend 目录。空则优先 app/data/icd10.csv，否则 icd10_sample.csv
    icd_data_file: str = ""
    # ICD 语义检索（FAISS + sentence-transformers）；默认关闭，避免无索引/torch 环境报错
    icd_rag_enabled: bool = True
    # 显式消融模式优先；auto 保持旧 ICD_RAG_ENABLED 兼容语义
    icd_retrieval_mode: Literal["auto", "csv", "rag", "dual"] = "auto"
    icd_rag_unavailable_policy: Literal["error", "empty", "fallback_csv"] = "fallback_csv"
    icd_recall_pool_size: Annotated[int, Field(ge=1, le=500)] = 36
    icd_candidate_output_limit: Annotated[int, Field(ge=1, le=100)] = 12
    icd_csv_query_limit: Annotated[int, Field(ge=1, le=100)] = 18
    icd_csv_per_query_cap: Annotated[int, Field(ge=1, le=500)] = 14
    icd_csv_hit_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.008
    icd_csv_supplement_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.012
    icd_csv_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    icd_merge_min_score: Annotated[Optional[float], Field(ge=0.0, le=1.0)] = None
    # CSV 疾病名称 BM25：无 gold 数据前采用偏召回的基线，阈值默认关闭。
    icd_bm25_k1: Annotated[float, Field(gt=0.0, le=10.0)] = 1.5
    icd_bm25_b: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    icd_bm25_per_variant_top_k: Annotated[int, Field(ge=1, le=500)] = 50
    icd_bm25_min_score: Annotated[float, Field(ge=0.0)] = 0.0
    icd_bm25_min_relative_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    icd_bm25_raw_weight: Annotated[float, Field(ge=0.0, le=10.0)] = 0.0
    icd_bm25_dis_weight: Annotated[float, Field(gt=0.0, le=10.0)] = 1.2
    icd_bm25_sym_weight: Annotated[float, Field(gt=0.0, le=10.0)] = 1.0
    icd_card_keyword_weight: Annotated[float, Field(ge=0.0, le=10.0)] = 1.0
    icd_card_modifier_weight: Annotated[float, Field(ge=0.0, le=10.0)] = 0.7
    icd_card_semantic_weight: Annotated[float, Field(ge=0.0, le=10.0)] = 0.5
    icd_avoid_term_mark_enabled: bool = True
    icd_bm25_entity_rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    # CSV BM25 与知识卡 FAISS 只按各自排名做融合，避免比较异构原始分数。
    icd_dual_rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    icd_dual_bm25_weight: Annotated[float, Field(gt=0.0, le=10.0)] = 1.0
    icd_dual_rag_weight: Annotated[float, Field(gt=0.0, le=10.0)] = 0.5
    # GTE 系多语种嵌入（中文 ICD 友好）；可改为其它 HuggingFace 句向量模型
    icd_rag_embed_model: str = "D:\develop\code\medical\medical_ehr_icd\models\gte-multilingual-base"
    icd_rag_top_k: Annotated[int, Field(ge=1, le=500)] = 12
    icd_rag_min_similarity: Annotated[float, Field(ge=-1.0, le=1.0)] = 0.30
    icd_rag_merge_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.12
    icd_rag_max_weighted_queries: Annotated[int, Field(ge=0, le=500)] = 22
    icd_rag_index_path: str = ""
    icd_rag_meta_path: str = ""
    icd_rag_device: str = ""
    fast_mode: bool = False
    use_mock_sse: bool = False

    # Phase 4：EHR 边界、LLM 超时、SSE 保活、提示词版本（v1 基线 / v2 校准）
    ehr_max_chars: int = 32000
    llm_http_timeout_sec: float = 180.0
    sse_ping_interval_sec: float = 15.0
    llm_prompt_variant: str = "v1"

    # V4：检索与排序流水线使用独立版本开关，避免旧 .env 的 LLM_PROMPT_VARIANT
    # 继续把生产路径锁在历史提示词。
    icd_pipeline_prompt_variant: Literal["v1", "v2", "v3"] = "v3"
    llm_structured_repair_attempts_v4: Annotated[int, Field(ge=0, le=1)] = 1
    knowledge_card_batch_max_chars_v4: Annotated[int, Field(ge=36000, le=120000)] = 60000

    # V4 检索参数：旧字段保留用于历史消融，生产路径读取以下明确配置。
    icd_bm25_query_top_k_v4: Annotated[int, Field(ge=1, le=500)] = 12
    icd_bm25_relative_threshold_v4: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    icd_rag_query_top_k_v4: Annotated[int, Field(ge=1, le=500)] = 5
    icd_dual_bm25_weight_v4: Annotated[float, Field(gt=0.0, le=10.0)] = 1.0
    icd_dual_rag_weight_v4: Annotated[float, Field(gt=0.0, le=10.0)] = 1.0

    # --- 粗排（分组LLM排序）---
    coarse_rank_enabled: bool = True
    coarse_rank_threshold: Annotated[int, Field(ge=0, le=500)] = 10
    coarse_rank_group_size: Annotated[int, Field(ge=2, le=100)] = 10
    coarse_rank_top_k: Annotated[int, Field(ge=1, le=100)] = 4
    coarse_rank_selection_mode: Literal["target", "fixed"] = "target"
    coarse_rank_target_total: Annotated[int, Field(ge=1, le=100)] = 10
    coarse_rank_min_per_group: Annotated[int, Field(ge=1, le=100)] = 3
    coarse_rank_grouping_strategy: Literal[
        "random", "sequential", "score_round_robin", "source_round_robin"
    ] = "random"
    coarse_rank_random_seed: int = 0
    coarse_rank_llm_temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.15
    coarse_rank_prompt_variant: Literal["v1", "v2_no_example", "v2_example"] = "v2_example"
    coarse_rank_threshold_v4: Annotated[int, Field(ge=1, le=500)] = 15
    coarse_rank_target_total_v4: Annotated[int, Field(ge=1, le=100)] = 12
    coarse_rank_min_output_v4: Annotated[int, Field(ge=1, le=100)] = 10
    coarse_rank_max_output_v4: Annotated[int, Field(ge=1, le=100)] = 15
    coarse_rank_group_size_v4: Annotated[int, Field(ge=2, le=100)] = 10
    coarse_rank_parallel_workers_v4: Annotated[int, Field(ge=1, le=32)] = 6

    # --- 精排消融 ---
    fine_rank_parallel: bool = True  # 旧开关：auto兼容时映射到并行/串行
    fine_rank_mode: Literal["independent_parallel", "independent_serial", "cascade"] = "independent_parallel"
    fine_rank_agents: str = "expert,clinician,outpatient"
    fine_rank_order: str = "expert,clinician,outpatient"

    # --- 仲裁消融 ---
    coordinator_strategy: Literal["llm", "average", "max", "rrf", "vote"] = "llm"
    coordinator_rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    final_code_min: Annotated[int, Field(ge=2, le=5)] = 2
    final_code_max: Annotated[int, Field(ge=2, le=5)] = 5
    coordinator_output_min_v4: Annotated[int, Field(ge=1, le=7)] = 1
    coordinator_output_max_v4: Annotated[int, Field(ge=1, le=7)] = 7

    # --- 医学知识 RAG（PostgreSQL + pgvector + BGE-M3）；空 URL 则知识卡不走向量检索 ---
    medical_kb_pg_url: str = "postgresql://postgres:123@114.213.214.250:5432/medical_rag"
    medical_kb_top_k: int = 2
    medical_kb_source: str = ""
    medical_kb_disease_group: str = ""
    medical_kb_vector_top_k: int = 8
    medical_kb_bm25_top_k: int = 8
    medical_kb_bm25_statement_timeout_ms: int = 5000
    medical_kb_bm25_include_rag_text_like: bool = False
    medical_kb_candidate_top_k: int = 12
    medical_kb_rag_parallel_workers: int = 4
    medical_kb_rerank_enabled: bool = False
    medical_kb_rerank_model_name: str = "D:/develop/code/medical/medical_ehr_icd/models/bge-reranker-v2-m3"
    medical_kb_rerank_min_score: float = 0.0
    medical_kb_rerank_batch_size: int = 12
    medical_kb_rrf_k: int = 60
    knowledge_card_llm_thinking: bool = False
    knowledge_card_llm_parallel_workers: int = 3
    bge_m3_model_name: str = "D:/develop/code/medical/medical_ehr_icd/models/bge-m3"
    bge_m3_use_fp16: bool = False
    bge_m3_max_length: int = 512

    @property
    def icd_retrieval_mode_effective(self) -> str:
        if self.icd_retrieval_mode != "auto":
            return self.icd_retrieval_mode
        return "dual" if self.icd_rag_enabled else "csv"

    @property
    def icd_merge_min_score_effective(self) -> float:
        if self.icd_merge_min_score is not None:
            return float(self.icd_merge_min_score)
        return float(self.icd_rag_merge_min_score)

    @staticmethod
    def _parse_roles(value: str) -> tuple[str, ...]:
        return tuple(part.strip().lower() for part in value.split(",") if part.strip())

    @property
    def fine_rank_agents_list(self) -> tuple[str, ...]:
        return self._parse_roles(self.fine_rank_agents)

    @property
    def fine_rank_order_list(self) -> tuple[str, ...]:
        return self._parse_roles(self.fine_rank_order)

    @model_validator(mode="after")
    def validate_ablation_configuration(self) -> "Settings":
        allowed = {"expert", "clinician", "outpatient"}
        agents = self.fine_rank_agents_list
        order = self.fine_rank_order_list
        if not agents or len(set(agents)) != len(agents) or any(x not in allowed for x in agents):
            raise ValueError("FINE_RANK_AGENTS 必须是 expert/clinician/outpatient 的非空不重复子集")
        if len(set(order)) != len(order) or any(x not in allowed for x in order):
            raise ValueError("FINE_RANK_ORDER 包含非法或重复角色")
        if set(order) != set(agents) or len(order) != len(agents):
            raise ValueError("FINE_RANK_ORDER 必须恰好排列全部启用的 FINE_RANK_AGENTS")
        if self.coarse_rank_min_per_group > self.coarse_rank_group_size:
            raise ValueError("COARSE_RANK_MIN_PER_GROUP 不能超过 COARSE_RANK_GROUP_SIZE")
        if self.coarse_rank_top_k > self.coarse_rank_group_size:
            raise ValueError("COARSE_RANK_TOP_K 不能超过 COARSE_RANK_GROUP_SIZE")
        if self.final_code_min > self.final_code_max:
            raise ValueError("FINAL_CODE_MIN 不能超过 FINAL_CODE_MAX")
        if self.coarse_rank_min_output_v4 > self.coarse_rank_target_total_v4:
            raise ValueError("COARSE_RANK_MIN_OUTPUT_V4 不能超过目标输出数")
        if self.coarse_rank_target_total_v4 > self.coarse_rank_max_output_v4:
            raise ValueError("COARSE_RANK_TARGET_TOTAL_V4 不能超过最大输出数")
        if self.coordinator_output_min_v4 > self.coordinator_output_max_v4:
            raise ValueError("COORDINATOR_OUTPUT_MIN_V4 不能超过最大输出数")
        return self

    @property
    def llm_credential(self) -> str:
        return (self.llm_api_key or self.deepseek_api_key).strip()

    @property
    def embedding_url_effective(self) -> str:
        return self.embedding_base_url.strip() or self.llm_base_url.strip()

    @property
    def embedding_key_effective(self) -> str:
        return self.embedding_api_key.strip() or self.llm_credential

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_credential)


@lru_cache
def get_settings() -> Settings:
    return Settings()

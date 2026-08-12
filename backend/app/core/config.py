"""Application configuration using Pydantic settings."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing_extensions import Annotated


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8", 
        extra="ignore"
    )

    # API Configuration
    cors_origins: str = "http://localhost:5173,http://localhost:8080,http://127.0.0.1:8080"
    database_url: str = "sqlite:///./icd.db"

    # LLM Configuration (DeepSeek / OpenAI compatible)
    llm_base_url: str = ""
    llm_api_key: str = ""
    deepseek_api_key: str = ""
    llm_model: str = "Deepseek-v4-pro"
    llm_deepseek_thinking: bool = True
    llm_deepseek_reasoning_effort: str = "high"
    llm_json_use_stream: bool = True

    # Embedding Configuration
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"

    # ICD-10 Configuration
    icd_data_file: str = ""
    icd_rag_enabled: bool = False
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
    icd_rag_embed_model: str = "Alibaba-NLP/gte-multilingual-base"
    icd_rag_top_k: Annotated[int, Field(ge=1, le=500)] = 12
    icd_rag_min_similarity: Annotated[float, Field(ge=-1.0, le=1.0)] = 0.30
    icd_rag_merge_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.12
    icd_rag_max_weighted_queries: Annotated[int, Field(ge=0, le=500)] = 22
    icd_rag_index_path: str = ""
    icd_rag_meta_path: str = ""
    icd_rag_device: str = ""

    # NER Configuration
    ner_use_hf: bool = False
    ner_hf_model: str = "iioSnail/bert-base-chinese-medical-ner"
    ner_use_local_rr: bool = True
    ner_rr_api_url: str = ""
    ner_rr_api_timeout_sec: float = 120.0

    # Performance Configuration
    fast_mode: bool = False
    use_mock_sse: bool = False
    ehr_max_chars: int = 32000
    llm_http_timeout_sec: float = 180.0
    sse_ping_interval_sec: float = 15.0
    llm_prompt_variant: str = "v1"

    # Coarse Ranking Configuration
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

    # Fine Ranking Configuration
    fine_rank_parallel: bool = True
    fine_rank_mode: Literal["independent_parallel", "independent_serial", "cascade"] = "independent_parallel"
    fine_rank_agents: str = "expert,clinician,outpatient"
    fine_rank_order: str = "expert,clinician,outpatient"

    # Coordinator Configuration
    coordinator_strategy: Literal["llm", "average", "max", "rrf", "vote"] = "llm"
    coordinator_rrf_k: Annotated[int, Field(ge=1, le=1000)] = 60
    final_code_min: Annotated[int, Field(ge=2, le=5)] = 2
    final_code_max: Annotated[int, Field(ge=2, le=5)] = 5

    # Medical Knowledge RAG Configuration (PostgreSQL + pgvector + BGE-M3)
    medical_kb_pg_url: str = ""
    medical_kb_top_k: int = 2
    medical_kb_source: str = ""
    medical_kb_disease_group: str = ""
    medical_kb_vector_top_k: int = 8
    medical_kb_bm25_top_k: int = 8
    medical_kb_bm25_statement_timeout_ms: int = 5000
    medical_kb_bm25_include_rag_text_like: bool = False
    medical_kb_candidate_top_k: int = 12
    medical_kb_rag_parallel_workers: int = 4
    medical_kb_rerank_enabled: bool = True
    medical_kb_rerank_model_name: str = ""
    medical_kb_rerank_min_score: float = 0.0
    medical_kb_rerank_batch_size: int = 12
    medical_kb_rrf_k: int = 60
    knowledge_card_llm_thinking: bool = False
    knowledge_card_llm_parallel_workers: int = 3
    bge_m3_model_name: str = ""
    bge_m3_use_fp16: bool = False
    bge_m3_max_length: int = 512

    @property
    def icd_retrieval_mode_effective(self) -> str:
        """Get effective ICD retrieval mode."""
        if self.icd_retrieval_mode != "auto":
            return self.icd_retrieval_mode
        return "dual" if self.icd_rag_enabled else "csv"

    @property
    def icd_merge_min_score_effective(self) -> float:
        """Get effective ICD merge minimum score."""
        if self.icd_merge_min_score is not None:
            return float(self.icd_merge_min_score)
        return float(self.icd_rag_merge_min_score)

    @staticmethod
    def _parse_roles(value: str) -> tuple[str, ...]:
        """Parse comma-separated role string."""
        return tuple(part.strip().lower() for part in value.split(",") if part.strip())

    @property
    def fine_rank_agents_list(self) -> tuple[str, ...]:
        """Get list of enabled fine-ranking agents."""
        return self._parse_roles(self.fine_rank_agents)

    @property
    def fine_rank_order_list(self) -> tuple[str, ...]:
        """Get ordered list of fine-ranking execution."""
        return self._parse_roles(self.fine_rank_order)

    @model_validator(mode="after")
    def validate_ablation_configuration(self) -> "Settings":
        """Validate ranking and coordinator configuration."""
        allowed = {"expert", "clinician", "outpatient"}
        agents = self.fine_rank_agents_list
        order = self.fine_rank_order_list
        
        if not agents or len(set(agents)) != len(agents) or any(x not in allowed for x in agents):
            raise ValueError("FINE_RANK_AGENTS must be non-empty unique subset of expert/clinician/outpatient")
        
        if len(set(order)) != len(order) or any(x not in allowed for x in order):
            raise ValueError("FINE_RANK_ORDER contains invalid or duplicate roles")
        
        if set(order) != set(agents) or len(order) != len(agents):
            raise ValueError("FINE_RANK_ORDER must exactly arrange all enabled FINE_RANK_AGENTS")
        
        if self.coarse_rank_min_per_group > self.coarse_rank_group_size:
            raise ValueError("COARSE_RANK_MIN_PER_GROUP cannot exceed COARSE_RANK_GROUP_SIZE")
        
        if self.coarse_rank_top_k > self.coarse_rank_group_size:
            raise ValueError("COARSE_RANK_TOP_K cannot exceed COARSE_RANK_GROUP_SIZE")
        
        if self.final_code_min > self.final_code_max:
            raise ValueError("FINAL_CODE_MIN cannot exceed FINAL_CODE_MAX")
        
        return self

    @property
    def llm_credential(self) -> str:
        """Get LLM API credential."""
        return (self.llm_api_key or self.deepseek_api_key).strip()

    @property
    def embedding_url_effective(self) -> str:
        """Get effective embedding URL."""
        return self.embedding_base_url.strip() or self.llm_base_url.strip()

    @property
    def embedding_key_effective(self) -> str:
        """Get effective embedding API key."""
        return self.embedding_api_key.strip() or self.llm_credential

    @property
    def llm_configured(self) -> bool:
        """Check if LLM is configured."""
        return bool(self.llm_credential)


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings instance."""
    return Settings()

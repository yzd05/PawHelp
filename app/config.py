from functools import lru_cache
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    AnyHttpUrl,
    Field,
    PositiveInt,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    chat_base_url: AnyHttpUrl = Field(
        validation_alias=AliasChoices("CHAT_BASE_URL", "OPENAI_BASE_URL")
    )
    openai_model: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ]
    fast_openai_model: str | None = None
    openai_api_key: SecretStr = Field(
        validation_alias=AliasChoices(
            "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"
        )
    )
    database_url: SecretStr
    shop_name: str = "本店"
    model_timeout_seconds: PositiveInt = 60
    fast_model_timeout_seconds: float = Field(default=15.0, gt=0)
    model_thinking_enabled: bool = False
    workflow_turn_timeout_seconds: float = Field(default=90.0, gt=0)
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)
    db_pool_recycle_seconds: int = Field(default=1800, ge=60)
    context_token_budget: PositiveInt = 4096
    model_max_output_tokens: PositiveInt = Field(default=1024, validation_alias=AliasChoices("MAX_OUTPUT_TOKENS", "MODEL_MAX_OUTPUT_TOKENS"))
    model_context_window: int = Field(default=0, ge=0)
    max_user_input_tokens: PositiveInt = 2000
    max_agent_steps: PositiveInt = 3
    tool_result_max_tokens: PositiveInt = 3000
    rerank_top_k: PositiveInt = 5
    evidence_chunk_max_tokens: PositiveInt = 600
    context_safety_tokens: PositiveInt = 1000
    context_target_turns: PositiveInt = 20
    context_chars_per_token: float = Field(default=1.2, ge=0.5, le=4)
    context_layer2_reply_chars: PositiveInt = 60
    context_layer2_tool_tokens: PositiveInt = 200
    context_summary_max_tokens: PositiveInt = 1000
    context_summary_max_chars: PositiveInt = 200
    context_summary_timeout_seconds: PositiveInt = 60
    tool_timeout_seconds: PositiveInt = 60
    tool_max_attempts: PositiveInt = 2
    mcp_enabled: bool = True
    mcp_logistics_url: str = "http://127.0.0.1:8101/mcp"
    mcp_aftersales_url: str = "http://127.0.0.1:8102/mcp"
    mcp_discovery_timeout_seconds: float = Field(default=3, gt=0, le=30)
    mcp_demo_secret: SecretStr = SecretStr("local-demo-only-change-me")
    mock_delay_seconds: float = Field(default=0.0, ge=0.0, le=120.0)
    tool_policy_path: str = "config/tool-policy.json"
    tool_plugins_path: str = "tool_plugins"
    structured_output_method: Literal["function_calling", "json_mode", "json_schema"] = "json_mode"
    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: PositiveInt = 16
    embedding_max_length: PositiveInt = 1024
    vectorize_batch_size: PositiveInt = 16
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: SecretStr = SecretStr("")
    retrieval_backend: Literal["local", "api"] = "local"
    retrieval_api_base_url: str = "https://api.siliconflow.cn/v1"
    retrieval_api_key: SecretStr = SecretStr("")
    retrieval_api_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    retrieval_api_rerank_logits: bool = False
    milvus_hybrid_collection: str = "knowledge_hybrid"
    knowledge_rerank_threshold: float = Field(default=0.1, ge=0, le=1)
    dense_recall_limit: PositiveInt = 50
    bm25_recall_limit: PositiveInt = 50
    rerank_limit: PositiveInt = 10
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_batch_size: PositiveInt = 8
    reranker_query_max_length: PositiveInt = 256
    reranker_passage_max_length: PositiveInt = 1024
    conversation_mining_batch_size: PositiveInt = 20
    topic_service_url: str = "http://127.0.0.1:8110"
    observability_enabled: bool = True
    langfuse_enabled: bool = False
    langfuse_base_url: str = "http://127.0.0.1:3000"
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    admin_token: SecretStr = SecretStr("")
    flywheel_interval_seconds: int = Field(default=0, ge=0)
    flywheel_batch_size: int = Field(default=5, ge=1, le=50)
    flywheel_candidate_limit: int = Field(default=100, ge=1, le=300)
    evaluation_interval_seconds: int = Field(default=0, ge=0)
    evaluation_sample_per_bucket: int = Field(default=2, ge=1, le=60)
    evaluation_max_model_calls: int = Field(default=100, ge=1, le=5000)
    evidence_calibration_path: str = "config/evidence-calibration.json"
    evidence_judge: Literal["llm", "jev", "shadow"] = "llm"
    typesafe_api_key: SecretStr | None = None
    jev_model: str = "jev-1.14.0"
    jev_timeout_seconds: float = Field(default=10, gt=0, le=60)
    jev_calibration_path: str = "config/jev-evidence-calibration.json"
    observation_snapshot_limit: int = Field(default=5, ge=1, le=20)
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)
    chat_rate_limit_per_minute: int = Field(default=0, ge=0, le=1000)
    chat_rate_limit_per_day: int = Field(default=0, ge=0, le=50000)
    chat_global_daily_limit: int = Field(default=0, ge=0, le=500000)
    chat_trust_proxy_headers: bool = False
    public_demo_readonly: bool = False
    fast_cache_enabled: bool = True
    fast_cache_ttl_seconds: float = Field(default=300.0, ge=0.0, le=86400.0)
    fast_cache_max_entries: PositiveInt = 512
    fast_path_enabled: bool = True
    speculative_retrieval_enabled: bool = True
    speculative_generation_enabled: bool = True
    fused_turn_understanding_enabled: bool = True

    @field_validator("fast_openai_model", mode="before")
    @classmethod
    def _normalize_fast_model(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return str(value).strip() or None

    @model_validator(mode="after")
    def _jev_needs_key(self) -> "Settings":
        if self.evidence_judge != "llm" and not (
            self.typesafe_api_key and self.typesafe_api_key.get_secret_value().strip()
        ):
            raise ValueError("EVIDENCE_JUDGE=jev/shadow 需要设置 TYPESAFE_API_KEY")
        return self

    @model_validator(mode="after")
    def _retrieval_api_needs_key(self) -> "Settings":
        if self.retrieval_backend == "api":
            if not self.retrieval_api_key.get_secret_value().strip():
                raise ValueError("RETRIEVAL_BACKEND=api 需要设置 RETRIEVAL_API_KEY")
            if self.evidence_calibration_path == "config/evidence-calibration.json":
                self.evidence_calibration_path = "config/evidence-calibration.api.json"
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )


@lru_cache
def get_settings() -> Settings:

    return Settings()

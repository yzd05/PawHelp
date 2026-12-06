from enum import Enum
from typing import Annotated, Literal
from uuid import UUID
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PositiveInt, StrictBool, field_validator, model_validator

KnowledgeContentType = Literal["faq", "policy", "manual", "conversation"]
ManualKnowledgeContentType = Literal["faq", "policy", "manual"]
VectorizeStatus = Literal["pending", "done", "failed", "deleting"]
SearchStrategyLiteral = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
FaithStatusLiteral = Literal["未解决", "已解决", "无需解决"]
MAX_KNOWLEDGE_CATEGORY_BYTES, MAX_KNOWLEDGE_SECTION_PATH_BYTES, MAX_KNOWLEDGE_BODY_BYTES, MAX_REVIEW_ANSWER_BYTES = 1_000, 2_000, 60_000, 30_000

def _strip_non_empty(value: str) -> str:
    if not (stripped := value.strip()):
        raise ValueError("value must not be empty")
    return stripped

def _check_utf8_bytes(value: str, limit: int, label: str) -> str:
    if len(value.encode("utf-8")) > limit:
        raise ValueError(f"{label} must not exceed {limit} UTF-8 bytes")
    return value

NonBlankStr = Annotated[str, AfterValidator(_strip_non_empty)]

class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
class _OrmModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)

class ChatRequest(_StrictModel):
    user_id: UUID
    conversation_id: PositiveInt | None = None
    message: NonBlankStr = Field(min_length=1, max_length=8000)

class PublicToolTrace(BaseModel):
    tool_call_id: str
    name: str
    label: str
    status: Literal["succeeded", "failed"] = "succeeded"
    source: Literal["builtin", "mcp"] = "builtin"
    mcp_server: str | None = None

class PublicSource(BaseModel):
    number: PositiveInt
    chunk_id: PositiveInt
    category: str
    section_path: str | None = None

class PublicMessage(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    tool_trace: list[PublicToolTrace] = Field(default_factory=list)
    sources: list[PublicSource] = Field(default_factory=list)
    suggested_actions: list[Literal["转人工", "建工单", "申请退款"]] = Field(default_factory=list)
    related_order_id: str | None = None
    feedback: Literal["up", "down"] | None = None

class TicketActionRequest(_StrictModel):
    user_id: UUID
    message_id: PositiveInt
    ticket_type: Literal["售后", "投诉", "咨询"]
    description: NonBlankStr = Field(min_length=1, max_length=2000)

class OrderSelectionRequest(_StrictModel):
    user_id: UUID
    message_id: PositiveInt
    order_id: str = Field(pattern=r"^\d{4,20}$")

class TicketConfirmationRequest(_StrictModel):
    user_id: UUID
    message_id: PositiveInt
    proposal_id: str = Field(min_length=1, max_length=64)
    confirmed: StrictBool

class RefundRequestAction(_StrictModel):
    user_id: UUID
    message_id: PositiveInt
    order_id: str = Field(pattern=r"^\d{4,20}$")
    reason: Literal["七天无理由", "商品破损", "质量问题", "发错或漏发", "其他"]
    description: str | None = Field(default=None, max_length=1000)
    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        return (value.strip() or None) if value is not None else None

class RequestType(str, Enum):
    REFUND = "refund"
    RETURN = "return"
    EXCHANGE = "exchange"
    REPAIR = "repair"
    LOGISTICS = "logistics"
    COMPLAINT = "complaint"
    INVOICE = "invoice"
    OTHER = "other"

class AfterSalesExtraction(BaseModel):
    order_id: str | None = Field(default=None, description="Customer-provided order identifier, if available.")
    request_type: RequestType = Field(description="After-sales request category.")
    expected_solution: str | None = Field(default=None, description="Resolution requested by the customer, if available.")

class ExtractionRequest(_StrictModel):
    description: NonBlankStr = Field(min_length=1, max_length=4000, description="Customer-provided after-sales description.")

class KnowledgeMaterial(BaseModel):
    path: str
    name: str
    content_type: KnowledgeContentType
    size: int
    character_count: int = 0
    line_count: int = 0
    chunk_count: int = 0
    key_clause_count: int = 0
    table_chunk_count: int = 0

class KnowledgePreviewRequest(_StrictModel):
    path: str = Field(min_length=1, max_length=512)
class MarkdownKnowledgeRequest(_StrictModel):
    markdown: NonBlankStr = Field(min_length=1, max_length=200_000)
    content_type: ManualKnowledgeContentType = "manual"
    vectorize_after: bool = True

class KnowledgeDraftView(_OrmModel):
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: KnowledgeContentType | None
    is_key_clause: bool
class MarkdownKnowledgePreviewItem(KnowledgeDraftView):
    is_table_block: bool
    duplicate: bool
class MarkdownKnowledgePreviewResult(BaseModel):
    items: list[MarkdownKnowledgePreviewItem]
    total: int
    key_clause_count: int
    table_block_count: int
    duplicate_count: int
    ingestible_count: int
class MarkdownKnowledgeIngestResult(BaseModel):
    inserted: int
    skipped_duplicates: int
    skipped_conflicts: int = 0
    vectorized: int

class ManualKnowledgeRequest(_StrictModel):
    category: NonBlankStr = Field(min_length=1, max_length=255)
    questions: NonBlankStr = Field(min_length=1)
    answer: NonBlankStr = Field(min_length=1)
    section_path: NonBlankStr | None = Field(default=None, max_length=512)
    content_type: ManualKnowledgeContentType = "manual"
    is_key_clause: bool = False
    @model_validator(mode="after")
    def validate_utf8_limits(self) -> "ManualKnowledgeRequest":
        _check_utf8_bytes(self.category, MAX_KNOWLEDGE_CATEGORY_BYTES, "category")
        if self.section_path is not None:
            _check_utf8_bytes(self.section_path, MAX_KNOWLEDGE_SECTION_PATH_BYTES, "section_path")
        if len(self.questions.encode("utf-8")) + len(self.answer.encode("utf-8")) > MAX_KNOWLEDGE_BODY_BYTES:
            raise ValueError(f"questions and answer combined must not exceed {MAX_KNOWLEDGE_BODY_BYTES} UTF-8 bytes")
        return self

class ReviewRequest(_StrictModel):
    approved_answer: str = Field(min_length=1, max_length=10_000)
    @field_validator("approved_answer")
    @classmethod
    def validate_approved_answer_utf8_bytes(cls, value: str) -> str:
        return _check_utf8_bytes(value, MAX_REVIEW_ANSWER_BYTES, "approved_answer")

class KnowledgeCitationView(_OrmModel):
    id: int
    category: str
    section_path: str | None = None
    questions: str
    answer: str
class KnowledgeChunkView(KnowledgeDraftView):
    id: int
    vector_id: str | None
    vectorize_status: VectorizeStatus
    source_kind: str
    source_path: str | None
class KnowledgeChunkPage(BaseModel):
    items: list[KnowledgeChunkView]
    page: PositiveInt
    page_size: PositiveInt
    total: int
    total_pages: PositiveInt
    all_total: int
    pending_total: int
    done_total: int
    failed_total: int = 0
class KnowledgeOverview(BaseModel):
    materials: int
    mysql_total: int
    pending_total: int
    done_total: int
    milvus_total: int | None
    milvus_collection: str
    dual_write_consistent: bool | None
    calibration_entries_changed: bool | None = None
class KnowledgeMiningStats(BaseModel):
    unprocessed_conversations: int
    extracted: int
    kept: int
    discarded: int
    batches: int
class KnowledgeMiningRequest(_StrictModel):
    confirm_external_model_usage: Literal[True]
    vectorize_after: bool = True
class KnowledgeMiningResult(BaseModel):
    conversations: int
    extracted: int
    kept: int
    discarded: int
    vectorized: int
class KnowledgeVectorizeResult(BaseModel):
    vectorized: int
class KnowledgeDeleteResult(BaseModel):
    deleted: int
class KnowledgeRecheckFlag(BaseModel):
    chunk_id: int
    verdict: Literal["duplicate", "conflict"]
    message: str
class KnowledgeSyncResult(BaseModel):
    replaced: int
    ingested: int
    vectorized: int
    rechecked: int = 0
    flagged: list[KnowledgeRecheckFlag] = Field(default_factory=list)
    recheck_unavailable: bool = False

class KnowledgeSearchRequest(_StrictModel):
    query: NonBlankStr = Field(min_length=1, max_length=1000)
    strategy: SearchStrategyLiteral = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    categories: list[str] = Field(default_factory=list, max_length=10)
    content_types: list[KnowledgeContentType] = Field(default_factory=list, max_length=4)
class KnowledgeSearchResult(BaseModel):
    matches: list["KnowledgeSearchMatch"]
    strategy: SearchStrategyLiteral
    confident: bool
    normalized_query: str
    synonyms: list[str]
class KnowledgeSearchMatch(KnowledgeChunkView):
    score: float

class RagEvalRunRequest(_StrictModel):
    confirm_external_model_usage: Literal[True]
    full_generation: bool = True
class FaithCaseReviewRequest(_StrictModel):
    status: FaithStatusLiteral
    resolution: str | None = Field(default=None, max_length=300)
    expected_seen_count: PositiveInt
    expected_status: FaithStatusLiteral
    expected_resolution: str | None = Field(default=None, max_length=300)
    @field_validator("resolution")
    @classmethod
    def normalize_resolution(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

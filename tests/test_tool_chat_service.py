from uuid import uuid4

from langchain_core.messages import HumanMessage
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.database.models import Conversation, LowConfidenceQuestion, Message
from app.schemas import ChatRequest
from app.services.tool_chat import ChatService
from tests.workflow_fakes import FixedEvidenceChecker, LabelledModel, LabelledSearch, cleanup_mysql, make_chunk, open_workflow, run_turn, tool_call, wf_settings

def _open(factory, model, *, confident: bool = True, checker: FixedEvidenceChecker | None = None):
    chunk = make_chunk(7, category="配送服务", questions="配送费用如何计算？", answer="配送费用会在结算页展示。", section_path="配送服务 / 配送费用", content_type="faq")
    cfg = wf_settings(shop_name="测试店", tool_timeout_seconds=1, tool_max_attempts=1, evidence_calibration_path=".scratch/nonexistent-calibration.json")
    return open_workflow(factory, model, search=LabelledSearch(confident, chunk=chunk), settings=cfg, **({"evidence_checker": checker} if checker else {}))

@pytest.fixture
async def database(mysql_session):
    factory = async_sessionmaker(mysql_session.bind, expire_on_commit=False)
    cids: list[int] = []
    yield factory, cids
    await cleanup_mysql(factory, cids=cids)

async def test_new_and_followup_turns_share_database_generated_context(database) -> None:
    factory, cids = database
    model, user_id = LabelledModel("订单", ["第一轮回答", "第二轮回答"]), uuid4()
    async with _open(factory, model) as service:
        assert isinstance(service, ChatService)
        first, e1 = await run_turn(service, ChatRequest(user_id=user_id, message="订单1001第一轮问题"))
        cids.append(first.conversation_id)
        second, e2 = await run_turn(service, ChatRequest(user_id=user_id, conversation_id=first.conversation_id, message="订单1001接着问"))
        assert isinstance(first.conversation_id, int) and e1[0].data == {"conversation_id": first.conversation_id}
        assert second.conversation_id == first.conversation_id and e2[-1].name == "done"
        seen = [m.content for m in model.agent_histories[-1] if isinstance(m, HumanMessage)]
        assert "订单1001第一轮问题" in seen and "订单1001接着问" in seen

async def test_tool_call_trace_is_persisted_and_converges(database) -> None:
    factory, cids = database
    async with _open(factory, LabelledModel("物流", [tool_call("query_logistics", '{"order_id":"1001"}', "call-1"), "包裹正在运输中。"])) as service:
        turn, events = await run_turn(service, ChatRequest(user_id=uuid4(), message="订单 1001 到哪了"))
        cids.append(turn.conversation_id)
        assert events[0].name == "conversation" and [e.data["status"] for e in events if e.name == "tool_status"] == ["running", "succeeded"]
        assert events[-1].name == "done" and events[-1].data["content"] == "包裹正在运输中。"
        async with factory() as session:
            rows = list(await session.scalars(select(Message).where(Message.conversation_id == turn.conversation_id).order_by(Message.id)))
        assert [r.role for r in rows] == ["user", "assistant"] and rows[-1].tool_trace[0]["name"] == "query_logistics"

async def test_model_failure_returns_a_safe_error_without_closing_conversation(database) -> None:
    factory, cids = database
    async with _open(factory, LabelledModel("订单", [RuntimeError("secret")])) as service:
        turn, events = await run_turn(service, ChatRequest(user_id=uuid4(), message="订单1001状态"))
        cids.append(turn.conversation_id)
        assert events[-1].name == "error" and "secret" not in str(events[-1].data)
        async with factory() as session:
            conv = await session.get(Conversation, turn.conversation_id)
        assert conv is not None and conv.status == "进行中"

async def test_knowledge_answer_returns_validated_citation_sources(database) -> None:
    factory, cids = database
    async with _open(factory, LabelledModel("商品咨询", ["运费请以结算页为准 [1]。"], decision={"task_kind": "general_information"}), checker=FixedEvidenceChecker(True)) as service:
        turn, events = await run_turn(service, ChatRequest(user_id=uuid4(), message="邮费是多少"))
        cids.append(turn.conversation_id)
        assert events[-1].name == "done" and events[-1].data["content"] == "运费请以结算页为准 [1]。"
        assert events[-1].data["sources"] == [{"number": 1, "chunk_id": 7, "category": "配送服务", "section_path": "配送服务 / 配送费用"}]

async def test_low_confidence_knowledge_refuses_and_enters_question_pool(database) -> None:
    factory, cids = database
    model = LabelledModel("商品咨询", decision={"task_kind": "general_information"})
    async with _open(factory, model, confident=False, checker=FixedEvidenceChecker(True)) as service:
        turn, events = await run_turn(service, ChatRequest(user_id=uuid4(), message="会员积分什么时候到账"))
        cids.append(turn.conversation_id)
        assert events[-1].name == "done" and "不会猜测" in events[-1].data["content"] and model.agent_calls == 0
        async with factory() as session:
            row = await session.scalar(select(LowConfidenceQuestion).where(LowConfidenceQuestion.conversation_id == turn.conversation_id))
        assert row is not None and row.source == "retrieval_low_conf" and row.raw_question == "会员积分什么时候到账"

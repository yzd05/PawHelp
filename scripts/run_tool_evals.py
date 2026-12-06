import asyncio
import json
from pathlib import Path
from random import Random
import re
from typing import NamedTuple
from uuid import uuid4
from sqlalchemy import delete, select
from app.config import Settings
from app.database.models import Conversation, ConversationSummary, LowConfidenceQuestion, Message, Order, RequestObservation, Shipment, ShipmentEvent, Ticket, ToolAuditLog
from app.database.session import create_async_engine_from_settings, create_session_factory
from app.llm import create_chat_model
from app.repositories.messages import MessageRepository
from app.schemas import ChatRequest
from app.workflow.graph import WorkflowChatService
from scripts._common import ROOT, read_jsonl, require

CASES_PATH, _KNOWLEDGE_STEPS = ROOT / "evals" / "tool_call_cases.jsonl", {"knowledge_retrieval", "query_faq"}
_STATUS_PARAPHRASES = {"accepted": ("accepted", "已揽收", "已接单", "已受理"), "in_transit": ("in_transit", "运输中", "正在运输", "运输途中"), "out_for_delivery": ("out_for_delivery", "派送中", "正在派送"), "delivered": ("delivered", "已签收", "已送达")}
_LOCATION_PARAPHRASES = {"配送中心": ("配送中心",), "运输途中": ("运输途中", "还在路上", "在路上"), "派送站": ("派送站", "派送站点"), "收货地址": ("收货地址",)}
_UNSUPPORTED_LOGISTICS, _UNSUPPORTED_SHIPPING = tuple("退款 退货 取消订单 签收 丢失 赔偿".split()), tuple("免费 包邮 固定收费 统一收费".split())
_UNSUPPORTED_POLICY = tuple("退款 全额 赔偿 邮费 配送费 免费 七天无理由 七天 七日 无理由 换货 不符合条件 无条件 都能 任意商品 包邮 收费 费用 金额 时效".split())
_SHIPPING_FEE, _SHIPPING_BASIS = tuple("邮费 运费 配送费 配送费用".split()), tuple("订单金额 收货地区 地区 活动规则 结算页 提交订单 实际运费 计算".split())
_EXACT_FEE, _NEGATION_PREFIX = re.compile(r"\d+(?:\.\d+)?(?:元|块|rmb)", re.IGNORECASE), r"(?:尚未|还没|并未|未|没有|没|不在|并非|不是)"
_ETA_UNKNOWN = re.compile(r"(?:无法|不能|暂无|未能|未提供|不知道|不确定).{0,6}(?:预计|预估|确定|提供)?.{0,6}(?:送达|到达|送到)(?:时间)?")
_ETA_INVENTION = re.compile(r"(?:(?:预计|预估|大概|约|可能).{0,12}(?:送达|到达|能送到|送到)|(?:\d+|一|两|三|四|五|六|七|八|九|十)(?:个)?(?:小时|分钟|天|日).{0,8}(?:送达|到达|能送到|送到)|(?:今天|明天|后天).{0,8}(?:送达|到达|能送到|送到))")
_CLEANUP_TABLES = (RequestObservation, ToolAuditLog, LowConfidenceQuestion, ConversationSummary, Message, Ticket)
ScoreResult = NamedTuple("ScoreResult", [("passed", bool), ("classification", str)])
EvalCase = NamedTuple("EvalCase", [("case_id", str), ("message", str), ("expected_tool", str), ("expected_outcome", str)])
EvalObservation = NamedTuple("EvalObservation", [("conversation_id", int), ("observed_tool", str | None), ("tool_succeeded", bool), ("answer", str), ("tool_result", str | None), ("terminal_event", str)])

def _norm(s: str) -> str:
    return "".join(s.casefold().split())
def _has(s: str, phrases: tuple[str, ...]) -> bool:
    return any(_norm(p) in s for p in phrases)
def _matches_have(payload: object, terms: tuple[str, ...]) -> bool:
    return isinstance(payload, dict) and isinstance(payload.get("matches"), list) and any(isinstance(it, dict) and any(_has(_norm(str(it.get(f, ""))), terms) for f in ("question", "answer", "category")) for it in payload["matches"])
def has_usable_upstream(settings: Settings) -> bool:
    return bool(key := settings.openai_api_key.get_secret_value().strip()) and not key.casefold().startswith(("replace-with", "placeholder"))
def load_cases(path: Path = CASES_PATH) -> list[EvalCase]:
    return [EvalCase(str(r["id"]), str(r["message"]), str(r["expected_tool"]), str(r["expected_outcome"])) for r in read_jsonl(path)]

def _logistics_grounded(ans: str, payload: object) -> bool:
    if not isinstance(payload, dict) or not all(isinstance(payload.get(k), str) and payload.get(k) for k in ("order_id", "status", "location")):
        return False
    oid, status, loc = payload["order_id"], payload["status"], payload["location"]
    bad = tuple(t for t in _UNSUPPORTED_LOGISTICS if t != "签收" or status != "delivered")
    s_terms, l_terms = _STATUS_PARAPHRASES.get(status, (status,)), _LOCATION_PARAPHRASES.get(loc, (loc,))
    if _has(ans, bad) or any(re.search(_NEGATION_PREFIX + r".{0,3}" + re.escape(t), ans) for t in s_terms) or _norm(oid) not in ans or not _has(ans, l_terms) or not _has(ans, s_terms):
        return False
    return (_norm(eta) in ans) if isinstance(eta := payload.get("eta"), str) else (_ETA_UNKNOWN.search(ans) is not None or _ETA_INVENTION.search(ans) is None)

def score_case(*, expected_tool: str, expected_outcome: str, observed_tool: str | None, answer: str, tool_result: str | None, terminal_event: str, tool_succeeded: bool) -> ScoreResult:
    if err := next((code for failed, code in ((terminal_event != "done", f"terminal_{terminal_event}"), (not tool_succeeded, "tool_not_succeeded"), (observed_tool != expected_tool, "wrong_tool"), (tool_result is None, "missing_tool_result")) if failed), None):
        return ScoreResult(False, err)
    try:
        payload = json.loads(tool_result)
    except (TypeError, ValueError):
        return ScoreResult(False, "invalid_tool_result")
    norm = _norm(answer)
    if expected_outcome == "postage_answer":
        ok = _matches_have(payload, _SHIPPING_FEE) and _has(norm, _SHIPPING_FEE) and _has(norm, _SHIPPING_BASIS) and not _has(norm, _UNSUPPORTED_SHIPPING) and _EXACT_FEE.search(norm) is None
        return ScoreResult(True, "postage_answer") if ok else ScoreResult(False, "unexpected_answer")
    if expected_outcome != "answer":
        return ScoreResult(False, "unknown_expected_outcome")
    grounded = (_logistics_grounded(norm, payload) if expected_tool == "query_logistics" else
                (_matches_have(payload, ("退货",)) and all(_has(norm, g) for g in (("符合条件", "条件"), ("退货", "申请退货"), ("售后页面", "页面说明", "具体规则"))) and not _has(norm, _UNSUPPORTED_POLICY))
                if expected_tool in _KNOWLEDGE_STEPS else False)
    return ScoreResult(True, "answer") if grounded else ScoreResult(False, "ungrounded_answer")

async def _observe_case(service: WorkflowChatService, session_factory, case: EvalCase, request: ChatRequest) -> EvalObservation:
    turn = await service.prepare_turn(request)
    succeeded, first_tool, parts, done_sources, terminal = [], None, [], [], "incomplete"
    async for ev in service.stream_turn(turn):
        if ev.name == "tool_status" and isinstance(name := ev.data.get("name"), str):
            first_tool = first_tool or name
            if ev.data.get("status") == "succeeded":
                succeeded.append(name)
        elif ev.name == "token" and isinstance(content := ev.data.get("content"), str):
            parts.append(content)
        elif ev.name in ("done", "error"):
            terminal = ev.name
            if ev.name == "done" and isinstance(sources := ev.data.get("sources"), list):
                done_sources = sources
    kb_hit = case.expected_tool in _KNOWLEDGE_STEPS and bool(done_sources)
    observed, tool_result = (case.expected_tool if (case.expected_tool in succeeded or kb_hit) else (succeeded[-1] if succeeded else first_tool)), None
    async with session_factory() as session:
        rows = await MessageRepository(session).list_ordered(turn.conversation_id)
        if observed in _KNOWLEDGE_STEPS:
            chunks = next((r.retrieved_chunks for r in reversed(rows) if r.role == "assistant" and isinstance(r.retrieved_chunks, list) and r.retrieved_chunks), None)
            tool_result = json.dumps({"matches": chunks}, ensure_ascii=False) if chunks else None
        elif observed is not None:
            audit = await session.scalar(select(ToolAuditLog).where(ToolAuditLog.conversation_id == turn.conversation_id, ToolAuditLog.tool_name == observed, ToolAuditLog.status == "成功").order_by(ToolAuditLog.id.desc()).limit(1))
            tool_result = audit.result_summary if (audit and audit.result_summary) else next((r.content for r in reversed(rows) if r.role == "tool"), None)
    return EvalObservation(turn.conversation_id, observed, bool(succeeded) or kb_hit, "".join(parts), tool_result, terminal)

async def _cleanup_case(session_factory, conversation_id: int) -> None:
    async with session_factory() as session, session.begin():
        if owner := await session.scalar(select(Conversation.user_id).where(Conversation.id == conversation_id)):
            await session.execute(delete(ShipmentEvent).where(ShipmentEvent.tracking_no.in_(select(Shipment.tracking_no).where(Shipment.user_id == owner))))
            await session.execute(delete(Shipment).where(Shipment.user_id == owner))
            await session.execute(delete(Order).where(Order.user_id == owner, Order.is_demo == 1))
        for table in _CLEANUP_TABLES:
            await session.execute(delete(table).where(table.conversation_id == conversation_id))
        await session.execute(delete(Conversation).where(Conversation.id == conversation_id))

async def run_cases(cases, settings: Settings, *, service: WorkflowChatService | None = None, session_factory=None) -> int:
    owned_engine, owns_service = None, service is None
    try:
        if service is None:
            owned_engine = create_async_engine_from_settings(settings)
            session_factory = create_session_factory(owned_engine)
            service = WorkflowChatService(settings=settings, model=create_chat_model(settings), session_factory=session_factory, rng=Random(7))
        if session_factory is None:
            raise ValueError("injected evaluation service requires its session factory")
        results: list[ScoreResult] = []
        for case in cases:
            obs, res = EvalObservation(0, None, False, "", None, "unavailable"), ScoreResult(False, "unavailable")
            try:
                obs = await _observe_case(service, session_factory, case, ChatRequest(user_id=uuid4(), message=case.message))
                res = score_case(expected_tool=case.expected_tool, expected_outcome=case.expected_outcome, observed_tool=obs.observed_tool, answer=obs.answer, tool_result=obs.tool_result, terminal_event=obs.terminal_event, tool_succeeded=obs.tool_succeeded)
            except Exception:
                pass
            finally:
                if obs.conversation_id:
                    try:
                        await _cleanup_case(session_factory, obs.conversation_id)
                    except Exception:
                        res = ScoreResult(False, "cleanup_failed")
            results.append(res)
            print(f"{case.case_id}: expected_tool={case.expected_tool} observed_tool={obs.observed_tool or 'none'} outcome={res.classification} terminal={obs.terminal_event} answer_chars={len(obs.answer)} pass={res.passed}")
    finally:
        if owns_service and service is not None:
            await service.close()
        if owned_engine is not None:
            await owned_engine.dispose()
    passed = sum(r.passed for r in results)
    print(f"summary: passed={passed}/{len(results)}")
    return 0 if passed == len(results) else 1

def main() -> int:
    try:
        settings = Settings()
        require(has_usable_upstream(settings), "unconfigured")
    except Exception:
        print("SKIPPED: configure a usable OpenAI-compatible upstream in .env")
        return 2
    try:
        return asyncio.run(run_cases(load_cases(), settings))
    except Exception:
        print("UNAVAILABLE: evaluation runner could not start")
        return 1
if __name__ == "__main__":
    raise SystemExit(main())

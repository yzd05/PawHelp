import asyncio
import os
from typing import Any, NamedTuple
from langchain_core.messages import AIMessage, HumanMessage
from app.chat import StreamingChatModel, text_from_chunk
from app.config import Settings, get_settings
from app.context import prepare_context
from app.extraction import AfterSalesExtractor
from app.llm import create_chat_model, create_fast_chat_model
from scripts._common import ROOT, emit_json as emit, read_jsonl

EVALS_DIR, PUBLIC_EXTRACTION_FIELDS = ROOT / "evals", ("order_id", "request_type", "expected_solution")
ChatScore = NamedTuple("ChatScore", [("passed", bool), ("required_any_matched", bool), ("forbidden_matched", bool)])
def score_chat_response(response: str, case: dict[str, Any], *, upstream_error: bool = False) -> ChatScore:
    norm = response.casefold()
    req_ok = not case["required_any"] or any(str(t).casefold() in norm for t in case["required_any"])
    forb_hit = any(str(t).casefold() in norm for t in case["forbidden"])
    return ChatScore(req_ok and not forb_hit and not upstream_error, req_ok, forb_hit)
def load_cases(filename: str) -> list[dict[str, Any]]:
    return read_jsonl(EVALS_DIR / filename)
async def _run_suite(filename: str, kind: str, runner, error_extra: dict) -> tuple[int, int]:
    cases, passed = load_cases(filename), 0
    for c in cases:
        try:
            payload = {"kind": kind, "id": c["id"], **(await runner(c))}
        except Exception:
            payload = {"kind": kind, "id": c["id"], "passed": False, **error_extra, "error": "evaluation_error"}
        emit(payload)
        passed += bool(payload["passed"])
    return passed, len(cases)
async def evaluate_extractions(extractor: AfterSalesExtractor) -> tuple[int, int]:
    n = len(PUBLIC_EXTRACTION_FIELDS)
    async def one(c):
        actual = (await extractor.extract(str(c["description"]))).model_dump(mode="json")
        ok = sum(actual[f] == c["expected"][f] for f in PUBLIC_EXTRACTION_FIELDS)
        return {"passed": ok == n, "correct_fields": ok, "total_fields": n, "field_score": f"{ok}/{n}"}
    return await _run_suite("after_sales_cases.jsonl", "after_sales", one, {"correct_fields": 0, "total_fields": n, "field_score": f"0/{n}"})
async def evaluate_chats(model: StreamingChatModel, settings: Settings) -> tuple[int, int]:
    async def one(c):
        prepared = prepare_context([(HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"]) for m in c["messages"]], shop_name=settings.shop_name, token_budget=settings.context_token_budget)
        parts, upstream_error = [], False
        try:
            async for chunk in model.astream(list(prepared.messages)):
                if text := text_from_chunk(chunk):
                    parts.append(text)
        except asyncio.CancelledError:
            raise
        except Exception:
            upstream_error = True
        s = score_chat_response("".join(parts), c, upstream_error=upstream_error)
        return {"passed": s.passed, "required_any_matched": s.required_any_matched, "forbidden_matched": s.forbidden_matched}
    return await _run_suite("chat_cases.jsonl", "chat", one, {})
async def main() -> int:
    os.chdir(ROOT)
    try:
        settings = get_settings()
    except Exception:
        print("SKIPPED: configure a usable upstream in .env")
        return 2
    ep, et = await evaluate_extractions(AfterSalesExtractor(create_fast_chat_model(settings), method=settings.structured_output_method))
    cp, ct = await evaluate_chats(create_chat_model(settings), settings)
    emit({"kind": "summary", "passed": ep + cp, "total": et + ct, "all_passed": ep + cp == et + ct})
    return 0 if ep + cp == et + ct else 1
if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

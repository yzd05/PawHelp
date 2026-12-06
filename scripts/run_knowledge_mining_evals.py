import asyncio
import json
from app.config import get_settings
from app.knowledge.mining import ConversationKnowledgeExtractor
from app.llm import create_chat_model
from app.repositories.knowledge_mining import Transcript
from scripts._common import ROOT, read_jsonl

CASES_PATH = ROOT / "evals" / "conversation_knowledge_cases.jsonl"

async def run() -> bool:
    cases, settings = read_jsonl(CASES_PATH), get_settings()
    cands = await ConversationKnowledgeExtractor(create_chat_model(settings), method=settings.structured_output_method).extract([Transcript(conversation_id=c["conversation_id"], messages=tuple(c["messages"])) for c in cases])
    all_passed = True
    for c in cases:
        actual = [x for x in cands if x.source_conversation_id == c["conversation_id"]]
        qt, at = "\n".join(x.question for x in actual), "\n".join(x.answer for x in actual)
        ok = (c.get("expected_min", 0) <= len(actual) <= c.get("expected_max", len(actual))
              and all(not req or any(t in txt for t in req) for req, txt in ((c.get("required_any", []), qt), (c.get("answer_required_any", []), at))))
        all_passed &= ok
        print(json.dumps({"id": c["id"], "passed": ok, "extracted": len(actual)}, ensure_ascii=False))
    print(json.dumps({"all_passed": all_passed}, ensure_ascii=False))
    return all_passed
if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(run()) else 1)

import asyncio
import json
import re
from sqlalchemy import select
from app.database.models import KnowledgeChunk
from app.knowledge.consistency import KnowledgeConsistencyChecker
from app.knowledge.query_understanding import IdentityQueryUnderstanding
from app.llm import create_chat_model
from scripts._common import ROOT, async_db, build_hybrid_search, cli, read_jsonl

CASES_PATH = ROOT / "evals" / "knowledge_consistency_cases.jsonl"
POSITIONAL = re.compile(r"(?i)entry \d|第\s*\d+\s*条|条目\s*\d")

def reason_is_usable(result, chunk_ids) -> bool:
    cited = {int(n) for n in re.findall(r"#(\d+)", result.reason)}
    return bool(re.search(r"[一-鿿]", result.reason)) and cited <= chunk_ids and not POSITIONAL.search(result.reason) and (result.verdict == "new" or result.chunk_id is not None)

async def run(repeats: int) -> bool:
    cases = read_jsonl(CASES_PATH)
    async with async_db() as (settings, factory):
        checker = KnowledgeConsistencyChecker(build_hybrid_search(factory, settings, IdentityQueryUnderstanding()), create_chat_model(settings), method=settings.structured_output_method)
        async with factory() as session:
            chunk_ids = set(await session.scalars(select(KnowledgeChunk.id)))
        wrong = unusable = 0
        for c in cases:
            for _ in range(repeats):
                res = await checker.check(c["question"], c["answer"])
                v_ok = res.verdict != "unavailable" and (res.verdict in ("duplicate", "conflict")) == (c["expect"] == "block")
                r_ok = reason_is_usable(res, chunk_ids)
                wrong, unusable = wrong + (not v_ok), unusable + (not r_ok)
                print(json.dumps({"id": c["id"], "expect": c["expect"], "verdict": res.verdict, "passed": v_ok and r_ok, "message": res.message}, ensure_ascii=False))
    print(json.dumps({"runs": len(cases) * repeats, "wrong_verdicts": wrong, "unusable_reasons": unusable, "all_passed": not wrong and not unusable}, ensure_ascii=False))
    return not wrong and not unusable

if __name__ == "__main__":
    _, args = cli(("--repeats", {"type": int, "default": 2, "help": "runs per case; the model is not deterministic"}))
    raise SystemExit(0 if asyncio.run(run(args.repeats)) else 1)

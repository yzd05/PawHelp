import asyncio
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import uuid
import httpx
from sqlalchemy.dialects.mysql import insert
from app.config import get_settings
from app.database.models import TopicClassification
from app.database.session import create_async_engine_from_settings, create_session_factory
from app.topics.data import digest, exclusive_run, redact, write_json
from app.topics.pool import TopicPool
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES, validate_labels
from scripts._common import cli, require

DEFAULT_TOPIC_SERVICE_URL = "http://127.0.0.1:8110"
def resolve_service_url(settings: object | None = None, explicit_url: str | None = None) -> str:
    return next((c.strip().rstrip("/") for c in (explicit_url, os.getenv("TOPIC_SERVICE_URL", ""), getattr(settings, "topic_service_url", None)) if isinstance(c, str) and c.strip()), DEFAULT_TOPIC_SERVICE_URL)

async def save_classified_batch(pool: TopicPool, batch_items: list[tuple[int, list[str]]]) -> None:
    if not batch_items:
        return
    if hasattr(pool, "save_batch"):
        await pool.save_batch(batch_items)
    elif hasattr(pool, "sessions"):
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        stmt = insert(TopicClassification).values([{"question_id": qid, "labels": validate_labels(lbls), "classified_at": now} for qid, lbls in batch_items])
        async with pool.sessions() as session, session.begin():
            await session.execute(stmt.on_duplicate_key_update(question_id=stmt.inserted.question_id))
    else:
        for qid, lbls in batch_items:
            await pool.save(qid, lbls)

async def classify(output: Path, *, force: bool, min_batch: int, limit: int, batch_size: int = 20, service_url: str | None = None) -> None:
    settings = get_settings()
    base_url, engine = resolve_service_url(settings, service_url), create_async_engine_from_settings(settings)
    try:
        pool = TopicPool(create_session_factory(engine))
        with exclusive_run(output / "batch.lock"):
            rows = await pool.questions(pending=True, limit=limit)
            run = {"run_id": uuid.uuid4().hex, "started_at": datetime.now(timezone.utc).isoformat(), "service_url": base_url, "status": "started", "pending": len(rows), "classified": [], "failed": [], "taxonomy_hash": TAXONOMY_HASH}
            path = output / f"classify-{run['run_id']}.json"
            def flush(status: str | None = None, **extra) -> None:
                run.update({**({"status": status} if status else {}), **extra})
                write_json(path, run)
            flush()
            if (waiting := len(rows) < min_batch and not force) or not rows:
                flush("waiting_for_batch" if waiting else "no_pending")
                print(f"waiting: eligible={len(rows)}, min_batch={min_batch}" if waiting else "no pending merged questions; unchanged results")
                return
            async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
                (health := await client.get(f"{base_url}/healthz")).raise_for_status()
                meta = health.json()
                require(meta.get("taxonomy_hash") == TAXONOMY_HASH, "classifier taxonomy mismatch")
                run["model_version"] = meta["model_version"]
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    texts = [redact(r["normalized_question"]) for r in batch]
                    (res := await client.post(f"{base_url}/classify", json={"texts": texts})).raise_for_status()
                    items = res.json()["items"]
                    require(len(items) == len(batch), "classifier response count mismatch")
                    records = []
                    for row, text, item in zip(batch, texts, items, strict=True):
                        labels, scores = validate_labels(item["labels"]), item["scores"]
                        require(item.get("model_version") == meta["model_version"] and item.get("taxonomy_hash") == TAXONOMY_HASH, "classifier model changed during batch")
                        require(set(scores) == set(TOPIC_NAMES) and all(isinstance(s, (int, float)) and math.isfinite(s) and 0 <= s <= 1 for s in scores.values()), "invalid classifier scores")
                        records.append({"question_id": row["id"], "input_hash": digest(text), "labels": labels, "scores": scores, "status": "write_pending"})
                    run["classified"].extend(records)
                    flush()
                    await save_classified_batch(pool, [(r["question_id"], r["labels"]) for r in records])
                    for rec in records:
                        rec["status"] = "saved"
                    flush()
                    print(f"classified={len(run['classified'])}/{len(rows)}", flush=True)
            flush("complete", finished_at=datetime.now(timezone.utc).isoformat())
    finally:
        await engine.dispose()

def main() -> None:
    p, a = cli(("--force", {"action": "store_true"}), ("--min-batch", {"type": int, "default": 10}), ("--limit", {"type": int, "default": 100}), ("--batch-size", {"type": int, "default": 20}), ("--service-url", {"type": str, "default": None}), ("--output", {"type": Path, "default": Path("data/topic-classifier/reports/batches")}))
    for bad, msg in ((not 1 <= a.min_batch <= a.limit <= 500, "1 <= min-batch <= limit <= 500 required"), (not 1 <= a.batch_size <= 40, "1 <= batch-size <= 40 required")):
        if bad:
            p.error(msg)
    asyncio.run(classify(a.output, force=a.force, min_batch=a.min_batch, limit=a.limit, batch_size=a.batch_size, service_url=a.service_url))
if __name__ == "__main__":
    main()

from collections import Counter
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.dialects.mysql import insert

from app.database.models import LowConfidenceQuestion, ReviewQueue, TopicClassification
from app.topics.data import redact
from app.topics.taxonomy import TOPIC_NAMES, validate_labels

def _gap_key(row: dict) -> int | str:
    return row["matched_review_id"] or f"pool-{row['id']}"

class TopicPool:
    def __init__(self, sessions):
        self.sessions = sessions

    async def questions(self, *, pending: bool = False, limit: int | None = None):
        stmt = select(
            LowConfidenceQuestion.id, LowConfidenceQuestion.raw_question, LowConfidenceQuestion.source, LowConfidenceQuestion.created_at, LowConfidenceQuestion.matched_review_id,
            ReviewQueue.normalized_question, ReviewQueue.occurrence_count, ReviewQueue.review_status, TopicClassification.labels, TopicClassification.classified_at,
        ).outerjoin(ReviewQueue, LowConfidenceQuestion.matched_review_id == ReviewQueue.id).outerjoin(
            TopicClassification, LowConfidenceQuestion.id == TopicClassification.question_id
        ).order_by(LowConfidenceQuestion.id.desc())
        if pending:
            stmt = stmt.where(TopicClassification.id.is_(None), ReviewQueue.id.is_not(None))
        if limit is not None:
            stmt = stmt.limit(limit)
        async with self.sessions() as session:
            return [dict(row) for row in (await session.execute(stmt)).mappings().all()]

    async def save(self, question_id: int, labels: list[str], *, reclassify: bool = False):
        stmt = insert(TopicClassification).values(question_id=question_id, labels=validate_labels(labels), classified_at=datetime.now(timezone.utc).replace(tzinfo=None))
        updates = {"labels": stmt.inserted.labels, "classified_at": stmt.inserted.classified_at} if reclassify else {"question_id": stmt.inserted.question_id}
        async with self.sessions() as session, session.begin():
            await session.execute(stmt.on_duplicate_key_update(**updates))

    async def distribution(self):
        rows = await self.questions()
        classified = [r for r in rows if r["labels"] is not None]
        counts, unique, samples, seen = Counter(), {k: set() for k in TOPIC_NAMES}, {k: [] for k in TOPIC_NAMES}, {k: set() for k in TOPIC_NAMES}
        for row in classified:
            key, text = _gap_key(row), redact(row["normalized_question"] or row["raw_question"])
            for label in validate_labels(row["labels"]):
                counts[label] += 1
                unique[label].add(key)
                if text not in seen[label] and len(samples[label]) < 3:
                    seen[label].add(text)
                    samples[label].append(text)
        timestamps = [r["classified_at"] for r in classified]
        return {
            "total": len(classified), "unclassified": len(rows) - len(classified), "unique_gaps_total": len({_gap_key(r) for r in classified}),
            "pending_merged": sum(r["labels"] is None and r["matched_review_id"] is not None for r in rows),
            "latest": max(timestamps).isoformat() + "Z" if timestamps else None, "hit_topics": len(counts),
            "topics": [{"label": k, "count": counts[k], "unique_gaps": len(unique[k]), "samples": samples[k]} for k in TOPIC_NAMES],
            "count_policy": "raw pool occurrences per label; sum may exceed total; unique_gaps uses matched review IDs",
        }

from collections.abc import Sequence
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.prompts import render_evidence_sufficiency_messages

class EvidenceDecision(BaseModel):
    useful: bool
    reason: str = Field(min_length=1, max_length=500)
    check_failed: bool = False

class JudgedDecision(EvidenceDecision):
    judge: Literal["llm", "jev"] = "llm"
    jev: dict | None = None

def evidence_payload(question: str, evidence: Sequence[dict[str, object]]) -> str:
    return json.dumps({"question": question, "evidence": list(evidence)}, ensure_ascii=False, separators=(",", ":"))

class EvidenceSufficiencyChecker:
    def __init__(self, model: Any, *, method: str) -> None:
        self._model, self._method = model, method
    async def check(self, question: str, evidence: Sequence[dict[str, object]]) -> EvidenceDecision:
        try:
            runnable = self._model.with_structured_output(EvidenceDecision, method=self._method)
            return EvidenceDecision.model_validate(await runnable.ainvoke(render_evidence_sufficiency_messages(evidence_payload(question, evidence))))
        except Exception:
            return EvidenceDecision(useful=False, reason="证据充分性检查不可用，按安全策略拒答", check_failed=True)

import asyncio
import json
from types import SimpleNamespace

from pydantic import ValidationError
import pytest

from app.knowledge.confidence import ConfidenceDecision
from app.knowledge.evidence import EvidenceDecision, EvidenceSufficiencyChecker
from app.knowledge.jev_evidence import INSTRUCTIONS_SHA256, JEV_QUESTION, JevEvidenceJudge, JevRoutedChecker, build_evidence_checker
from app.knowledge.pipeline import KnowledgeEvidencePipeline
from app.knowledge.search import KnowledgeMatch, RetrievalResult, RetrievalStrategy
from scripts.run_jev_evidence_evals import dataset_stamp, load_cases, summarize as summarize_evidence
from scripts.run_jev_intent_evals import JEV_QUESTION as INTENT_QUESTION, jev_choice, summarize as summarize_intent
from tests.fakes import fake_settings

EVIDENCE = [{"n": 1, "answer": "订单实付满 99 元包邮，未满收取 10 元运费。"}]


class FakeJev:
    def __init__(self, p_yes=0.5, *, model="jev-1.14.0", error=None, started=None, release=None):
        self.p_yes, self.model, self.error, self.calls, self.started, self.release = p_yes, model, error, [], started, release
    async def system_one(self, state, questions, *, model=None, timeout=None):
        self.calls.append((state, questions, model))
        if self.started:
            self.started.set()
        if self.release:
            await self.release.wait()
        if self.error:
            raise self.error
        return SimpleNamespace(model=self.model, nouls={JEV_QUESTION: SimpleNamespace(noul=self.p_yes)}, usage=SimpleNamespace(input_tokens=321))


class FakeLlm:
    def __init__(self, useful=True, *, started=None, release=None):
        self.useful, self.calls, self.started, self.release = useful, [], started, release
    async def check(self, question, evidence):
        self.calls.append(question)
        if self.started:
            self.started.set()
        if self.release:
            await self.release.wait()
        return EvidenceDecision(useful=self.useful, reason="大模型判定")


def _routed(tmp_path, jev, llm, *, mode="jev", **overrides):
    path = tmp_path / "jev.json"
    path.write_text(json.dumps({"purpose": "jev_evidence_sufficiency", "model": "jev-1.14.0", "instructions_sha256": INSTRUCTIONS_SHA256, "lower": 0.2, "upper": 0.8, "validation": {"passed": True}, **overrides}), encoding="utf-8")
    return JevRoutedChecker(llm, JevEvidenceJudge(jev, model="jev-1.14.0", timeout=1), mode=mode, calibration_path=path)


@pytest.mark.parametrize(("p_yes", "useful", "llm_called"), [(0.9, True, False), (0.1, False, False), (0.5, True, True)])
async def test_jev_mode_bounds_and_deferral(tmp_path, p_yes, useful, llm_called):
    jev, llm = FakeJev(p_yes), FakeLlm(useful=True)
    dec = await _routed(tmp_path, jev, llm).check("满多少包邮", EVIDENCE)
    assert dec.useful is useful and bool(llm.calls) is llm_called and dec.judge == ("llm" if llm_called else "jev")
    assert dec.jev["p_yes"] == p_yes and dec.jev["input_tokens"] == 321
    if p_yes == 0.1:
        assert dec.reason == "Jev 判定证据不足以回答（P=0.10）"
    state, questions, model = jev.calls[0]
    assert json.loads(state) == {"question": "满多少包邮", "evidence": EVIDENCE} and questions[JEV_QUESTION]["type"] == "noul" and model == "jev-1.14.0"


@pytest.mark.parametrize("error", [RuntimeError("boom"), asyncio.TimeoutError()])
async def test_jev_errors_and_calibration_mismatches_defer_to_llm(tmp_path, error):
    llm = FakeLlm(useful=False)
    dec = await _routed(tmp_path, FakeJev(error=error), llm).check("满多少包邮", EVIDENCE)
    assert llm.calls and dec.judge == "llm" and dec.useful is False and dec.jev["error"] == type(error).__name__
    for overrides, served in (({"model": "jev-1.13.0"}, "jev-1.14.0"), ({}, "jev-1.15.0"), ({"instructions_sha256": "stale"}, "jev-1.14.0"), ({"validation": {"passed": False}}, "jev-1.14.0")):
        fb = FakeLlm(useful=True)
        d = await _routed(tmp_path, FakeJev(0.01, model=served), fb, **overrides).check("q", EVIDENCE)
        assert fb.calls and d.judge == "llm" and d.useful is True and d.jev["calibration"]


async def test_shadow_concurrency_zero_latency_cancel_builder_and_pipeline(tmp_path, caplog):
    jev_s, llm_s = asyncio.Event(), asyncio.Event()
    dec = await asyncio.wait_for(_routed(tmp_path, FakeJev(0.01, started=jev_s, release=llm_s), FakeLlm(useful=True, started=llm_s, release=jev_s), mode="shadow").check("q", EVIDENCE), 2)
    assert dec.useful is True and dec.judge == "llm" and dec.reason == "大模型判定" and dec.jev["p_yes"] == 0.01
    fast = await asyncio.wait_for(_routed(tmp_path, FakeJev(0.9, release=asyncio.Event()), FakeLlm(useful=False), mode="shadow").check("q", EVIDENCE), 1)
    assert fast.useful is False and fast.jev == {"error": "SlowerThanLlm"}

    assert type(build_evidence_checker(fake_settings(), model=object())) is EvidenceSufficiencyChecker
    for mode in ("jev", "shadow"):
        with pytest.raises(ValidationError, match="TYPESAFE_API_KEY"):
            fake_settings(evidence_judge=mode)

    chunk = SimpleNamespace(id=7, category="policy", section_path="运费", questions="包邮", answer=EVIDENCE[0]["answer"])
    result = RetrievalResult((KnowledgeMatch(chunk, 0.9),), None, RetrievalStrategy.HYBRID_RERANK, True)
    pipeline = KnowledgeEvidencePipeline(SimpleNamespace(retrieve=lambda q, **_: asyncio.sleep(0, result)), SimpleNamespace(check=lambda ev, **_: ConfidenceDecision(True, True, {}, 0.17, "已校准证据评分")), _routed(tmp_path, FakeJev(0.05), FakeLlm()), SimpleNamespace(split=lambda q: asyncio.sleep(0, [q])), top_k=5)
    with caplog.at_level("INFO", logger="app.knowledge.jev_evidence"):
        ret = await pipeline.retrieve("满多少包邮")
    assert ret.result.confident is False and ret.confidence["reason"] == "Jev 判定证据不足以回答（P=0.05）" and "judge=jev" in caplog.text and '"p_yes": 0.05' in caplog.text


async def test_offline_jev_evidence_and_intent_eval_summaries():
    def ev_case(cid, ans, served, llm):
        return {"case_id": cid, "query": "q", "strategy": "hybrid_rerank", "generation_status": "completed", "citations": EVIDENCE, "expected_answerable": ans, "evidence_confidence": {"relevance_accepted": served, "complete": llm}}
    report = {"run": {"cases_sha256": "x", "generated_at": "t"}, "cases": [ev_case("A1", True, True, True), ev_case("A2", True, True, True), ev_case("D1", False, True, False), ev_case("D2", False, False, None), ev_case("A5", True, True, False), ev_case("D5", False, True, False), ev_case("A10", True, True, True), {"case_id": "A3", "strategy": "dense"}]}
    cases = load_cases(report)
    for c, p in zip(cases, [0.9, 0.6, 0.3, 0.7, 0.95, 0.02, 0.65]):
        c.update(p_yes=p, model="jev-1.14.0", latency_ms=100, input_tokens=10)
    ev_sum = summarize_evidence(cases, model="jev-1.14.0", dataset=dataset_stamp(cases, report))
    gate = ev_sum["validation"]["served_gate"]
    assert [c["case_id"] for c in cases if c["validation"]] == ["A5", "D5", "A10"]
    assert ev_sum["upper"] == pytest.approx(0.7, abs=1e-5) and ev_sum["lower"] == pytest.approx(0.6, abs=1e-5)
    assert (gate["llm_false_refusals"], gate["policy_false_refusals"], gate["llm_false_accepts"], gate["policy_false_accepts"]) == (1, 0, 0, 0)
    assert gate["jev_coverage"] == pytest.approx(2 / 3) and ev_sum["validation"]["passed"] is True

    class FakeChoiceJev:
        async def system_one(self, state, questions, *, model=None, timeout=None):
            assert json.loads(state) == {"customer_message": "转人工"} and questions[INTENT_QUESTION]["type"] == "choice"
            return SimpleNamespace(model="jev-1.14.0", choices={INTENT_QUESTION: SimpleNamespace(choice="human_agent", probabilities={"human_agent": 0.9, "complaint": 0.1})}, usage=SimpleNamespace(input_tokens=50))
    choice = await jev_choice(FakeChoiceJev(), "转人工", model="jev-1.14.0", timeout=1)
    assert choice["top"] == "人工" and choice["probabilities"] == {"人工": 0.9, "投诉": 0.1}

    def int_case(cid, split, intents, llm, jp):
        probs = {i: jp.get(i, 0.0) for i in ("物流", "售后", "其他")}
        return {"id": cid, "split": split, "intents": intents, "llm": [{"intent": i, "confidence": c, "mismatches": [] if i in intents else ["intent"]} for i, c in llm], "jev": {"top": max(probs, key=probs.get), "probabilities": probs, "latency_ms": 5}}
    i_sum = summarize_intent([int_case("a", "train", ["物流"], [("物流", 0.9)], {"物流": 0.8}), int_case("b", "train", ["售后"], [("物流", 0.9)], {"物流": 0.2, "售后": 0.7}), int_case("c", "train", ["其他"], [("其他", 0.3)], {"其他": 0.9}), int_case("d", "validation", ["物流"], [("物流", 0.9)], {"物流": 0.85}), int_case("e", "validation", ["售后"], [("物流", 0.95)], {"物流": 0.1, "售后": 0.8})], model="llm", jev_model="jev-1.14.0", runs_per_case=1)
    rules = i_sum["validation"]["rules"]
    assert rules["current"] == {"score": "confidence", "threshold": 0.55, "served_wrong": 1, "clarified_clear": 0}
    assert rules["jev_tuned"]["threshold"] == 0.8 and (rules["jev_tuned"]["served_wrong"], rules["jev_tuned"]["clarified_clear"]) == (0, 1)
    assert i_sum["validation"]["auc"]["jev_p"]["auc"] == 1.0 and i_sum["validation"]["auc"]["confidence"]["auc"] == 0.0 and i_sum["passed"] is False

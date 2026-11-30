"""Hosted retrieval backend: same interface as local BGE, separate calibration fingerprint."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.knowledge.confidence import scoring_fingerprint
from app.knowledge.embedding import VECTOR_DIMENSION, BgeM3Embedder
from app.knowledge.model_backends import (
    ApiBgeM3Embedder,
    ApiBgeReranker,
    RetrievalApiError,
    _ApiClient,
    build_embedder,
    build_reranker,
)
from app.knowledge.reranking import BgeReranker

ROOT = Path(__file__).resolve().parents[1]
LOCAL_FINGERPRINT = "65179ae03f93fa096dec247d7d97308e717e133e5e9fa562946a34ce7fa47580"


def _client(handler, **kwargs) -> _ApiClient:
    return _ApiClient("https://api.example/v1", "test-key", timeout=5,
                      transport=httpx.MockTransport(handler), sleep=lambda _: None, **kwargs)


def test_embedder_batches_keeps_order_and_normalizes() -> None:
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer test-key"
        batch = json.loads(request.content)["input"]
        seen.append(batch)
        data = [{"index": i, "embedding": [3.0, 4.0] + [0.0] * (VECTOR_DIMENSION - 2)} for i in range(len(batch))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    vectors = ApiBgeM3Embedder("BAAI/bge-m3", _client(handler), batch_size=2).embed(["a", "b", "c"])
    assert seen == [["a", "b"], ["c"]]
    assert len(vectors) == 3
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])
    assert math.isclose(sum(v * v for v in vectors[2]), 1.0)


def test_embedder_rejects_wrong_dimension() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    with pytest.raises(RetrievalApiError):
        ApiBgeM3Embedder("BAAI/bge-m3", _client(handler)).embed(["a"])


def test_reranker_scores_every_unique_chunk_and_sorts() -> None:
    chunks = [SimpleNamespace(id=i, category="售后", section_path=f"s{i}", questions=f"q{i}", answer=f"a{i}")
              for i in (1, 2, 3)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "BAAI/bge-reranker-v2-m3" and len(body["documents"]) == 3
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2},
            {"index": 1, "relevance_score": 0.5},
        ]})

    ranked = ApiBgeReranker("BAAI/bge-reranker-v2-m3", _client(handler)).rerank(
        "问题", [*chunks, chunks[0]], limit=2)
    assert [(item.chunk.id, item.score) for item in ranked] == [(3, 0.9), (2, 0.5)]


def test_reranker_logit_mode_applies_sigmoid_and_missing_scores_fail() -> None:
    chunk = SimpleNamespace(id=1, category="c", section_path="s", questions="q", answer="a")

    def logits(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.0}]})

    ranked = ApiBgeReranker("m", _client(logits), scores_are_logits=True).rerank("q", [chunk], limit=1)
    assert ranked[0].score == pytest.approx(0.5)

    def partial(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    with pytest.raises(RetrievalApiError):
        ApiBgeReranker("m", _client(partial)).rerank("q", [chunk], limit=1)


def test_client_retries_transient_errors_but_not_auth_failures() -> None:
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429) if calls["n"] < 3 else httpx.Response(200, json={"ok": True})

    assert _client(flaky).post("/x", {}) == {"ok": True} and calls["n"] == 3

    def denied(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401)

    calls["n"] = 0
    with pytest.raises(RetrievalApiError):
        _client(denied).post("/x", {})
    assert calls["n"] == 1


def _settings(**overrides) -> Settings:
    return Settings(_env_file=ROOT / ".env.example", **overrides)


def test_backend_selection_and_key_requirement() -> None:
    local = _settings()
    assert isinstance(build_embedder(local), BgeM3Embedder)
    assert isinstance(build_reranker(local), BgeReranker)

    hosted = _settings(retrieval_backend="api", retrieval_api_key="k")
    assert isinstance(build_embedder(hosted), ApiBgeM3Embedder)
    assert isinstance(build_reranker(hosted), ApiBgeReranker)

    with pytest.raises(ValidationError):
        _settings(retrieval_backend="api")


def test_local_fingerprint_unchanged_and_hosted_backend_needs_its_own_calibration() -> None:
    knowledge = ROOT / "knowledge"
    assert scoring_fingerprint(knowledge, _settings()) == LOCAL_FINGERPRINT
    hosted = scoring_fingerprint(knowledge, _settings(retrieval_backend="api", retrieval_api_key="k"))
    other_host = scoring_fingerprint(knowledge, _settings(
        retrieval_backend="api", retrieval_api_key="k", retrieval_api_base_url="https://other.example/v1"))
    assert len({LOCAL_FINGERPRINT, hosted, other_host}) == 3


def test_hosted_api_calibration_artifact_is_verified_and_auto_selected() -> None:
    from app.evaluation.dashboard import calibration_report
    from app.knowledge.confidence import EvidenceGate

    hosted = _settings(retrieval_backend="api", retrieval_api_key="k")
    assert hosted.evidence_calibration_path == "config/evidence-calibration.api.json"
    gate = EvidenceGate(hosted, ROOT / "knowledge")
    decision = gate.check([], legacy_confident=False)
    assert decision.calibrated is True
    assert decision.threshold == 0.221

    report = calibration_report(hosted, ROOT)
    assert report["available"] is True, report["message"]
    assert report["active"] is True
    assert report["validation_passed"] is True
    assert report["training_size"] == 72
    assert report["validation_size"] == 24


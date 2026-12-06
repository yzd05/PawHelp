import asyncio
from datetime import date
import hashlib
import json
from pathlib import Path
import statistics
from app.config import get_settings
from app.knowledge.jev_evidence import INSTRUCTIONS_SHA256, JevEvidenceJudge
from scripts._common import ROOT, cli, read_json, require, write_json

REPORT, OUT_DIR, CALIBRATION = ROOT / "reports" / "retrieval-evaluation.json", ROOT / "reports" / "jev-evidence", ROOT / "config" / "jev-evidence-calibration.json"
PRICE_PER_MILLION, MIN_COVERAGE, EPSILON = 0.042, 0.5, 1e-6
def jev_cost_stats(latencies: list[int | float], tokens: int) -> tuple[dict, float]:
    lat = sorted(latencies)
    return ({"p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95)]} if lat else {}), round(tokens * PRICE_PER_MILLION / 1e6, 4)
def jev_footer(lat: dict, tokens: int, cost: float, errs: list, prefix: str = "") -> str:
    return f"{prefix}延迟 P50 {lat.get('p50')} ms，P95 {lat.get('p95')} ms；输入 {tokens} token，约 ${cost}。调用失败：{errs or '无'}。"
def open_jev_client(settings):
    from typesafe_sdk import AsyncTypeSafeClient
    require(settings.typesafe_api_key, "需要在 .env 设置 TYPESAFE_API_KEY", SystemExit)
    return AsyncTypeSafeClient(api_key=settings.typesafe_api_key.get_secret_value(), model=settings.jev_model, timeout=settings.jev_timeout_seconds)
def single_jev_model(models: set[str]) -> str:
    require(len(models) == 1, f"Jev 返回的模型版本不唯一：{models or '全部调用失败'}", SystemExit)
    return next(iter(models))
def save_jev_report(out_dir: Path, prefix: str, summary: dict, cases: list[dict], md: str) -> None:
    stem = out_dir / f"{prefix}-{date.today():%Y%m%d}"
    write_json(stem.with_suffix(".json"), {"summary": summary, "cases": cases})
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
def load_cases(report: dict) -> list[dict]:
    return [{"case_id": c["case_id"], "query": c["query"], "evidence": c["citations"], "label": bool(c["expected_answerable"]),
             "served": (served := bool((conf := c.get("evidence_confidence") or {}).get("relevance_accepted"))),
             "llm": conf.get("complete") if served else None, "validation": c["case_id"][-1] in "05"}
            for c in report["cases"] if c["strategy"] == "hybrid_rerank" and c["generation_status"] != "failed"]
def choose_bounds(train: list[dict]) -> tuple[float, float]:
    neg, pos = [c["p_yes"] for c in train if not c["label"]], [c["p_yes"] for c in train if c["label"]]
    require(neg and pos, "训练集缺少可答题或库外题的 Jev 分数，无法选阈值", SystemExit)
    upper, lower = min(max(neg) + EPSILON, 1.0), max(min(pos) - EPSILON, 0.0)
    return min(lower, upper - EPSILON), upper
def policy(case: dict, bounds: tuple[float, float]) -> tuple[bool | None, str]:
    lower, upper = bounds
    return (True, "jev") if case["p_yes"] >= upper else (False, "jev") if case["p_yes"] <= lower else (case["llm"], "llm")
def dataset_stamp(cases: list[dict], report: dict) -> dict:
    return {"cases_sha256": report["run"]["cases_sha256"], "report_generated_at": report["run"]["generated_at"],
            "evidence_sha256": hashlib.sha256(json.dumps([[c["case_id"], c["evidence"]] for c in cases], ensure_ascii=False).encode()).hexdigest()}

def gate_metrics(cases: list[dict], bounds: tuple[float, float]) -> dict:
    served = [c for c in cases if c["served"]]
    decided = [(c, *policy(c, bounds)) for c in served]
    return {"cases": len(served), "positives": sum(c["label"] for c in served), "negatives": sum(not c["label"] for c in served),
            "llm_false_refusals": sum(c["label"] and c["llm"] is False for c in served), "llm_false_accepts": sum(not c["label"] and c["llm"] is True for c in served),
            "policy_false_refusals": sum(c["label"] and d is False for c, d, _ in decided), "policy_false_accepts": sum(not c["label"] and d is True for c, d, _ in decided),
            "jev_coverage": sum(by == "jev" for *_, by in decided) / max(len(served), 1)}

def probability_metrics(cases: list[dict]) -> dict:
    pairs = [(c["p_yes"], c["label"]) for c in cases]
    pos, neg = [p for p, y in pairs if y], [p for p, y in pairs if not y]
    bins = [{"bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}", "n": len(m), "mean_p": round(statistics.fmean(x[0] for x in m), 3), "answerable_rate": round(statistics.fmean(x[1] for x in m), 3)}
            for i in range(10) if (m := [(p, y) for p, y in pairs if i / 10 <= p < (i + 1) / 10 or (i == 9 and p == 1)])]
    return {"cases": len(cases), "positives": len(pos), "negatives": len(neg), "accuracy_at_0_5": sum((p >= 0.5) == y for p, y in pairs) / max(len(pairs), 1),
            "brier": statistics.fmean((p - y) ** 2 for p, y in pairs), "auc": sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(len(pos) * len(neg), 1), "reliability": bins}

def summarize(cases: list[dict], *, model: str, dataset: dict) -> dict:
    scored = [c for c in cases if "p_yes" in c]
    train, val = [c for c in scored if not c["validation"]], [c for c in scored if c["validation"]]
    bounds = choose_bounds(train)
    gate = gate_metrics(val, bounds)
    passed = gate["policy_false_accepts"] <= gate["llm_false_accepts"] and gate["policy_false_refusals"] <= gate["llm_false_refusals"] and gate["jev_coverage"] >= MIN_COVERAGE
    tokens = sum(c.get("input_tokens") or 0 for c in scored)
    lat_ms, cost = jev_cost_stats([c["latency_ms"] for c in scored], tokens)
    return {"purpose": "jev_evidence_sufficiency", "model": model, "instructions_sha256": INSTRUCTIONS_SHA256, "dataset": dataset, "lower": bounds[0], "upper": bounds[1],
            "errors": sorted(c["case_id"] for c in cases if "p_yes" not in c), "train": {"probability": probability_metrics(train), "served_gate": gate_metrics(train, bounds)},
            "validation": {"probability": probability_metrics(val), "served_gate": gate, "passed": passed, "rule": f"served validation: false accepts and false refusals <= LLM, Jev coverage >= {MIN_COVERAGE}"},
            "all_cases": probability_metrics(scored), "latency_ms": lat_ms, "input_tokens": tokens, "estimated_cost_usd": cost}

def markdown(s: dict) -> str:
    v, t = s["validation"], s["train"]
    return "\n".join([
        f"# Jev 证据充分性评测（{s['model']}）", "", f"阈值（只用训练集选）：P ≤ {s['lower']:.4f} 直接拒答，P ≥ {s['upper']:.4f} 直接放行，中间交给大模型。", "",
        "| 集合 | 题数 | 可答/库外 | 准确率@0.5 | Brier | AUC |", "|---|---:|---:|---:|---:|---:|",
        *(f"| {n} | {p['cases']} | {p['positives']}/{p['negatives']} | {p['accuracy_at_0_5']:.3f} | {p['brier']:.3f} | {p['auc']:.3f} |" for n, p in (("训练", t["probability"]), ("验证", v["probability"]), ("全部", s["all_cases"]))),
        "", "线上路径（相关性粗筛通过的题）：", "", "| 集合 | 题数 | 误拒 大模型→Jev 模式 | 误放 大模型→Jev 模式 | Jev 直接决定 |", "|---|---:|---:|---:|---:|",
        *(f"| {n} | {g['cases']} | {g['llm_false_refusals']} → {g['policy_false_refusals']} | {g['llm_false_accepts']} → {g['policy_false_accepts']} | {g['jev_coverage']:.1%} |" for n, g in (("训练", t["served_gate"]), ("验证", v["served_gate"]))),
        "", f"上线门槛：{v['rule']}。结果：{'通过' if v['passed'] else '未通过'}。", "", "可靠性（全部题）：", "", "| P 区间 | 题数 | 平均 P | 实际可答比例 |", "|---|---:|---:|---:|",
        *(f"| {b['bin']} | {b['n']} | {b['mean_p']} | {b['answerable_rate']} |" for b in s["all_cases"]["reliability"]), "", jev_footer(s["latency_ms"], s["input_tokens"], s["estimated_cost_usd"], s["errors"]),
    ]) + "\n"

async def score(cases: list[dict], judge: JevEvidenceJudge, concurrency: int) -> None:
    sem = asyncio.Semaphore(concurrency)
    async def one(c):
        async with sem:
            c.update(await judge.judge(c["query"], c["evidence"]))
    await asyncio.gather(*(one(c) for c in cases))

async def main() -> int:
    _, args = cli(("--limit", {"type": int, "help": "score only the first N cases (smoke run)"}), ("--concurrency", {"type": int, "default": 8}), ("--from-results", {"type": Path, "help": "re-summarize a saved run instead of calling Jev"}), ("--publish", {"action": "store_true", "help": "write the calibration file when the gate passes"}))
    settings = get_settings()
    if args.from_results:
        cases, dataset = (saved := read_json(args.from_results))["cases"], saved["summary"]["dataset"]
    else:
        report = read_json(REPORT)
        cases, dataset = (loaded := load_cases(report)[:args.limit]), dataset_stamp(loaded, report)
        async with open_jev_client(settings) as client:
            await score(cases, JevEvidenceJudge(client, model=settings.jev_model, timeout=settings.jev_timeout_seconds), args.concurrency)
    if args.limit:
        for c in cases:
            print(c["case_id"], c["label"], {k: c.get(k) for k in ("p_yes", "model", "latency_ms", "input_tokens", "error")})
        return 0
    summary = summarize(cases, model=single_jev_model({c["model"] for c in cases if "model" in c}), dataset=dataset)
    save_jev_report(OUT_DIR, "jev-evidence", summary, cases, markdown(summary))
    if args.publish and summary["validation"]["passed"]:
        write_json(CALIBRATION, summary, trailing_newline=True)
        print(f"已发布 {CALIBRATION.relative_to(ROOT)}")
    return 0 if summary["validation"]["passed"] else 1
if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

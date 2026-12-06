import asyncio
import hashlib
import json
from pathlib import Path
import time
from app.config import get_settings
from app.llm import create_chat_model
from app.workflow.understanding import INTENT_REVIEW_THRESHOLD, ResolvedQuestion, classify_intent, plan_route
from scripts._common import ROOT, cli, read_json, read_jsonl
from scripts.run_intent_evals import mismatches
from scripts.run_jev_evidence_evals import jev_cost_stats, jev_footer, open_jev_client, probability_metrics, save_jev_report, single_jev_model

CASES, OUT_DIR, JEV_QUESTION = ROOT / "evals" / "intent_jev_cases.jsonl", ROOT / "reports" / "jev-intent", "intent"
JEV_INTENTS = {
    "logistics": ("物流", "Where a parcel is or how its delivery is progressing, or general carrier and delivery-time questions."),
    "order": ("订单", "Placing, checking, changing or cancelling an order, or an order's payment status."),
    "product_or_rules": ("商品咨询", "Questions about products or the shop's rules and services: specs, price, usage, cleaning, safety, fault codes, recycling, invoices, points, coupons, accounts, service hours or contacts."),
    "refund_return": ("退款退货", "Asking for a refund or a return, the return and refund policy, or the progress of a refund."),
    "after_sales": ("售后", "Repair, exchange, damaged or faulty goods, missing parts, warranty, or where a returned or repaired item sent back now is."),
    "complaint": ("投诉", "Explicitly complaining about or expressing dissatisfaction with the shop or its service."),
    "human_agent": ("人工", "Explicitly asking for a human agent, a support ticket, or a person to follow up; this takes precedence over a complaint."),
    "conversation_recall": ("会话回顾", "Asking what was said, asked or found earlier in this same conversation, without asking for fresh data."),
    "small_talk": ("闲聊", "Greetings, thanks, acknowledgements or other social talk that a fixed reply can answer."),
    "other": ("其他", "Unrelated to the shop's business, or too vague to tell what the customer wants."),
}
JEV_INSTRUCTIONS = "A customer of an online pet-supplies shop sent this single message, with no earlier conversation. Which intent best describes what the customer wants the shop to do now?"
INSTRUCTIONS_SHA256 = hashlib.sha256(json.dumps([JEV_INSTRUCTIONS, JEV_INTENTS], ensure_ascii=False).encode()).hexdigest()
def load_cases(path: Path = CASES) -> list[dict]:
    return read_jsonl(path)
def outcome(case: dict, intent: str, flagged: bool) -> str:
    return ("ok" if "其他" in case["intents"] else "clarified_clear") if flagged else ("ok" if intent in case["intents"] else "served_wrong")
def errors(runs: list[dict], score: str, threshold: float) -> dict:
    res = [outcome(r["case"], r["intent"], r["intent"] == "其他" or r[score] < threshold) for r in runs]
    return {"served_wrong": res.count("served_wrong"), "clarified_clear": res.count("clarified_clear")}
def choose_threshold(runs: list[dict], score: str) -> float:
    return min(sorted({0.0, 1.000001, *(r[score] for r in runs)}), key=lambda t: (sum((e := errors(runs, score, t)).values()), e["served_wrong"], t))
def signal_auc(runs: list[dict], score: str) -> dict:
    m = probability_metrics([{"p_yes": r[score], "label": r["intent"] in r["case"]["intents"]} for r in runs if r["intent"] != "其他"])
    return {"runs": m["cases"], "wrong": m["negatives"], "auc": m["auc"] if m["negatives"] else None}

def summarize(cases: list[dict], *, model: str, jev_model: str, runs_per_case: int) -> dict:
    scored = [c for c in cases if "jev" in c and "probabilities" in c["jev"] and c["llm"]]
    runs = [{**r, "case": c, "jev_p": c["jev"]["probabilities"].get(r["intent"], 0.0)} for c in scored for r in c["llm"] if "intent" in r]
    train = [r for r in runs if r["case"]["split"] == "train"]
    rules = {"current": ("confidence", INTENT_REVIEW_THRESHOLD), "llm_tuned": ("confidence", choose_threshold(train, "confidence")), "jev_tuned": ("jev_p", choose_threshold(train, "jev_p"))}
    split = {}
    for name in ("train", "validation"):
        part, pc = [r for r in runs if r["case"]["split"] == name], [c for c in scored if c["split"] == name]
        split[name] = {"runs": len(part), "llm_intent_accuracy": sum(r["intent"] in r["case"]["intents"] for r in part) / max(len(part), 1),
                       "llm_all_fields": sum(not r["mismatches"] for r in part) / max(len(part), 1), "auc": {"confidence": signal_auc(part, "confidence"), "jev_p": signal_auc(part, "jev_p")},
                       "rules": {rn: {"score": s, "threshold": t, **errors(part, s, t)} for rn, (s, t) in rules.items()}, "jev_top1_accuracy": sum(c["jev"]["top"] in c["intents"] for c in pc) / max(len(pc), 1)}
    v = split["validation"]
    j_auc, l_auc = v["auc"]["jev_p"]["auc"], v["auc"]["confidence"]["auc"]
    passed = v["rules"]["jev_tuned"]["served_wrong"] <= v["rules"]["current"]["served_wrong"] and v["rules"]["jev_tuned"]["clarified_clear"] <= v["rules"]["current"]["clarified_clear"] and j_auc is not None and l_auc is not None and j_auc > l_auc
    tokens = sum(c["jev"].get("input_tokens") or 0 for c in scored)
    lat_ms, cost = jev_cost_stats([c["jev"]["latency_ms"] for c in scored], tokens)
    return {"purpose": "jev_intent_review", "model": model, "jev_model": jev_model, "instructions_sha256": INSTRUCTIONS_SHA256, "cases_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
            "runs_per_case": runs_per_case, "errors": sorted(c["id"] for c in cases if c not in scored), "train": split["train"], "validation": v, "passed": passed,
            "rule": f"validation: Jev rule serves no more wrong intents and asks no more clear questions to clarify than the current {INTENT_REVIEW_THRESHOLD} rule, and its AUC is higher than the LLM confidence's",
            "jev_latency_ms": lat_ms, "jev_input_tokens": tokens, "jev_estimated_cost_usd": cost}

def markdown(s: dict) -> str:
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"
    return "\n".join([
        f"# Jev 意图复核评测（大模型 {s['model']}，Jev {s['jev_model']}）", "", f"每题大模型调用 {s['runs_per_case']} 次，Jev 1 次。阈值只用训练集选。", "",
        "| 集合 | 次数 | 大模型意图准确率 | 大模型全字段通过 | Jev top-1 准确率 | AUC 大模型自报 | AUC Jev | 可被复核的错判 |", "|---|---:|---:|---:|---:|---:|---:|---:|",
        *(f"| {lbl} | {p['runs']} | {p['llm_intent_accuracy']:.3f} | {p['llm_all_fields']:.3f} | {p['jev_top1_accuracy']:.3f} | {fmt(p['auc']['confidence']['auc'])} | {fmt(p['auc']['jev_p']['auc'])} | {p['auc']['confidence']['wrong']} |" for n, lbl in (("train", "训练"), ("validation", "验证")) if (p := s[n])),
        "", "复核规则（意图为“其他”或分数低于阈值就请用户澄清）：", "", "| 规则 | 分数 | 阈值 | 训练 错答/多问 | 验证 错答/多问 |", "|---|---|---:|---:|---:|",
        *(f"| {lbl} | {t['score']} | {t['threshold']:.3f} | {t['served_wrong']}/{t['clarified_clear']} | {v['served_wrong']}/{v['clarified_clear']} |" for rn, lbl in (("current", "现行"), ("llm_tuned", "大模型自报重选阈值"), ("jev_tuned", "Jev")) if (t := s["train"]["rules"][rn]) and (v := s["validation"]["rules"][rn])),
        "", "错答=没有澄清就按错误意图处理；多问=用户意图清楚却被要求澄清。", "", f"门槛：{s['rule']}。结果：{'通过' if s['passed'] else '未通过'}。", "", jev_footer(s["jev_latency_ms"], s["jev_input_tokens"], s["jev_estimated_cost_usd"], s["errors"], "Jev "),
    ]) + "\n"

async def jev_choice(client, question: str, *, model: str, timeout: float) -> dict:
    started = time.perf_counter()
    try:
        res = await asyncio.wait_for(client.system_one(json.dumps({"customer_message": question}, ensure_ascii=False), {JEV_QUESTION: {"type": "choice", "instructions": JEV_INSTRUCTIONS, "criteria": {k: text for k, (_, text) in JEV_INTENTS.items()}}}, model=model, timeout=timeout), timeout + 1)
        ans = res.choices[JEV_QUESTION]
        return {"top": JEV_INTENTS[ans.choice][0], "model": res.model, "probabilities": {JEV_INTENTS[k][0]: p for k, p in ans.probabilities.items()}, "latency_ms": round((time.perf_counter() - started) * 1000), "input_tokens": getattr(res.usage, "input_tokens", None)}
    except Exception as err:
        return {"error": type(err).__name__, "latency_ms": round((time.perf_counter() - started) * 1000)}

async def llm_runs(model, method: str, case: dict, runs: int, gate: asyncio.Semaphore) -> list[dict]:
    results = []
    for _ in range(runs):
        async with gate:
            try:
                d = await classify_intent(model, method, case["question"], [])
            except Exception as err:
                results.append({"error": type(err).__name__})
                continue
        results.append({"intent": d.intent, "confidence": d.confidence, "task_kind": d.task_kind, "mismatches": mismatches(case, d, plan_route(d, ResolvedQuestion(question=case["question"])))})
    return results

async def main() -> int:
    _, args = cli(("--limit", {"type": int, "help": "first N cases only; prints per-case results (smoke run)"}), ("--runs", {"type": int, "default": 3, "help": "LLM classifier calls per case"}), ("--from-results", {"type": Path, "help": "re-summarize a saved run instead of calling the models"}))
    settings = get_settings()
    if args.from_results:
        cases, runs = (saved := read_json(args.from_results))["cases"], saved["summary"]["runs_per_case"]
    else:
        cases, runs, model, gate, jev_gate = load_cases()[:args.limit], args.runs, create_chat_model(settings), asyncio.Semaphore(4), asyncio.Semaphore(8)
        async with open_jev_client(settings) as client:
            async def one(c):
                async def jev():
                    async with jev_gate:
                        return await jev_choice(client, c["question"], model=settings.jev_model, timeout=settings.jev_timeout_seconds)
                c["jev"], c["llm"] = await asyncio.gather(jev(), llm_runs(model, settings.structured_output_method, c, runs, gate))
            await asyncio.gather(*(one(c) for c in cases))
    if args.limit:
        for c in cases:
            top3 = {k: round(v, 3) for k, v in sorted(c["jev"].get("probabilities", {}).items(), key=lambda kv: -kv[1])[:3]}
            print(c["id"], c["question"], c["intents"], "| jev:", {k: c["jev"].get(k) for k in ("top", "error", "latency_ms")}, "p=", top3, "| llm:", [(r.get("intent"), r.get("confidence"), r.get("mismatches") or r.get("error")) for r in c["llm"]])
        return 0
    summary = summarize(cases, model=settings.openai_model, jev_model=single_jev_model({c["jev"]["model"] for c in cases if "model" in c["jev"]}), runs_per_case=runs)
    save_jev_report(OUT_DIR, "jev-intent", summary, cases, markdown(summary))
    return 0 if summary["passed"] else 1
if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

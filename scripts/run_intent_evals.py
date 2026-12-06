import asyncio
from collections import Counter
from pathlib import Path
from typing import Any
from app.config import get_settings
from app.llm import create_chat_model
from app.workflow.understanding import IntentDecision, ResolvedQuestion, RoutePlan, classify_intent, plan_route
from scripts._common import ROOT, cli, read_jsonl

CASES_PATH = ROOT / "evals" / "intent_cases.jsonl"

def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    return read_jsonl(path)
def mismatches(case: dict[str, Any], d: IntentDecision, plan: RoutePlan) -> list[str]:
    checks = ((d.intent not in case["intents"], f"intent={d.intent}"), (case["task_kind"] is not None and d.task_kind != case["task_kind"], f"task_kind={d.task_kind}"),
              (d.requested_lookups != case["requested_lookups"], f"requested_lookups={d.requested_lookups}"),
              (plan.route != case["route"], f"route={plan.route}"), ((plan.decision == "select_order") != case["select_order"], f"select_order={plan.decision == 'select_order'}"))
    return [label for failed, label in checks if failed]

async def main() -> int:
    _, args = cli(("--runs", {"type": int, "default": 3, "help": "classifier calls per case"}))
    try:
        settings = get_settings()
    except Exception:
        print("SKIPPED: configure a usable upstream in .env")
        return 2
    model, method, cases, gate = create_chat_model(settings), settings.structured_output_method, load_cases(), asyncio.Semaphore(4)
    async def run(case: dict[str, Any]) -> list[str]:
        async with gate:
            try:
                d = await classify_intent(model, method, case["question"], [])
            except Exception as err:
                return [f"error={type(err).__name__}"]
        return mismatches(case, d, plan_route(d, ResolvedQuestion(question=case["question"])))
    results = await asyncio.gather(*(run(c) for c in cases for _ in range(args.runs)))
    print(f"model={settings.openai_model} method={method} runs={args.runs}")
    passed, total = Counter(), Counter()
    for i, c in enumerate(cases):
        runs = results[i * args.runs:(i + 1) * args.runs]
        passed[c["group"]] += sum(not w for w in runs)
        total[c["group"]] += len(runs)
        probs = sorted({x for w in runs for x in w})
        print(f"{''.join('✓' if not w else '✗' for w in runs)} {c['id']}: {c['question']}" + (f"  -> {', '.join(probs)}" if probs else ""))
    for g in total:
        print(f"{g}: {passed[g]}/{total[g]}")
    p_sum, t_sum = sum(passed.values()), sum(total.values())
    print(f"total: {p_sum}/{t_sum}")
    return 0 if p_sum == t_sum else 1
if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

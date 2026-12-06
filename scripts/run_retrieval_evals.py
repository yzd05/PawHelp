import asyncio
from pathlib import Path
from app.config import get_settings
from app.evaluation.runtime import DEFAULT_EVAL_CASES_PATH, DEFAULT_GENERATION_STRATEGIES, run_retrieval_evaluation
from app.knowledge.search import RetrievalStrategy
from scripts._common import cli

async def run(cases_path: Path, output_dir: Path, max_cases: int | None, sample_per_bucket: int | None, strategies: list[RetrievalStrategy] | None, retrieval_only: bool, full_generation: bool) -> tuple[Path, Path]:
    return (await run_retrieval_evaluation(get_settings(), cases_path, output_dir, max_cases=max_cases, sample_per_bucket=sample_per_bucket, strategies=strategies,
                                           generate_answers=not retrieval_only, generation_strategies=None if full_generation else DEFAULT_GENERATION_STRATEGIES))[1]

def main() -> None:
    _, a = cli(("--cases", {"type": Path, "default": DEFAULT_EVAL_CASES_PATH}), ("--output-dir", {"type": Path, "default": Path("reports")}),
               ("--max-cases", {"type": int}), ("--sample-per-bucket", {"type": int, "help": "Take N cases from every query bucket for a balanced smoke run."}),
               ("--strategies", {"nargs": "+", "choices": [s.value for s in RetrievalStrategy], "help": "Run only selected retrieval strategies."}),
               ("--retrieval-only", {"action": "store_true", "help": "Skip answer generation and faithfulness judging."}),
               exclusive=(("--full-generation", {"dest": "full_generation", "action": "store_true", "help": "Generate answers for all selected strategies (the default)."}),
                          ("--production-only", {"dest": "full_generation", "action": "store_false", "help": "Generate answers for hybrid_rerank only to save model calls."})), defaults={"full_generation": True})
    strats = [RetrievalStrategy(v) for v in a.strategies] if a.strategies else None
    jp, mp = asyncio.run(run(a.cases, a.output_dir, a.max_cases, a.sample_per_bucket, strats, a.retrieval_only, a.full_generation))
    print(f"json={jp} markdown={mp}")
if __name__ == "__main__":
    main()

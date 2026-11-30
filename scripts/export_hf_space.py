"""Prepare a clean Hugging Face Spaces Docker repository tree without binary LFS files."""

import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
HF_FRONTMATTER = """---
title: PawHelp
emoji: 🐾
colorFrom: pink
colorTo: blue
sdk: docker
app_port: 7860
---

"""

INCLUDE_FILES = (
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "uv.lock",
    "alembic.ini",
    "LICENSE",
)
INCLUDE_DIRS = (
    "alembic",
    "app",
    "config",
    "evals",
    "knowledge",
    "mcp_servers",
    "scripts",
    "tool_plugins",
)
INCLUDE_REPORT_FILES = (
    "reports/retrieval-evaluation.baseline.json",
    "reports/confidence-calibration/relevance-train-served-20261020.json",
    "reports/confidence-calibration/relevance-validation-served-20261020.json",
    "reports/confidence-calibration/relevance-train-api-20261130.json",
    "reports/confidence-calibration/relevance-validation-api-20261130.json",
)


def export_space(target: Path, github_raw_base: str) -> None:
    if target.exists():
        for child in target.iterdir():
            if child.name == ".git":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        target.mkdir(parents=True, exist_ok=True)

    for rel in INCLUDE_FILES:
        shutil.copy2(ROOT / rel, target / rel)

    for dirname in INCLUDE_DIRS:
        shutil.copytree(
            ROOT / dirname,
            target / dirname,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    for rel in INCLUDE_REPORT_FILES:
        src = ROOT / rel
        if src.is_file():
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rewritten = readme.replace("docs/images/", f"{github_raw_base.rstrip('/')}/docs/images/")
    (target / "README.md").write_text(HF_FRONTMATTER + rewritten, encoding="utf-8")
    print(f"Exported Hugging Face Space bundle -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / ".scratch" / "hf-space",
        help="Destination directory (preserves existing .git if cloned from HF Space).",
    )
    parser.add_argument(
        "--github-raw-base",
        default="https://raw.githubusercontent.com/yzd05/PawHelp/main",
        help="Base URL used to rewrite docs/images/* so HF Git rejects no binary PNGs.",
    )
    args = parser.parse_args()
    export_space(args.output, args.github_raw_base)


if __name__ == "__main__":
    main()

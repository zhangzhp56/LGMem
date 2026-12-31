"""Prepare the pinned BEAM checkout for evaluation."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

UPSTREAM_URL = "https://github.com/mohammadtavakoli78/BEAM.git"
UPSTREAM_REVISION = "3e12035532eb85768f1a7cd779832b650c4b2ef9"


def checked_replace(text: str, old: str, new: str, expected: int, label: str) -> str:
    count = text.count(old)
    if count != expected:
        raise RuntimeError(f"{label}: expected {expected} matches, found {count}")
    return text.replace(old, new)


def patch_compute_metrics(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    questionfix_present = (
        "def build_unified_llm_judge_prompt" in text
        or text.count('replace("<question>", probing_question)') == 10
    )
    if questionfix_present and "score += int(response['score'])" not in text:
        return

    continuation = "\\" + "\n"
    old_prompt = (
        "prompt = unified_llm_judge_base_prompt." + continuation
        + '            replace("<rubric_item>", item).' + continuation
        + '            replace("<llm_response>", llm_response)'
    )
    new_prompt = (
        "prompt = unified_llm_judge_base_prompt." + continuation
        + '            replace("<question>", probing_question).' + continuation
        + '            replace("<rubric_item>", item).' + continuation
        + '            replace("<llm_response>", llm_response)'
    )
    text = checked_replace(text, old_prompt, new_prompt, 10, "question placeholder")
    text = checked_replace(
        text,
        "score += int(response['score'])",
        "score += float(response['score'])",
        9,
        "partial-score preservation",
    )
    path.write_text(text, encoding="utf-8")


def patch_llm(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if 'os.getenv("BEAM_JUDGE_MODEL")' in text:
        return
    old = (
        "gpt_llm_obj = BuildLLm(model_url=None,\n"
        '                       model_name="gpt-4.1-mini",\n'
        '                       api_key=cfg["gpt"]["api_key"],\n'
        "                       temperature=0)"
    )
    new = (
        'gpt_llm_obj = BuildLLm(model_url=os.getenv("BEAM_JUDGE_BASE_URL") or None,\n'
        '                       model_name=os.getenv("BEAM_JUDGE_MODEL") or "gpt-4.1-mini",\n'
        '                       api_key=os.getenv("BEAM_JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY") or cfg["gpt"]["api_key"],\n'
        "                       temperature=0)"
    )
    text = checked_replace(text, old, new, 1, "judge environment")
    path.write_text(text, encoding="utf-8")


def git_head(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--beam-root", type=Path, required=True)
    parser.add_argument("--allow-revision-mismatch", action="store_true")


def execute(args: argparse.Namespace) -> None:
    root = args.beam_root.resolve()
    if not (root / ".git").exists():
        raise RuntimeError(f"Expected a Git checkout at {root}")
    revision = git_head(root)
    if revision != UPSTREAM_REVISION and not args.allow_revision_mismatch:
        raise RuntimeError(
            f"BEAM revision mismatch: expected {UPSTREAM_REVISION}, got {revision}"
        )

    patch_compute_metrics(root / "src/evaluation/compute_metrics.py")
    patch_llm(root / "src/llm.py")
    print(f"BEAM QuestionFix ready at revision {revision}")
    print(f"Upstream: {UPSTREAM_URL}")

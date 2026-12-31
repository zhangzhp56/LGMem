"""Run the official BEAM evaluator and summarize dialogue scores."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List

from lgmem.config import judge_credentials

from .prepare_beam import BEAM_CATEGORIES, load_json


def run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def require_questionfix(beam_root: Path) -> None:
    if not (beam_root / "src/evaluation/compute_metrics.py").is_file():
        raise FileNotFoundError(f"Missing BEAM evaluator at {beam_root}. See docs/reproduction.md#beam.")
    metrics = (beam_root / "src/evaluation/compute_metrics.py").read_text(encoding="utf-8")
    llm = (beam_root / "src/llm.py").read_text(encoding="utf-8")
    checks = {
        "question placeholder": (
            metrics.count('replace("<question>", probing_question)') == 10
            or "def build_unified_llm_judge_prompt" in metrics
        ),
        "partial scores": "score += int(response['score'])" not in metrics,
        "environment credentials": 'os.getenv("BEAM_JUDGE_API_KEY")' in llm,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "BEAM checkout is missing LGMem QuestionFix components: "
            + ", ".join(failed)
            + ". Run python scripts/evaluate.py setup-beam --beam-root PATH first."
        )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--beam-root", type=Path, default=Path("external/BEAM"))
    parser.add_argument("--chat-size", "--beam-size", type=str.upper, choices=["100K", "500K", "1M"], required=True)
    parser.add_argument("--dataset-name", "--dataset", dest="dataset", choices=["beam100k", "beam500k", "beam1m"])
    parser.add_argument("--data", type=Path, help="Prepared BEAM data with rubrics for automatic export.")
    parser.add_argument("--method", default="lgmem")
    parser.add_argument("--result-file", default="lgmem.json")
    parser.add_argument("--judge-model", default=os.getenv("BEAM_JUDGE_MODEL") or "gpt-4.1-mini")
    parser.add_argument("--workers", type=int, default=os.getenv("BEAM_JUDGE_WORKERS") or "4")
    interpreter = Path(".venv-beam/bin/python")
    parser.add_argument(
        "--python", default=str(interpreter) if interpreter.is_file() else sys.executable,
        help="BEAM interpreter (default: .venv-beam/bin/python if available, otherwise the current Python).",
    )


def execute(args: argparse.Namespace) -> None:
    if args.result_file in ("", "..") or Path(args.result_file).name != args.result_file:
        raise ValueError("--result-file must be a filename, not a path")

    beam_root = args.beam_root.resolve()
    input_jsonl = args.input_jsonl.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key, base_url = judge_credentials("BEAM")
    if not api_key:
        raise RuntimeError("Set JUDGE_API_KEY before running BEAM evaluation")
    if not base_url:
        raise RuntimeError("Set JUDGE_BASE_URL before running BEAM evaluation")
    require_questionfix(beam_root)
    if not (beam_root / "chats" / args.chat_size).is_dir():
        raise FileNotFoundError(f"Missing official BEAM split: chats/{args.chat_size}")

    # The upstream evaluator scans every chat in its input directory.
    with TemporaryDirectory(dir=output_dir, prefix=".lgmem-beam-") as tmp:
        stage = Path(tmp)
        evaluate(args, beam_root, input_jsonl, stage, api_key, base_url)
        publish_evaluation(stage, output_dir, input_jsonl, args.result_file)


def publish_evaluation(stage: Path, output_dir: Path, input_jsonl: Path, result_file: str) -> None:
    from lgmem.outputs import publish_files

    files = {output_dir / p.relative_to(stage): p for p in stage.rglob("*") if p.is_file()}
    # Retire only the previous run's generated files when the new split is smaller.
    manifest = output_dir / "official_results_summary.json"
    retired = []
    if manifest.is_file():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("result_file") == result_file:
            for chat_id in previous["file_counts"]:
                if not chat_id or chat_id == ".." or Path(chat_id).name != chat_id:
                    raise ValueError(f"Invalid chat ID in {manifest}")
                chat = output_dir / "official_results" / chat_id
                if (chat / result_file) not in files and chat.is_dir():
                    retired.append(chat)
                    for name in (result_file, f"evaluation-{result_file}"):
                        files[chat / name] = None
    for dest in files:
        if dest.resolve() != dest or dest == input_jsonl:
            raise ValueError(f"Unsafe BEAM output path: {dest}")
    publish_files(files)
    for chat in retired:
        with suppress(OSError):
            chat.rmdir()  # Leave directories containing unrelated files intact.


def evaluate(args, beam_root, input_jsonl, output_dir, api_key, base_url) -> None:
    official_root = output_dir / "official_results"
    manifest = convert(input_jsonl, official_root, args.result_file)
    chat_count = manifest["chat_count"]
    if not chat_count:
        raise RuntimeError("No BEAM chat directories were produced from the predictions")
    (output_dir / "official_results_summary.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    env = dict(os.environ)
    env.update(
        {
            "BEAM_JUDGE_API_KEY": api_key,
            "BEAM_JUDGE_BASE_URL": base_url,
            "BEAM_JUDGE_MODEL": args.judge_model,
            "OPENAI_API_KEY": api_key,
            "OPENAI_BASE_URL": base_url,
        }
    )
    run(
        [
            str(Path(args.python).absolute()) if os.sep in args.python else args.python,
            "-m",
            "src.evaluation.run_evaluation",
            "--input_directory",
            str(official_root),
            "--chat_size",
            args.chat_size,
            "--start_index",
            "0",
            "--end_index",
            str(chat_count),
            "--max_workers",
            str(args.workers),
            "--allowed_result_files",
            args.result_file,
        ],
        cwd=beam_root,
        env=env,
    )
    missing_evaluations = [
        chat_dir.name
        for chat_dir in official_root.iterdir()
        if chat_dir.is_dir() and not (chat_dir / f"evaluation-{args.result_file}").is_file()
    ]
    if missing_evaluations:
        preview = ", ".join(sorted(missing_evaluations)[:10])
        raise RuntimeError("Official BEAM evaluation did not produce results for chat(s): " + preview)
    payload = summarize(
        official_root, args.result_file, args.dataset, args.method, args.chat_size,
        counts=manifest["file_counts"],
    )
    write_jsonl(output_dir / "judge_results.jsonl", payload["rows"])
    summary = payload["summary"]
    summary["judge_model"] = args.judge_model
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (output_dir / "judge_summary.json").write_text(report, encoding="utf-8")
    write_report(summary, output_dir / "report.md", f"BEAM {args.chat_size} LGMem")
    print(report)


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(row, dict):
                yield row


def sort_key(row: Dict[str, Any]) -> tuple[int, int]:
    category_index = row.get("beam_category_index")
    try:
        category_order = int(category_index)
    except Exception:
        category_order = int(row.get("qa_index") or 0)
    return (category_order, int(row.get("qa_index") or 0))


def convert(input_jsonl: Path, output_root: Path, result_file: str) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    row_count = 0
    seen = set()
    for row in read_jsonl(input_jsonl):
        row_count += 1
        chat_id = str(row.get("chat_id") or str(row.get("sample_id") or "").split("/")[-1])
        if not chat_id or chat_id == ".." or Path(chat_id).name != chat_id:
            raise ValueError(f"Invalid BEAM chat ID: {chat_id}")
        category = str(row.get("category") or row.get("question_type") or "unknown")
        if category not in BEAM_CATEGORIES:
            raise RuntimeError(f"Unknown BEAM category in {input_jsonl}: {category}")
        if not row.get("question_id"):
            raise ValueError(f"Missing BEAM question ID for {chat_id}/{category}")
        key = (chat_id, category, row["question_id"])
        if key in seen:
            raise ValueError(f"Duplicate BEAM question: {key}")
        seen.add(key)
        grouped[chat_id][category].append(row)

    output_root.mkdir(parents=True, exist_ok=True)
    file_counts: Dict[str, Any] = {}
    category_counts: Counter[str] = Counter()
    for chat_id in sorted(grouped, key=lambda x: int(x) if x.isdigit() else x):
        chat_dir = output_root / chat_id
        chat_dir.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, List[Dict[str, Any]]] = {}
        for category in BEAM_CATEGORIES:
            rows = sorted(grouped[chat_id].get(category, []), key=sort_key)
            if not rows:
                continue
            payload[category] = []
            for row in rows:
                item = dict(row.get("beam_question") or {})
                item.update(
                    {
                        "question": row.get("question") or item.get("question") or "",
                        "llm_response": row.get("prediction") or "",
                        "rubric": row.get("rubric") or item.get("rubric") or [],
                        "unified_question_id": row.get("question_id"),
                        "unified_sample_id": row.get("sample_id"),
                        "unified_qa_index": row.get("qa_index"),
                        "unified_method": row.get("method"),
                        "unified_gen_model": row.get("gen_model"),
                    }
                )
                payload[category].append(item)
                category_counts[category] += 1
        output_path = chat_dir / result_file
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        file_counts[chat_id] = {
            category: len(payload.get(category, [])) for category in BEAM_CATEGORIES if payload.get(category)
        }

    summary = {
        "protocol": "beam_official_results_from_unified_predictions_v1",
        "input_jsonl": input_jsonl.name,
        "output_root": output_root.name,
        "result_file": result_file,
        "row_count": row_count,
        "chat_count": len(grouped),
        "category_counts": dict(sorted(category_counts.items())),
        "file_counts": file_counts,
    }
    return summary


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def checked_score(value: Any) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError("Missing or invalid score")
    score = float(value)
    if not 0 <= score <= 1:
        raise ValueError(f"Score outside [0, 1]: {value}")
    return score


def score_for(category: str, row: Dict[str, Any], rubric_size: int = 0) -> tuple[float, str]:
    if category == "event_ordering":
        return checked_score(row.get("tau_norm")), "tau_norm"
    responses = row.get("llm_judge_responses")
    if responses is None and not rubric_size:
        return checked_score(row.get("llm_judge_score")), "llm_judge_score"
    if not isinstance(responses, list) or not responses:
        raise ValueError("Missing rubric scores")
    if rubric_size and len(responses) != rubric_size:
        raise ValueError(f"Expected {rubric_size} rubric scores, got {len(responses)}")
    scores = [checked_score(item["score"]) for item in responses]
    return mean(scores), "llm_judge_responses_mean_preserve_partial"


def numeric_dir_key(path: Path) -> tuple[int, str]:
    name = path.name
    return (int(name) if name.isdigit() else 10**9, name)


def summarize(
    evaluation_root: Path, result_file: str, dataset: str, method: str, chat_size: str,
    *, counts: dict | None = None,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    per_chat_category: Dict[str, Dict[str, float]] = defaultdict(dict)
    for chat_dir in sorted([p for p in evaluation_root.iterdir() if p.is_dir()], key=numeric_dir_key):
        eval_path = chat_dir / f"evaluation-{result_file}"
        if not eval_path.exists() and not (chat_dir / result_file).exists():
            continue
        questions = load_json(chat_dir / result_file)
        payload = load_json(eval_path)
        if counts is not None:
            actual = {key: len(items) for key, items in questions.items() if items}
            if actual != counts.get(chat_dir.name):
                raise ValueError(f"{chat_dir.name}: questions differ from the submission manifest")
        for category in BEAM_CATEGORIES:
            expected = questions.get(category, [])
            objects = payload.get(category, [])
            if not isinstance(objects, list) or len(objects) != len(expected):
                raise ValueError(f"{eval_path}: incomplete or extra results for {category}")
            scores = []
            for idx, item in enumerate(objects):
                question = expected[idx]
                try:
                    if not isinstance(item, dict):
                        raise ValueError("Missing evaluation record")
                    if "unified_question_id" in item and item["unified_question_id"] != question.get(
                        "unified_question_id"
                    ):
                        raise ValueError("Question ID mismatch")
                    score, metric_source = score_for(category, item, len(question.get("rubric") or []))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{eval_path}: {category}[{idx}]: {exc}") from exc
                scores.append(score)
                rows.append(
                    {
                        "protocol": "unified_memory_eval_beam_official_judge_v1",
                        "judge_prompt_id": "beam_official_judge",
                        "dataset": dataset,
                        "method": method,
                        "chat_size": chat_size,
                        "chat_id": chat_dir.name,
                        "category": category,
                        "question_index": idx,
                        "score": score,
                        "metric_source": metric_source,
                        "raw_eval": item,
                        "evaluation_file": f"{chat_dir.name}/{eval_path.name}",
                    }
                )
            if scores:
                per_chat_category[chat_dir.name][category] = mean(scores)

        if not per_chat_category.get(chat_dir.name):
            raise ValueError(f"No scored questions in {eval_path}")
    if counts is not None and set(per_chat_category) != set(counts):
        raise ValueError("Evaluated dialogue IDs differ from the submission manifest")
    if not rows:
        raise ValueError("No BEAM evaluations found")
    chat_ids = sorted(per_chat_category, key=lambda x: int(x) if x.isdigit() else x)
    by_category: Dict[str, Dict[str, Any]] = {}
    for category in BEAM_CATEGORIES:
        chat_values = [
            per_chat_category[chat_id][category] for chat_id in chat_ids if category in per_chat_category[chat_id]
        ]
        item_scores = [row["score"] for row in rows if row["category"] == category]
        by_category[category] = {
            "chat_macro_score": mean(chat_values),
            "item_micro_score": mean(item_scores),
            "chat_count": len(chat_values),
            "item_count": len(item_scores),
        }

    category_macro_values = [
        by_category[category]["chat_macro_score"]
        for category in BEAM_CATEGORIES
        if by_category[category]["chat_count"] > 0
    ]
    summary = {
        "protocol": "unified_memory_eval_beam_official_summary_v1",
        "judge_prompt_id": "beam_official_judge",
        "partial_score_policy": "preserve_0_5_from_raw_judge_responses",
        "dataset": dataset,
        "method": method,
        "chat_size": chat_size,
        "evaluation_root": evaluation_root.name,
        "result_file": result_file,
        "evaluation_file": f"evaluation-{result_file}",
        "chat_count": len(chat_ids),
        "total": len(rows),
        "valid_judge_count": len(rows),
        "error_count": 0,
        "overall_macro_score": mean(category_macro_values),
        "score_percent": mean(category_macro_values) * 100,
        "by_category": by_category,
        "chat_ids": chat_ids,
    }
    return {"summary": summary, "rows": rows}


def write_report(summary: Dict[str, Any], path: Path, title: str) -> None:
    by_category = summary.get("by_category") or {}
    lines = [
        f"# {title}",
        "",
        f"- Dataset: `{summary.get('dataset')}`",
        f"- Method: `{summary.get('method')}`",
        f"- Chat size: `{summary.get('chat_size')}`",
        "- BEAM metric: event_ordering uses `tau_norm`; other categories preserve rubric scores `0/0.5/1` from raw judge responses.",
        f"- Partial-score policy: `{summary.get('partial_score_policy')}`",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Chat count | {summary.get('chat_count', 0)} |",
        f"| QA count | {summary.get('total', 0)} |",
        f"| Overall macro score | {float(summary.get('overall_macro_score') or 0):.4f} |",
        f"| Score percent | {float(summary.get('score_percent') or 0):.2f}% |",
        "",
        "## By Category",
        "",
        "| Category | Chat macro | Item micro | Chats | Items |",
        "|---|---:|---:|---:|---:|",
    ]
    for category in BEAM_CATEGORIES:
        item = by_category.get(category) or {}
        lines.append(
            f"| {category} | {float(item.get('chat_macro_score') or 0):.4f} | "
            f"{float(item.get('item_micro_score') or 0):.4f} | "
            f"{int(item.get('chat_count') or 0)} | {int(item.get('item_count') or 0)} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

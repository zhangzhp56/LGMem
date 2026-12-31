"""Score exported predictions with the LongMemEval judge."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, List, Optional, Tuple

from lgmem.config import judge_credentials

from .metrics import exact_match, token_f1

THREAD_LOCAL = threading.local()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def row_key(row: Dict[str, Any]) -> str:
    return "::".join(
        [
            str(row.get("protocol") or ""),
            str(row.get("dataset") or ""),
            str(row.get("method") or ""),
            str(row.get("sample_id") or row.get("question_id") or ""),
            str(row.get("qa_index", 1)),
        ]
    )


def render_prompt(template: str, row: Dict[str, Any]) -> str:
    replacements = {
        "[[DATASET]]": str(row.get("dataset") or ""),
        "[[METHOD]]": str(row.get("method") or ""),
        "[[CATEGORY]]": str(row.get("category") or row.get("question_type") or ""),
        "[[QUESTION]]": str(row.get("question") or ""),
        "[[GOLD_ANSWER]]": str(row.get("gold_answer") or row.get("answer") or ""),
        "[[PREDICTION]]": str(row.get("prediction") or ""),
    }
    prompt = template
    for key, value in replacements.items():
        prompt = prompt.replace(key, value)
    return prompt


def load_prompt_spec(path: Path, prompt_mode: str) -> Any:
    if prompt_mode == "longmemeval_official":
        payload = json.loads(path.read_text(encoding="utf-8"))
        templates = payload.get("templates") if isinstance(payload, dict) else None
        if not isinstance(templates, dict):
            raise ValueError(f"LongMemEval official prompt file must be JSON with templates: {path}")
        return payload
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("template"), str):
            raise ValueError(f"Continuous JSON prompt file must contain a string template: {path}")
        message_role = str(payload.get("message_role") or "user").lower()
        if message_role not in {"system", "user"}:
            raise ValueError(f"Continuous JSON prompt message_role must be system or user: {path}")
        return payload
    return path.read_text(encoding="utf-8")


def is_longmemeval_abstention(row: Dict[str, Any]) -> bool:
    values = [
        row.get("sample_id"),
        row.get("question_id"),
        row.get("id"),
        row.get("category"),
        row.get("question_type"),
    ]
    return (
        any("_abs" in str(value or "") for value in values)
        or str(row.get("question_type") or "").lower() == "abstention"
    )


def render_longmemeval_official_prompt(prompt_spec: Dict[str, Any], row: Dict[str, Any]) -> str:
    templates = prompt_spec["templates"]
    qtype = str(row.get("question_type") or row.get("category") or "normal")
    if is_longmemeval_abstention(row):
        template = templates["abstention"]
    elif qtype in templates:
        template = templates[qtype]
    elif qtype in {"single-session-assistant", "multi-session"}:
        template = templates["single-session-user"]
    else:
        template = templates.get("other", templates["single-session-user"])
    return (
        template.replace("[[QUESTION]]", str(row.get("question") or ""))
        .replace("[[GOLD_ANSWER]]", str(row.get("gold_answer") or row.get("answer") or ""))
        .replace("[[PREDICTION]]", str(row.get("prediction") or ""))
    )


def parse_json_object(text: str) -> Dict[str, Any]:
    value = (text or "").strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", value, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Judge response is not JSON: {value[:300]}")


def parse_yes_no(text: str) -> bool:
    normalized = str(text or "").strip().lower()
    if not normalized:
        raise ValueError("Empty judge response")
    first_line = normalized.splitlines()[0].strip()
    tokens = re.findall(r"[a-z]+", first_line)
    if tokens:
        if tokens[0] == "yes":
            return True
        if tokens[0] == "no":
            return False
    if re.search(r"\byes\b", first_line):
        return True
    if re.search(r"\bno\b", first_line):
        return False
    raise ValueError(f"Judge response is not yes/no: {str(text)[:300]}")


def clamp_score(value: Any) -> float:
    score = float(value)
    return max(0.0, min(1.0, score))


def label_from_score(score: float) -> str:
    if score >= 0.8:
        return "CORRECT"
    if score >= 0.4:
        return "PARTIAL"
    return "WRONG"


def get_client(api_key: str, base_url: str) -> Any:
    client = getattr(THREAD_LOCAL, "client", None)
    client_key = getattr(THREAD_LOCAL, "client_key", None)
    key = f"{api_key}|{base_url}"
    if client is not None and client_key == key:
        return client
    from openai import OpenAI

    kwargs: Dict[str, Any] = {}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    THREAD_LOCAL.client = client
    THREAD_LOCAL.client_key = key
    return client


def evaluate_row(
    row: Dict[str, Any],
    *,
    prompt_spec: Any,
    prompt_mode: str,
    judge_prompt_id: str,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_retries: int,
    use_json_response_format: bool,
) -> Dict[str, Any]:
    from lgmem.tracking import log_chat_usage

    if prompt_mode == "longmemeval_official":
        prompt = render_longmemeval_official_prompt(prompt_spec, row)
        messages = [{"role": "user", "content": prompt}]
    elif isinstance(prompt_spec, dict):
        prompt = render_prompt(str(prompt_spec["template"]), row)
        messages = [
            {
                "role": str(prompt_spec.get("message_role") or "user"),
                "content": prompt,
            }
        ]
    else:
        prompt = render_prompt(str(prompt_spec), row)
        messages = [{"role": "user", "content": prompt}]
    raw_response: Optional[str] = None
    parsed: Dict[str, Any] = {}
    error: Optional[str] = None

    for attempt in range(1, max_retries + 1):
        try:
            client = get_client(api_key=api_key, base_url=base_url)
            request: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 8 if prompt_mode == "longmemeval_official" else 256,
            }
            if use_json_response_format and prompt_mode != "longmemeval_official":
                request["response_format"] = {"type": "json_object"}
            response = client.chat.completions.create(**request)
            if log_chat_usage is not None:
                log_chat_usage(
                    response,
                    scope="judge",
                    phase="judge",
                    model=model,
                    provider="openai_compatible",
                    sample_id=row.get("sample_id") or row.get("question_id") or "",
                    qa_index=row.get("qa_index") or "",
                    category=row.get("category") or row.get("question_type") or "",
                    dataset=row.get("dataset") or "",
                    method=row.get("method") or "",
                    extra={
                        "judge_prompt_id": judge_prompt_id,
                        "prompt_mode": prompt_mode,
                        "temperature": temperature,
                        "max_tokens": request["max_tokens"],
                        "response_format": bool(request.get("response_format")),
                    },
                )
            raw_response = str(response.choices[0].message.content or "")
            if prompt_mode == "longmemeval_official":
                is_correct = parse_yes_no(raw_response)
                parsed = {
                    "score": 1.0 if is_correct else 0.0,
                    "label": "CORRECT" if is_correct else "WRONG",
                    "reasoning": "",
                }
            else:
                parsed = parse_json_object(raw_response)
            error = None
            break
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
            if attempt >= max_retries:
                break
            time.sleep(min(30, 2 * attempt))

    score: Optional[float] = None
    label = ""
    reasoning = ""
    if error is None:
        try:
            score = clamp_score(parsed.get("score"))
            label = str(parsed.get("label") or label_from_score(score)).upper()
            if label not in {"CORRECT", "PARTIAL", "WRONG"}:
                label = label_from_score(score)
            reasoning = str(parsed.get("reasoning") or parsed.get("reason") or "")
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
            score = None

    return {
        **row,
        "judge_score": score,
        "judge_label": label,
        "judge_reasoning": reasoning,
        "judge_error": error,
        "judge_raw_response": raw_response,
        "judge_model": model,
        "judge_temperature": temperature,
        "judge_prompt_id": judge_prompt_id,
        "judge_prompt_mode": prompt_mode,
        "token_f1": token_f1(row.get("prediction"), row.get("gold_answer")),
        "exact_match": exact_match(row.get("prediction"), row.get("gold_answer")),
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [row for row in rows if row.get("judge_score") is not None]

    def summarize_subset(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(subset)
        if total == 0:
            return {
                "total": 0,
                "mean_score": 0.0,
                "score_percent": 0.0,
                "accuracy_at_0_5": 0.0,
                "accuracy_at_0_8": 0.0,
                "mean_token_f1": 0.0,
                "exact_match": 0.0,
            }
        mean_score = sum(float(row.get("judge_score") or 0.0) for row in subset) / total
        return {
            "total": total,
            "mean_score": mean_score,
            "score_percent": mean_score * 100,
            "accuracy_at_0_5": sum(1 for row in subset if float(row.get("judge_score") or 0.0) >= 0.5) / total,
            "accuracy_at_0_8": sum(1 for row in subset if float(row.get("judge_score") or 0.0) >= 0.8) / total,
            "mean_token_f1": sum(float(row.get("token_f1") or 0.0) for row in subset) / total,
            "exact_match": sum(int(row.get("exact_match") or 0) for row in subset) / total,
        }

    grouped_by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    grouped_by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in valid:
        grouped_by_category[str(row.get("category") or row.get("question_type") or "unknown")].append(row)
        grouped_by_method[str(row.get("method") or "unknown")].append(row)

    return {
        "overall": {
            **summarize_subset(valid),
            "requested_total": len(rows),
            "valid_judge_count": len(valid),
            "error_count": len(rows) - len(valid),
        },
        "by_category": {name: summarize_subset(subset) for name, subset in sorted(grouped_by_category.items())},
        "by_method": {name: summarize_subset(subset) for name, subset in sorted(grouped_by_method.items())},
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-jsonl", type=Path, help="Judge scores (default: judge_results.jsonl).")
    parser.add_argument("--summary-json", type=Path, help="Score summary (default: judge_summary.json).")
    parser.add_argument("--checkpoint-json", type=Path, default=None)
    parser.add_argument(
        "--prompt-file", type=Path, default=Path(__file__).with_name("longmemeval_official_judge.json")
    )
    parser.add_argument(
        "--prompt-mode",
        choices=["continuous_json", "longmemeval_official"],
        default="longmemeval_official",
    )
    parser.add_argument("--judge-prompt-id", default="longmemeval_official_judge")
    api_key, base_url = judge_credentials("LONGMEMEVAL")
    parser.add_argument("--judge-model", "--model", dest="model", default=os.getenv("LONGMEMEVAL_JUDGE_MODEL") or "gpt-4o-mini")
    parser.add_argument("--api-key", default=api_key)
    parser.add_argument("--base-url", default=base_url)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=os.getenv("LONGMEMEVAL_JUDGE_WORKERS") or "1")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-json-response-format", action="store_true")


def execute(args: argparse.Namespace) -> None:
    if not args.api_key:
        raise ValueError("Set JUDGE_API_KEY or pass --api-key.")
    if not args.base_url:
        raise ValueError("Set JUDGE_BASE_URL or pass --base-url.")

    rows = read_jsonl(args.input_jsonl)
    if args.limit:
        rows = rows[: args.limit]
    prompt_spec = load_prompt_spec(args.prompt_file, args.prompt_mode)
    checkpoint_path = args.checkpoint_json or args.summary_json.with_suffix(".checkpoint.json")

    from lgmem.outputs import staged_outputs

    paths = (args.input_jsonl, args.prompt_file, checkpoint_path, args.output_jsonl, args.summary_json)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Inputs, checkpoint and outputs must have distinct paths")
    if not rows:
        raise ValueError("No questions to evaluate")
    if any(not (row.get("question_id") or row.get("sample_id")) for row in rows):
        raise ValueError("Missing LongMemEval question ID")
    inputs = {row_key(row): row for row in rows}
    if len(inputs) != len(rows):
        raise ValueError("Duplicate LongMemEval question IDs")

    # An ID alone cannot distinguish two answers to the same question.
    settings = {
        "model": args.model,
        "endpoint": args.base_url,
        "temperature": args.temperature,
        "mode": args.prompt_mode,
        "prompt": prompt_spec,
        "prompt_id": args.judge_prompt_id,
        "json_response": not args.no_json_response_format,
    }
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    completed: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("settings_hash") == signature:
            for item in checkpoint["results"]:
                key = row_key(item)
                score = item.get("judge_score")
                if (
                    key not in inputs
                    or item.get("judge_error")
                    or not isinstance(score, (int, float))
                    or not 0 <= score <= 1
                ):
                    continue
                row = inputs[key]
                if all(
                    item.get(field) == row.get(field)
                    for field in (
                        "sample_id",
                        "protocol",
                        "dataset",
                        "method",
                        "question_id",
                        "question",
                        "category",
                        "question_type",
                        "id",
                        "gold_answer",
                        "answer",
                        "prediction",
                        "gen_model",
                        "answer_prompt_id",
                    )
                ):
                    completed[key] = {
                        **row,
                        **{
                            k: v
                            for k, v in item.items()
                            if k.startswith("judge_") or k in ("token_f1", "exact_match")
                        },
                    }

    pending: List[Tuple[int, Dict[str, Any]]] = [
        (idx, row) for idx, row in enumerate(rows, start=1) if row_key(row) not in completed
    ]
    workers = max(1, int(args.workers or 1))
    print(
        f"loaded={len(rows)} completed={len(completed)} pending={len(pending)} "
        f"workers={workers} model={args.model} base_url_configured={bool(args.base_url)}"
    )

    eval_kwargs = {
        "prompt_spec": prompt_spec,
        "prompt_mode": args.prompt_mode,
        "judge_prompt_id": args.judge_prompt_id,
        "model": args.model,
        "api_key": args.api_key,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_retries": max(1, int(args.max_retries or 1)),
        "use_json_response_format": not args.no_json_response_format,
    }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(evaluate_row, row, **eval_kwargs): (idx, row) for idx, row in pending}
        for future in as_completed(futures):
            idx, row = futures[future]
            key = row_key(row)
            completed[key] = future.result()
            write_json(
                checkpoint_path,
                {
                    "settings_hash": signature,
                    "results": list(completed.values()),
                },
            )
            print(f"[{idx}/{len(rows)}] {key}: score={completed[key].get('judge_score')}")

    results = list(completed.values())
    results.sort(key=lambda row: row_key(row))
    summary = {
        "source": args.input_jsonl.name,
        "output_jsonl": args.output_jsonl.name,
        "prompt_file": args.prompt_file.name,
        "prompt_mode": args.prompt_mode,
        "judge_prompt_id": args.judge_prompt_id,
        "judge_model": args.model,
        "judge_temperature": args.temperature,
        "base_url_configured": bool(args.base_url),
        **summarize(results),
    }
    if summary["overall"]["error_count"]:
        raise RuntimeError(
            f"{summary['overall']['error_count']} unscored questions. "
            f"Rerun with the same checkpoint to retry them: {checkpoint_path}"
        )
    with staged_outputs(args.output_jsonl, args.summary_json) as files:
        write_jsonl(files[args.output_jsonl], results)
        write_json(files[args.summary_json], summary)
    print(json.dumps(summary["overall"], ensure_ascii=False))
    print(f"Saved {args.output_jsonl}")
    print(f"Saved {args.summary_json}")

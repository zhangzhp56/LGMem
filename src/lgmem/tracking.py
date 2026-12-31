"""Record per-call token usage and summarize timing across histories and questions."""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional

try:
    import fcntl
except Exception:  # pragma: no cover - Windows fallback, not expected here.
    fcntl = None  # type: ignore[assignment]


PROTOCOL = "lgmem_token_accounting_v1"
_CONTEXT: contextvars.ContextVar[Dict[str, Any]] = contextvars.ContextVar(
    "lgmem_token_context",
    default={},
)


def token_log_path() -> str:
    return _CONTEXT.get().get("log_path") or os.getenv("LGMEM_TOKEN_LOG_PATH", "")


@contextlib.contextmanager
def token_context(**values: Any) -> Iterator[None]:
    """Attach sample/phase metadata to LLM calls in the current context."""

    previous = dict(_CONTEXT.get() or {})
    merged = dict(previous)
    for key, value in values.items():
        if value is not None:
            merged[key] = value
    token = _CONTEXT.set(merged)
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def _to_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            dumped = value.dict()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    out: Dict[str, Any] = {}
    for name in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
    ):
        if hasattr(value, name):
            out[name] = getattr(value, name)
    return out


def _nested_get(mapping: Mapping[str, Any], *path: str) -> Any:
    current: Any = mapping
    for item in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(item)
    return current


def _int_or_none(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except Exception:
        return None


def _context_value(key: str, explicit: Any, env_name: str = "") -> Any:
    if explicit is not None:
        return explicit
    ctx = _CONTEXT.get() or {}
    if key in ctx:
        return ctx[key]
    if env_name:
        return os.getenv(env_name)
    return None


def _write_row(path: str, row: Dict[str, Any]) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
    with output.open("a", encoding="utf-8") as f:
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            except Exception:
                pass
        f.write(line + "\n")
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass


def _base_row(
    *,
    scope: Optional[str] = None,
    phase: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    dataset: Optional[str] = None,
    method: Optional[str] = None,
    run_id: Optional[str] = None,
    sample_id: Optional[str] = None,
    qa_index: Optional[Any] = None,
    category: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ctx = _CONTEXT.get() or {}
    phase_value = _context_value("phase", phase, "LGMEM_TOKEN_PHASE")
    row = {
        "protocol": PROTOCOL,
        "call_id": uuid.uuid4().hex,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "thread_id": threading.get_ident(),
        "scope": _context_value("scope", scope, "LGMEM_TOKEN_SCOPE") or "method",
        "dataset": _context_value("dataset", dataset, "LGMEM_TOKEN_DATASET") or "",
        "method": _context_value("method", method, "LGMEM_TOKEN_METHOD") or "",
        "run_id": _context_value("run_id", run_id, "LGMEM_TOKEN_RUN_ID") or "",
        "sample_id": _context_value("sample_id", sample_id, "LGMEM_TOKEN_SAMPLE_ID") or "",
        "qa_index": _context_value("qa_index", qa_index, "LGMEM_TOKEN_QA_INDEX") or "",
        "category": _context_value("category", category, "LGMEM_TOKEN_CATEGORY") or "",
        "phase": phase_value or "",
        "model": _context_value("model", model, "LGMEM_TOKEN_MODEL") or "",
        "provider": _context_value("provider", provider, "LGMEM_TOKEN_PROVIDER") or "openai_compatible",
    }
    if ctx.get("question_id") and not row["sample_id"]:
        row["sample_id"] = ctx["question_id"]
    if extra:
        safe_extra = dict(extra)
        for key in (
            "dataset",
            "method",
            "run_id",
            "sample_id",
            "qa_index",
            "category",
            "phase",
            "model",
            "provider",
        ):
            if safe_extra.get(key) and not row.get(key):
                row[key] = safe_extra.pop(key)
        row["extra"] = safe_extra
    return row


def log_chat_usage(
    response: Any,
    *,
    scope: Optional[str] = None,
    phase: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    dataset: Optional[str] = None,
    method: Optional[str] = None,
    run_id: Optional[str] = None,
    sample_id: Optional[str] = None,
    qa_index: Optional[Any] = None,
    category: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    log_path: Optional[str] = None,
) -> None:
    """Append one chat-completion usage row if a token log path is configured."""

    if scope == "judge":
        path = log_path or os.getenv("LONGMEMEVAL_JUDGE_TOKEN_LOG_PATH")
    else:
        path = log_path or token_log_path()
    if not path:
        return

    usage_obj = getattr(response, "usage", None)
    usage = _to_dict(usage_obj)
    model_value = model or getattr(response, "model", None)
    prompt_tokens = _int_or_none(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion_tokens = _int_or_none(usage.get("completion_tokens", usage.get("output_tokens")))
    total_tokens = _int_or_none(usage.get("total_tokens"))
    if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

    prompt_details = _to_dict(usage.get("prompt_tokens_details") or usage.get("input_tokens_details"))
    completion_details = _to_dict(usage.get("completion_tokens_details") or usage.get("output_tokens_details"))

    row = _base_row(
        scope=scope,
        phase=phase,
        model=str(model_value) if model_value else None,
        provider=provider,
        dataset=dataset,
        method=method,
        run_id=run_id,
        sample_id=sample_id,
        qa_index=qa_index,
        category=category,
        extra=extra,
    )
    row.update(
        {
            "call_type": "chat.completions",
            "has_usage": bool(usage),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cached_tokens": _int_or_none(
                prompt_details.get("cached_tokens") or _nested_get(usage, "input_tokens_details", "cached_tokens")
            ),
            "reasoning_tokens": _int_or_none(
                completion_details.get("reasoning_tokens")
                or _nested_get(usage, "output_tokens_details", "reasoning_tokens")
            ),
        }
    )
    _write_row(path, row)


def _round_seconds(value: float) -> float:
    return round(float(value), 4)


def _timing_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    sample_timings = [sample.get("timing", {}) for sample in results]
    qa_timings = [qa.get("timing", {}) for sample in results for qa in sample.get("qa", [])]

    def sum_key(rows: List[Dict[str, Any]], key: str) -> float:
        return sum(float(row.get(key, 0.0) or 0.0) for row in rows)

    sample_count = len(results)
    qa_count = len(qa_timings)
    graph_build_seconds = sum_key(sample_timings, "graph_build_seconds")
    engine_init_seconds = sum_key(sample_timings, "engine_init_seconds")
    segment_ingest_seconds = sum_key(sample_timings, "segment_ingest_seconds")
    graph_ingest_seconds = sum_key(sample_timings, "graph_ingest_seconds")
    sample_total_seconds = sum_key(sample_timings, "sample_total_seconds")
    retrieval_seconds = sum_key(qa_timings, "retrieval_seconds")
    retrieval_compute_seconds = sum_key(qa_timings, "retrieval_compute_seconds")
    reflection_llm_seconds = sum_key(qa_timings, "reflection_llm_seconds")
    reflection_llm_calls = int(sum_key(qa_timings, "reflection_llm_calls"))
    evidence_filter_llm_seconds = sum_key(qa_timings, "evidence_filter_llm_seconds")
    evidence_filter_llm_calls = int(sum_key(qa_timings, "evidence_filter_llm_calls"))
    retrieval_llm_seconds = sum_key(qa_timings, "retrieval_llm_seconds")
    retrieval_orchestration_seconds = sum_key(qa_timings, "retrieval_orchestration_seconds")
    answer_seconds = sum_key(qa_timings, "answer_seconds")
    answer_llm_seconds = sum_key(qa_timings, "answer_llm_seconds")
    answer_llm_calls = int(sum_key(qa_timings, "answer_llm_calls"))
    llm_inference_seconds = sum_key(qa_timings, "llm_inference_seconds")
    qa_total_seconds = sum_key(qa_timings, "total_seconds")
    summary = {
        "timing_schema_version": 2,
        "sample_count": sample_count,
        "qa_count": qa_count,
        "graph_build_seconds": _round_seconds(graph_build_seconds),
        "engine_init_seconds": _round_seconds(engine_init_seconds),
        "segment_ingest_seconds": _round_seconds(segment_ingest_seconds),
        "graph_ingest_seconds": _round_seconds(graph_ingest_seconds),
        "retrieval_seconds": _round_seconds(retrieval_seconds),
        "retrieval_compute_seconds": _round_seconds(retrieval_compute_seconds),
        "reflection_llm_seconds": _round_seconds(reflection_llm_seconds),
        "reflection_llm_calls": reflection_llm_calls,
        "evidence_filter_llm_seconds": _round_seconds(evidence_filter_llm_seconds),
        "evidence_filter_llm_calls": evidence_filter_llm_calls,
        "retrieval_llm_seconds": _round_seconds(retrieval_llm_seconds),
        "retrieval_orchestration_seconds": _round_seconds(retrieval_orchestration_seconds),
        "answer_seconds": _round_seconds(answer_seconds),
        "answer_llm_seconds": _round_seconds(answer_llm_seconds),
        "answer_llm_calls": answer_llm_calls,
        "llm_inference_seconds": _round_seconds(llm_inference_seconds),
        "qa_total_seconds": _round_seconds(qa_total_seconds),
        "sample_total_seconds": _round_seconds(sample_total_seconds),
    }
    if sample_count:
        summary.update(
            {
                "avg_graph_build_seconds_per_sample": _round_seconds(graph_build_seconds / sample_count),
                "avg_segment_ingest_seconds_per_sample": _round_seconds(segment_ingest_seconds / sample_count),
                "avg_graph_ingest_seconds_per_sample": _round_seconds(graph_ingest_seconds / sample_count),
                "avg_sample_total_seconds": _round_seconds(sample_total_seconds / sample_count),
            }
        )
    if qa_count:
        summary.update(
            {
                "avg_retrieval_seconds_per_qa": _round_seconds(retrieval_seconds / qa_count),
                "avg_retrieval_compute_seconds_per_qa": _round_seconds(retrieval_compute_seconds / qa_count),
                "avg_retrieval_llm_seconds_per_qa": _round_seconds(retrieval_llm_seconds / qa_count),
                "avg_answer_seconds_per_qa": _round_seconds(answer_seconds / qa_count),
                "avg_llm_inference_seconds_per_qa": _round_seconds(llm_inference_seconds / qa_count),
                "avg_total_seconds_per_qa": _round_seconds(qa_total_seconds / qa_count),
            }
        )
    return summary


def _write_token_file(
    token_file: Optional[str],
    *,
    results: List[Dict[str, Any]],
    expected_sample_count: int,
    dataset_path: str,
    config: Dict[str, Any],
    is_partial: bool,
) -> None:
    if not token_file:
        return
    Path(token_file).parent.mkdir(exist_ok=True, parents=True)
    payload = {
        "method": "lgmem",
        "sample_count": len(results),
        "expected_sample_count": expected_sample_count,
        "dataset_path": dataset_path,
        "segment_head": config.get("segment_head", "sentdirect"),
        "index_token_cost": 0,
        "update_token_cost": 0,
        "is_partial": bool(is_partial),
        "timing": _timing_summary(results),
    }
    with open(token_file, "x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

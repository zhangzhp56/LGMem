"""Run a benchmark and export predictions and usage per history."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, TextIO, Tuple

import yaml

from .config import sanitized_config
from .engine import LGMemEngine
from .outputs import staged_outputs
from .tracking import _round_seconds, _write_token_file, token_context


def resolve_path(path: Optional[str], base_dir: Optional[str] = None) -> Optional[str]:
    if not path:
        return None
    expanded = os.path.expanduser(str(path))
    if os.path.isabs(expanded):
        return expanded
    return os.path.abspath(os.path.join(base_dir or os.getcwd(), expanded))


def _select_data(data: List[Dict[str, Any]], config: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int, int]:
    ratio = config.get("ratio", 1.0)
    if ratio is not None and float(ratio) < 1.0:
        cut = max(1, int(len(data) * float(ratio)))
        data = data[:cut]
    start_idx = int(config.get("start_idx", 0) or 0)
    end_idx = config.get("end_idx")
    end_idx = len(data) if end_idx is None else int(end_idx)
    return data[start_idx:end_idx], start_idx, end_idx


def run_lgmem(
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[str] = None,
    *,
    save_config: bool = False,
    **overrides,
) -> List[Dict[str, Any]]:
    config = dict(config or {})
    config.update({key: value for key, value in overrides.items() if value is not None})

    base_dir = os.path.dirname(os.path.abspath(config_path)) if config_path else os.getcwd()
    dataset_path = resolve_path(config.get("dataset_path"), base_dir)
    output_path = resolve_path(config.get("output_path"), base_dir)
    token_file = resolve_path(config.get("token_file"), base_dir) if config.get("token_file") else None

    if not dataset_path:
        raise ValueError("dataset_path is required for LGMem.")
    if not output_path:
        output_path = os.path.abspath(os.path.join(os.getcwd(), "outputs", "lgmem", "result.json"))

    output = Path(output_path)
    resolved = output.with_name("resolved_config.yaml") if save_config else None
    log_path = config.get("token_log_path") or os.getenv("LGMEM_TOKEN_LOG_PATH")
    log = Path(log_path) if log_path else None
    tracker = Path(token_file) if token_file else None

    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    data, start_idx, end_idx = _select_data(raw_data, config)
    print(
        f"[LGMem] Processing {len(data)} samples "
        f"(start_idx={start_idx}, end_idx={end_idx}, head={config.get('segment_head', 'sentdirect')}) "
        f"-> {output_path}",
        flush=True,
    )

    if not data:
        raise ValueError("No dialogue histories selected")
    run_start = time.perf_counter()
    with staged_outputs(log, tracker, resolved, output, inputs=(dataset_path, config_path)) as files:
        if log:
            files[log].touch()
        if resolved:
            with files[resolved].open("w", encoding="utf-8") as stream:
                yaml.safe_dump(sanitized_config(config), stream, allow_unicode=True, sort_keys=False)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent,
            prefix=f"{output.stem}.", suffix=".partial.jsonl", delete=False,
        ) as checkpoint, token_context(log_path=files.get(log)):
            results = _run_histories(data, config, checkpoint)
        with files[output].open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        _write_token_file(
            files.get(tracker),
            results=results,
            expected_sample_count=len(data),
            dataset_path=dataset_path,
            config=config,
            is_partial=False,
        )
    Path(checkpoint.name).unlink(missing_ok=True)
    print(
        f"[LGMem] Finished {len(results)}/{len(data)} samples "
        f"in {_round_seconds(time.perf_counter() - run_start):.2f}s",
        flush=True,
    )
    return results


def _run_histories(data, config, checkpoint: TextIO) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    extractor = None
    for sample_offset, sample in enumerate(data):
        sample_start = time.perf_counter()
        sample_id = str(sample.get("sample_id", f"sample_{sample_offset}"))
        print(f"[LGMem] Sample {sample_offset + 1}/{len(data)} {sample_id}: building graph", flush=True)
        engine = LGMemEngine(config, sample_id, extractor=extractor)
        # Reuse the NLP pipeline, never a dialogue graph or question state.
        extractor = engine.entity_extractor
        engine_init_seconds = _round_seconds(time.perf_counter() - sample_start)
        graph_ingest_start = time.perf_counter()
        engine.ingest_conversation(sample.get("conversation", {}) or {})
        graph_ingest_seconds = _round_seconds(time.perf_counter() - graph_ingest_start)
        graph_build_seconds = _round_seconds(time.perf_counter() - sample_start)
        print(f"[LGMem] {engine.graph_stats()} graph_build={graph_build_seconds:.2f}s", flush=True)

        qa_results: List[Dict[str, Any]] = []
        for qa_index, qa in enumerate(sample.get("qa", []) or []):
            qa_start = time.perf_counter()
            question = str(qa.get("question", ""))
            question_date_raw = qa.get("question_date") or (sample.get("metadata") or {}).get("question_date")
            question_type_raw = (
                qa.get("question_type") or qa.get("category") or (sample.get("metadata") or {}).get("question_type")
            )
            engine.set_question_context(
                question_date_raw,
                question_type_raw,
                qa.get("generation_max_length"),
            )
            engine.reset_qa_timing()
            retrieval_start = time.perf_counter()
            with token_context(
                sample_id=sample_id,
                qa_index=qa_index + 1,
                category=question_type_raw or qa.get("category") or "",
                phase="retrieve",
            ):
                if engine.iterative_retrieval_enabled:
                    retrieved, diagnostics = engine.retrieve_iterative(question)
                else:
                    retrieved, diagnostics = engine.retrieve(question)
            diagnostics["question_date"] = {
                "raw": engine.current_question_date_raw,
                "current_date": engine.current_question_date,
            }
            diagnostics["question_type"] = engine.current_question_type
            retrieval_seconds = _round_seconds(time.perf_counter() - retrieval_start)
            retrieval_phase_timing = engine.qa_timing_snapshot()
            answer_start = time.perf_counter()
            with token_context(
                sample_id=sample_id,
                qa_index=qa_index + 1,
                category=engine.current_question_type or qa.get("category") or "",
                phase="answer",
            ):
                response = engine.generate_answer(question, retrieved)
            answer_seconds = _round_seconds(time.perf_counter() - answer_start)
            answer_phase_timing = engine.qa_timing_snapshot()
            diagnostics["time_normalization"] = engine._last_time_normalization_debug
            diagnostics["answer_context"] = dict(engine._last_answer_context_debug)
            diagnostics["answer_prompt_mode_effective"] = engine.answer_prompt_mode
            diagnostics["reflection_prompt_mode_effective"] = engine.reflection_prompt_mode
            qa_total_seconds = _round_seconds(time.perf_counter() - qa_start)
            retrieval_compute_seconds = float(retrieval_phase_timing.get("retrieval_compute_seconds", 0.0) or 0.0)
            reflection_llm_seconds = float(retrieval_phase_timing.get("reflection_llm_seconds", 0.0) or 0.0)
            evidence_filter_llm_seconds = float(
                retrieval_phase_timing.get("evidence_filter_llm_seconds", 0.0) or 0.0
            )
            retrieval_llm_seconds = _round_seconds(reflection_llm_seconds + evidence_filter_llm_seconds)
            retrieval_orchestration_seconds = _round_seconds(
                max(0.0, retrieval_seconds - retrieval_compute_seconds - retrieval_llm_seconds)
            )
            answer_llm_seconds = float(answer_phase_timing.get("answer_llm_seconds", 0.0) or 0.0)
            qa_timing = {
                "timing_schema_version": 2,
                "retrieval_seconds": retrieval_seconds,
                **retrieval_phase_timing,
                "retrieval_llm_seconds": retrieval_llm_seconds,
                "retrieval_orchestration_seconds": retrieval_orchestration_seconds,
                "answer_seconds": answer_seconds,
                "answer_llm_seconds": answer_llm_seconds,
                "answer_llm_calls": int(answer_phase_timing.get("answer_llm_calls", 0) or 0),
                "llm_inference_seconds": _round_seconds(retrieval_llm_seconds + answer_llm_seconds),
                "total_seconds": qa_total_seconds,
            }
            diagnostics["timing"] = qa_timing
            qa_extra_fields = {}
            for passthrough_key in (
                "qa_id",
                "qa_index",
                "original_qa_index",
                "original_qa_global_index",
                "source_qa_index",
                "question_type",
                "sub_dataset",
                "generation_max_length",
            ):
                if passthrough_key in qa:
                    qa_extra_fields[passthrough_key] = qa.get(passthrough_key)
            qa_results.append(
                {
                    "question": question,
                    "answer": qa.get("answer", ""),
                    "category": qa.get("category"),
                    "question_type": engine.current_question_type,
                    "question_date": engine.current_question_date,
                    "question_date_raw": engine.current_question_date_raw,
                    "response": response,
                    "retrieved": retrieved,
                    "retrieval_diagnostics": diagnostics,
                    "timing": qa_timing,
                    **qa_extra_fields,
                }
            )
            if (qa_index + 1) % 50 == 0 or qa_index + 1 == len(sample.get("qa", []) or []):
                print(
                    f"[LGMem] Sample {sample_offset + 1}/{len(data)} {sample_id}: "
                    f"answered {qa_index + 1}/{len(sample.get('qa', []) or [])} "
                    f"last_qa={qa_total_seconds:.2f}s "
                    f"(retrieval={retrieval_seconds:.2f}s: compute={retrieval_compute_seconds:.2f}s, "
                    f"reflection_llm={reflection_llm_seconds:.2f}s, "
                    f"filter_llm={evidence_filter_llm_seconds:.2f}s; "
                    f"answer={answer_seconds:.2f}s)",
                    flush=True,
                )

        sample_total_seconds = _round_seconds(time.perf_counter() - sample_start)
        qa_total_seconds_sum = _round_seconds(
            sum(float(row.get("timing", {}).get("total_seconds", 0.0) or 0.0) for row in qa_results)
        )
        sample_timing = {
            "timing_schema_version": 2,
            "engine_init_seconds": engine_init_seconds,
            "segment_ingest_seconds": 0.0,
            "graph_ingest_seconds": graph_ingest_seconds,
            "graph_build_seconds": graph_build_seconds,
            "graph_construction_skipped": False,
            "qa_total_seconds": qa_total_seconds_sum,
            "sample_total_seconds": sample_total_seconds,
        }
        results.append({"sample_id": sample_id, "qa": qa_results, "timing": sample_timing})
        # Keep a recoverable record per history without rewriting every previous sample.
        checkpoint.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
        checkpoint.flush()

    return results

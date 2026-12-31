"""Convert LongMemEval-S JSON into the neutral-ID format consumed by LGMem.

Both user and assistant turns are retained. Gold answer-session labels never
enter model-visible conversation text, and turn identifiers are replaced with
neutral ``D{session}:{turn}`` values.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

NEUTRAL_DIA_ID_RE = re.compile(r"^D[1-9][0-9]*:[1-9][0-9]*$")


def read_ids(path: Path) -> List[str]:
    ids: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.split("#", 1)[0].strip()
        if value:
            ids.append(value)
    return ids


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def convert_item(item: Dict[str, Any]) -> Dict[str, Any]:
    question_id = safe_str(item.get("question_id")).strip()
    question_type = safe_str(item.get("question_type")).strip()
    question_date = safe_str(item.get("question_date")).strip()
    answer = safe_str(item.get("answer")).strip()

    haystack_sessions = item.get("haystack_sessions") or []
    haystack_dates = item.get("haystack_dates") or []

    conversation: Dict[str, Any] = {}
    for idx, session in enumerate(haystack_sessions, start=1):
        session_key = f"session_{idx}"
        session_date = safe_str(haystack_dates[idx - 1]) if idx - 1 < len(haystack_dates) else ""
        turns: List[Dict[str, Any]] = []
        for turn_idx, turn in enumerate(session or [], start=1):
            role = safe_str((turn or {}).get("role")).strip().lower() or "user"
            content = safe_str((turn or {}).get("content")).strip()
            if not content:
                continue
            turns.append(
                {
                    "speaker": role,
                    "text": content,
                    # Never expose LongMemEval's source session ID here. Gold
                    # sessions are named ``answer_*`` in the raw benchmark.
                    "dia_id": f"D{idx}:{turn_idx}",
                }
            )
        conversation[session_key] = turns
        conversation[f"{session_key}_date_time"] = session_date

    return {
        "sample_id": question_id,
        "metadata": {
            "source": "LongMemEval-S",
            "turn_mode": "full",
            "question_type": question_type,
            "question_date": question_date,
        },
        "qa": [
            {
                "question": safe_str(item.get("question")).strip(),
                "answer": answer,
                "category": question_type,
                "question_date": question_date,
            }
        ],
        "conversation": conversation,
    }


def iter_session_values(sample: Dict[str, Any]) -> Iterable[List[Dict[str, Any]]]:
    conversation = sample.get("conversation") or {}
    for key, value in conversation.items():
        if key.startswith("session_") and not key.endswith("_date_time") and isinstance(value, list):
            yield value


def count_turns(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    sample_count = 0
    session_count = 0
    turn_count = 0
    speaker_counts: Counter[str] = Counter()
    empty_sessions = 0
    max_turn_chars = 0
    for sample in samples:
        sample_count += 1
        for session in iter_session_values(sample):
            session_count += 1
            if not session:
                empty_sessions += 1
            for turn in session:
                turn_count += 1
                speaker = safe_str(turn.get("speaker")).strip().lower() or "unknown"
                speaker_counts[speaker] += 1
                max_turn_chars = max(max_turn_chars, len(safe_str(turn.get("text"))))
    return {
        "samples": sample_count,
        "sessions": session_count,
        "empty_sessions": empty_sessions,
        "turns": turn_count,
        "max_turn_chars": max_turn_chars,
        "speaker_counts": dict(sorted(speaker_counts.items())),
        "avg_sessions_per_sample": session_count / sample_count if sample_count else 0.0,
        "avg_turns_per_sample": turn_count / sample_count if sample_count else 0.0,
    }


def validate_model_visible_turns(samples: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """Fail closed if an oracle-bearing field reaches conversation turns."""
    turn_count = 0
    for sample in samples:
        sample_id = safe_str(sample.get("sample_id"))
        for session in iter_session_values(sample):
            for turn in session:
                turn_count += 1
                dia_id = safe_str(turn.get("dia_id")).strip()
                if not NEUTRAL_DIA_ID_RE.fullmatch(dia_id):
                    raise RuntimeError(
                        f"Non-neutral model-visible dia_id in sample {sample_id}: {dia_id!r}"
                    )
                forbidden = {"source_session_id", "answer_session_ids", "has_answer"} & set(turn)
                if forbidden:
                    raise RuntimeError(
                        f"Oracle/provenance fields in model-visible turn for sample "
                        f"{sample_id}: {sorted(forbidden)}"
                    )
    return {"validated_turns": turn_count, "violations": 0}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dataset", type=Path)
    parser.add_argument("--output-stats", type=Path)
    parser.add_argument("--ids-file", type=Path, default=None, help="Optional ID subset file.")
    parser.add_argument("--limit", type=int, default=0, help="Optional first-N limit after ID filtering.")


def execute(args: argparse.Namespace) -> None:
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise RuntimeError(f"Expected list dataset, got {type(source).__name__}: {args.source}")

    allowed_ids = set(read_ids(args.ids_file)) if args.ids_file else None
    converted: List[Dict[str, Any]] = []
    skipped_by_id = 0
    for item in source:
        question_id = safe_str(item.get("question_id")).strip()
        if allowed_ids is not None and question_id not in allowed_ids:
            skipped_by_id += 1
            continue
        converted.append(convert_item(item))
        if args.limit and len(converted) >= args.limit:
            break

    category_counts = Counter((sample.get("qa") or [{}])[0].get("category") for sample in converted)
    question_dates_present = sum(
        1
        for sample in converted
        if (sample.get("metadata") or {}).get("question_date")
    )
    model_visible_validation = validate_model_visible_turns(converted)
    stats = {
        "source": args.source.name,
        "output_dataset": args.output_dataset.name,
        "sample_count": len(converted),
        "source_count": len(source),
        "skipped_by_id": skipped_by_id,
        "ids_file": args.ids_file.name if args.ids_file else None,
        "limit": args.limit,
        "turn_mode": "full",
        "category_counts": dict(sorted(category_counts.items())),
        "question_dates_present": question_dates_present,
        "gold_not_written_to_conversation": True,
        "model_visible_id_policy": "neutral_D_session_turn_v1",
        "source_session_ids_in_output": False,
        "model_visible_validation": model_visible_validation,
        "turn_stats": count_turns(converted),
        "first_sample_id": converted[0]["sample_id"] if converted else None,
    }

    args.output_dataset.parent.mkdir(parents=True, exist_ok=True)
    args.output_dataset.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_stats.parent.mkdir(parents=True, exist_ok=True)
    args.output_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

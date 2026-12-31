"""Prepare dialogue histories and rubrics for one BEAM scale."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

BEAM_CATEGORIES = [
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def split_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_chat_ids(value: str) -> List[str]:
    if not value:
        return []
    out: List[str] = []
    for item in split_csv(value):
        match = re.fullmatch(r"(\d+)-(\d+)", item)
        if match:
            start = int(match.group(1))
            end = int(match.group(2))
            step = 1 if start <= end else -1
            out.extend(str(i) for i in range(start, end + step, step))
        else:
            out.append(str(int(item)) if item.isdigit() else item)
    return out


def numeric_sort_key(path: Path) -> tuple[int, str]:
    name = path.name
    return (int(name) if name.isdigit() else 10**9, name)


def iter_chat_dirs(chats_root: Path, chat_ids: Sequence[str], max_chats: int) -> List[Path]:
    if chat_ids:
        dirs = [chats_root / str(chat_id) for chat_id in chat_ids]
    else:
        dirs = sorted([path for path in chats_root.iterdir() if path.is_dir()], key=numeric_sort_key)
    dirs = [path for path in dirs if path.is_dir()]
    if max_chats > 0:
        dirs = dirs[:max_chats]
    return dirs


def choose_chat_path(chat_dir: Path, use_truncated: bool) -> Path:
    truncated = chat_dir / "chat_trunecated.json"
    if use_truncated and truncated.exists():
        return truncated
    return chat_dir / "chat.json"


def first_time_anchor(batch: Dict[str, Any], turns: Iterable[Any]) -> str:
    if batch.get("time_anchor"):
        return str(batch.get("time_anchor"))
    for turn in turns:
        if not isinstance(turn, list):
            continue
        for message in turn:
            if isinstance(message, dict) and message.get("time_anchor"):
                return str(message["time_anchor"])
    return ""


def beam_role_to_speaker(role: Any) -> str:
    role_text = str(role or "").strip().lower()
    if role_text == "assistant":
        return "assistant"
    if role_text == "system":
        return "system"
    return "user"


def iter_chat_batches(chat_data: List[Dict[str, Any]]) -> Iterable[tuple[Dict[str, Any], str]]:
    """Yield both the flat BEAM batches and the plan-nested BEAM-10M batches."""
    for item in chat_data:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("turns"), list):
            yield item, ""
            continue
        for plan_name, plan_batches in item.items():
            if not isinstance(plan_batches, list):
                continue
            for batch in plan_batches:
                if isinstance(batch, dict) and isinstance(batch.get("turns"), list):
                    yield batch, str(plan_name)


def build_pair_turn(
    pair: List[Dict[str, Any]],
    *,
    batch_number: Any,
    turn_index: int,
    pair_index: int,
    dia_id_prefix: str = "",
) -> Dict[str, Any]:
    parts: List[str] = []
    roles: List[str] = []
    message_ids: List[Any] = []
    time_anchor = ""
    for message in pair:
        role = beam_role_to_speaker(message.get("role"))
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        roles.append(role)
        message_ids.append(message.get("id"))
        if not time_anchor and message.get("time_anchor"):
            time_anchor = str(message.get("time_anchor"))
        parts.append(f"{role.upper()}: {content}")
    speaker = "_".join(dict.fromkeys(roles)) or "user_assistant"
    source_index = pair[0].get("index") if pair and isinstance(pair[0], dict) else None
    dia_id = str(source_index or f"b{batch_number}.t{turn_index}.p{pair_index}")
    if dia_id_prefix:
        dia_id = f"{dia_id_prefix}/b{batch_number}.t{turn_index}.p{pair_index}"
    row = {
        "speaker": speaker,
        "text": "\n\n".join(parts),
        "dia_id": dia_id,
        "beam_batch_number": batch_number,
        "beam_turn_number": turn_index,
        "beam_pair_number": pair_index,
        "beam_message_ids": message_ids,
        "beam_time_anchor": time_anchor,
        "beam_question_type": pair[0].get("question_type") if pair and isinstance(pair[0], dict) else None,
    }
    if dia_id_prefix:
        row["beam_plan"] = dia_id_prefix
        row["beam_source_index"] = source_index
    return row


def build_conversation(chat_data: List[Dict[str, Any]], *, turn_mode: str) -> Dict[str, Any]:
    conversation: Dict[str, Any] = {
        "speaker_a": "user",
        "speaker_b": "assistant",
    }
    session_no = 0
    for batch_index, (batch, plan_name) in enumerate(iter_chat_batches(chat_data), start=1):
        turns = batch.get("turns") or []
        session_no += 1
        session_key = f"session_{session_no}"
        batch_number = batch.get("batch_number", batch_index)
        session_turns: List[Dict[str, Any]] = []
        for turn_index, turn in enumerate(turns, start=1):
            if not isinstance(turn, list):
                continue
            if turn_mode == "message_pair":
                pairs = [turn[i : i + 2] for i in range(0, len(turn), 2)]
                for pair_index, pair in enumerate(pairs, start=1):
                    pair = [message for message in pair if isinstance(message, dict)]
                    if not pair:
                        continue
                    pair_turn = build_pair_turn(
                        pair,
                        batch_number=batch_number,
                        turn_index=turn_index,
                        pair_index=pair_index,
                        dia_id_prefix=plan_name,
                    )
                    if pair_turn["text"]:
                        session_turns.append(pair_turn)
                continue
            for message_index, message in enumerate(turn, start=1):
                if not isinstance(message, dict):
                    continue
                content = str(message.get("content") or "").strip()
                if not content:
                    continue
                source_index = message.get("index")
                dia_id = str(source_index or f"b{batch_number}.t{turn_index}.m{message_index}")
                if plan_name:
                    dia_id = f"{plan_name}/b{batch_number}.t{turn_index}.m{message_index}"
                row = {
                        "speaker": beam_role_to_speaker(message.get("role")),
                        "text": content,
                        "dia_id": dia_id,
                        "beam_batch_number": batch_number,
                        "beam_turn_number": turn_index,
                        "beam_message_number": message_index,
                        "beam_message_id": message.get("id"),
                        "beam_time_anchor": message.get("time_anchor"),
                        "beam_question_type": message.get("question_type"),
                    }
                if plan_name:
                    row["beam_plan"] = plan_name
                    row["beam_source_index"] = source_index
                session_turns.append(row)
        conversation[session_key] = session_turns
        conversation[f"{session_key}_date_time"] = first_time_anchor(batch, turns)
    return conversation


def gold_answer(item: Dict[str, Any]) -> str:
    for key in ("ideal_response", "ideal_answer", "answer", "gold_answer"):
        value = item.get(key)
        if value:
            return str(value).strip()
    rubric = item.get("rubric")
    if isinstance(rubric, list):
        return "; ".join(str(x).strip() for x in rubric if str(x).strip())
    return ""


def build_qa(
    probing_questions: Dict[str, Any],
    *,
    chat_size: str,
    chat_id: str,
    categories: Sequence[str],
    qa_per_category: int,
    max_qa_per_chat: int,
) -> List[Dict[str, Any]]:
    qa_rows: List[Dict[str, Any]] = []
    for category in categories:
        questions = probing_questions.get(category) or []
        if not isinstance(questions, list):
            continue
        selected = questions[:qa_per_category] if qa_per_category > 0 else questions
        for category_index, item in enumerate(selected):
            if not isinstance(item, dict):
                continue
            question = str(item.get("question") or "").strip()
            if not question:
                continue
            qa_rows.append(
                {
                    "qa_id": f"{chat_size}/{chat_id}/{category}/{category_index}",
                    "question_id": f"{chat_size}/{chat_id}/{category}/{category_index}",
                    "question": question,
                    "answer": gold_answer(item),
                    "category": category,
                    "question_type": category,
                    "question_date": item.get("question_date") or item.get("time_anchor") or "",
                    "rubric": item.get("rubric") or [],
                    "beam_chat_size": chat_size,
                    "beam_chat_id": chat_id,
                    "beam_category": category,
                    "beam_category_index": category_index,
                    "beam_question": item,
                }
            )
            if max_qa_per_chat > 0 and len(qa_rows) >= max_qa_per_chat:
                return qa_rows
    return qa_rows


def build_dataset(args: argparse.Namespace) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    chats_root = args.beam_root / "chats" / args.chat_size
    if not chats_root.exists():
        raise FileNotFoundError(f"Missing BEAM chats root: {chats_root}")
    categories = split_csv(args.categories) if args.categories else BEAM_CATEGORIES
    unknown_categories = [cat for cat in categories if cat not in BEAM_CATEGORIES]
    if unknown_categories:
        raise ValueError(f"Unknown BEAM categories: {unknown_categories}")

    samples: List[Dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    chat_stats: Dict[str, Dict[str, Any]] = {}
    chat_ids = parse_chat_ids(args.chat_ids)
    for chat_dir in iter_chat_dirs(chats_root, chat_ids, args.max_chats):
        chat_id = chat_dir.name
        chat_path = choose_chat_path(chat_dir, args.use_truncated_if_present)
        probing_path = chat_dir / "probing_questions" / "probing_questions.json"
        if not chat_path.exists():
            raise FileNotFoundError(f"Missing chat file: {chat_path}")
        if not probing_path.exists():
            raise FileNotFoundError(f"Missing probing questions: {probing_path}")
        chat_data = load_json(chat_path)
        probing_questions = load_json(probing_path)
        conversation = build_conversation(chat_data, turn_mode=args.turn_mode)
        qa_rows = build_qa(
            probing_questions,
            chat_size=args.chat_size,
            chat_id=chat_id,
            categories=categories,
            qa_per_category=args.qa_per_category,
            max_qa_per_chat=args.max_qa_per_chat,
        )
        if not qa_rows:
            continue
        category_counts.update(row["category"] for row in qa_rows)
        sessions = [k for k, v in conversation.items() if k.startswith("session_") and isinstance(v, list)]
        lgmem_turns = sum(len(conversation[k]) for k in sessions)
        source_messages = sum(
            1
            for batch, _ in iter_chat_batches(chat_data)
            for turn in (batch.get("turns") or [])
            if isinstance(turn, list)
            for message in turn
            if isinstance(message, dict) and str(message.get("content") or "").strip()
        )
        source_chat = chat_path.relative_to(args.beam_root).as_posix()
        source_questions = probing_path.relative_to(args.beam_root).as_posix()
        samples.append(
            {
                "sample_id": f"{args.chat_size}/{chat_id}",
                "conversation": conversation,
                "qa": qa_rows,
                "metadata": {
                    "source": "BEAM",
                    "chat_size": args.chat_size,
                    "chat_id": chat_id,
                    "source_chat": source_chat,
                    "source_questions": source_questions,
                    "use_truncated_if_present": args.use_truncated_if_present,
                    "categories": categories,
                    "qa_count": len(qa_rows),
                    "session_count": len(sessions),
                    "lgmem_turn_count": lgmem_turns,
                    "source_message_count": source_messages,
                    "turn_mode": args.turn_mode,
                },
            }
        )
        chat_stats[chat_id] = {
            "source_chat": source_chat,
            "qa_count": len(qa_rows),
            "session_count": len(sessions),
            "lgmem_turn_count": lgmem_turns,
            "source_message_count": source_messages,
            "turn_mode": args.turn_mode,
            "category_counts": dict(Counter(row["category"] for row in qa_rows)),
        }

    stats = {
        "protocol": "unified_memory_eval_beam_dataset_v1",
        "source": "official BEAM checkout",
        "chat_size": args.chat_size,
        "sample_count": len(samples),
        "qa_count": sum(len(sample["qa"]) for sample in samples),
        "categories": categories,
        "category_counts": dict(sorted(category_counts.items())),
        "qa_per_category": args.qa_per_category,
        "max_qa_per_chat": args.max_qa_per_chat,
        "max_chats": args.max_chats,
        "chat_ids": chat_ids,
        "use_truncated_if_present": args.use_truncated_if_present,
        "turn_mode": args.turn_mode,
        "chat_stats": chat_stats,
    }
    return samples, stats


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--beam-root", type=Path, help="BEAM checkout (default: external/BEAM).")
    parser.add_argument("--chat-size", "--beam-size", type=str.upper, choices=("100K", "500K", "1M", "10M"), default="100K")
    parser.add_argument("--output-dataset", type=Path, help="Default: data/beam_<size>.json.")
    parser.add_argument("--output-stats", type=Path, help="Default: data/beam_<size>_stats.json.")
    parser.add_argument("--categories", default=",".join(BEAM_CATEGORIES))
    parser.add_argument("--chat-ids", default="")
    parser.add_argument("--max-chats", type=int, default=0)
    parser.add_argument("--qa-per-category", type=int, default=0)
    parser.add_argument("--max-qa-per-chat", type=int, default=0)
    parser.add_argument("--turn-mode", choices=["message", "message_pair"], default="message_pair")
    parser.add_argument("--use-truncated-if-present", action=argparse.BooleanOptionalAction, default=True)


def execute(args: argparse.Namespace) -> None:
    dataset, stats = build_dataset(args)
    write_json(args.output_dataset, dataset)
    write_json(args.output_stats, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Saved {args.output_dataset}")
    print(f"Saved {args.output_stats}")

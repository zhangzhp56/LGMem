"""Build per-question exports for the LongMemEval and BEAM judges."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from lgmem.config import load_config
from lgmem.outputs import staged_outputs


@dataclass
class ExportOptions:
    """Settings shared by standalone export and evaluation from a generation run."""

    benchmark: str
    input: Path
    output_jsonl: Path
    summary_json: Path | None = None
    dataset: Path | None = None
    dataset_name: str | None = None
    chat_size: str = "100K"
    method: str = "lgmem"
    gen_model: str | None = None
    max_evidence_items: int = 20
    max_evidence_chars: int = 2000
    protocol: str | None = None
    answer_prompt_id: str | None = None
    judge_prompt_id: str | None = None

    def __post_init__(self):
        beam = self.benchmark == "beam"
        self.dataset_name = self.dataset_name or ("beam" + self.chat_size.lower() if beam else "longmemeval_s")
        self.protocol = self.protocol or ("unified_memory_eval_v1" if beam else "controlled_v1")
        self.answer_prompt_id = self.answer_prompt_id or ("beam_final_answer" if beam else "lgmem_longmemeval")
        self.judge_prompt_id = self.judge_prompt_id or f"{self.benchmark}_official_judge"

        config = self.input.with_name("resolved_config.yaml")
        run = load_config(config) if config.is_file() else {}
        if Path(run.get("output_path", "")).name == self.input.name:
            self.gen_model = self.gen_model or run.get("llm_model")
            if beam and not self.dataset and run.get("dataset_path"):
                path = Path(run["dataset_path"])
                self.dataset = path if path.is_absolute() else Path("configs") / path
        self.gen_model = self.gen_model or "gpt-5.6-luna"
        if beam and not self.dataset:
            self.dataset = Path("data") / f"beam_{self.chat_size.lower()}.json"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_samples(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict) and "results" in payload:
        payload = payload["results"]
    if not isinstance(payload, list):
        raise RuntimeError(f"Expected list or dict with results, got {type(payload).__name__}")
    return [item for item in payload if isinstance(item, dict)]


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"\s+", " ", text).strip()


def trim_evidence(items: Any, *, max_items: int, max_chars: int) -> List[str]:
    if not isinstance(items, list):
        return []
    out: List[str] = []
    for item in items[:max_items]:
        text = str(item)
        if max_chars > 0 and len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        out.append(text)
    return out


def build_dataset_lookup(
    dataset_path: Path,
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Dict[Tuple[str, int], Dict[str, Any]]]:
    by_qa_id: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_index: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for sample in read_samples(load_json(dataset_path)):
        sample_id = str(sample.get("sample_id") or "")
        for idx, qa in enumerate(sample.get("qa") or [], start=1):
            if not isinstance(qa, dict):
                continue
            qa_id = str(qa.get("qa_id") or qa.get("question_id") or "")
            if qa_id:
                by_qa_id[(sample_id, qa_id)] = qa
            by_index[(sample_id, idx)] = qa
    return by_qa_id, by_index


def dataset_match(
    sample_id: str,
    qa: Dict[str, Any],
    qa_index: int,
    by_qa_id: Dict[Tuple[str, str], Dict[str, Any]],
    by_index: Dict[Tuple[str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    qa_id = str(qa.get("qa_id") or qa.get("question_id") or "")
    if qa_id and (sample_id, qa_id) in by_qa_id:
        return by_qa_id[(sample_id, qa_id)]
    return by_index.get((sample_id, qa_index), {})


def convert(args: ExportOptions) -> list[dict]:
    beam = args.benchmark == "beam"
    lookup = build_dataset_lookup(args.dataset) if beam else None
    rows = []
    for sample in read_samples(load_json(args.input)):
        sample_id = str(sample.get("sample_id") or "")
        meta = sample.get("metadata") or {}
        for idx, qa in enumerate(sample.get("qa") or [], start=1):
            if not isinstance(qa, dict):
                continue
            source = dataset_match(sample_id, qa, idx, *lookup) if lookup else {}
            if beam and (not source or source.get("beam_chat_size", args.chat_size) != args.chat_size):
                raise ValueError(f"BEAM data mismatch for {sample_id}, question {idx}. Check --chat-size and --data.")
            fallback = source if beam else meta
            category = str(
                qa.get("category")
                or qa.get("question_type")
                or source.get("category")
                or fallback.get("question_type")
                or "unknown"
            )
            row = {
                "protocol": args.protocol,
                "dataset": args.dataset_name,
                "method": args.method,
                "sample_id": sample_id,
            }
            if beam:
                row.update(
                    chat_size=source.get("beam_chat_size") or meta.get("chat_size") or args.chat_size,
                    chat_id=str(
                        source.get("beam_chat_id") or meta.get("chat_id") or sample_id.split("/")[-1]
                    ),
                    qa_index=idx,
                    question_id=source.get("question_id") or qa.get("qa_id") or f"{sample_id}/{idx}",
                    qa_id=qa.get("qa_id") or source.get("qa_id"),
                    category=category,
                    question_type=category,
                    beam_category_index=source.get("beam_category_index"),
                    question_date=qa.get("question_date") or source.get("question_date") or "",
                    question=clean_text(qa.get("question") or source.get("question") or ""),
                    gold_answer=clean_text(qa.get("answer") or source.get("answer") or ""),
                )
            else:
                row.update(
                    qa_index=idx,
                    question_id=sample_id,
                    category=category,
                    question_type=category,
                    question_date=qa.get("question_date") or meta.get("question_date"),
                    question=clean_text(qa.get("question") or ""),
                    gold_answer=clean_text(
                        qa.get("answer") or qa.get("gold_answer") or qa.get("expected") or ""
                    ),
                )
            row["prediction"] = clean_text(
                qa.get("response") or qa.get("prediction") or qa.get("generated_answer") or ""
            )
            if beam:
                row["rubric"] = source.get("rubric") or qa.get("rubric") or []
                row["beam_question"] = source.get("beam_question") or {}
            row["evidence"] = trim_evidence(
                qa.get("retrieved") or qa.get("evidence") or qa.get("retrieved_evidence") or [],
                max_items=args.max_evidence_items,
                max_chars=args.max_evidence_chars,
            )
            if beam:
                row["timing"] = qa.get("timing") or {}
            row["source_result"] = args.input.name
            if beam:
                row["source_dataset"] = args.dataset.name
            row.update(
                gen_model=args.gen_model,
                answer_prompt_id=args.answer_prompt_id,
                judge_prompt_id=args.judge_prompt_id,
            )
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(args: ExportOptions) -> dict:
    rows = convert(args)
    if not rows:
        raise ValueError("No predictions to export")
    inputs = [args.input]
    summary = {"source_result": args.input.name}
    if args.benchmark == "beam":
        inputs.append(args.dataset)
        summary["source_dataset"] = args.dataset.name
    summary.update(
        output_jsonl=args.output_jsonl.name,
        protocol=args.protocol,
        dataset=args.dataset_name,
        method=args.method,
        count=len(rows),
        category_counts=dict(sorted(Counter(row["category"] for row in rows).items())),
    )
    if args.benchmark == "beam":
        counts = Counter(row["chat_id"] for row in rows)
        summary["chat_counts"] = dict(
            sorted(counts.items(), key=lambda item: int(item[0]) if item[0].isdigit() else item[0])
        )
    summary.update(
        gen_model=args.gen_model, answer_prompt_id=args.answer_prompt_id, judge_prompt_id=args.judge_prompt_id
    )
    with staged_outputs(args.output_jsonl, args.summary_json, inputs=inputs) as files:
        write_jsonl(files[args.output_jsonl], rows)
        if args.summary_json:
            files[args.summary_json].write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return summary

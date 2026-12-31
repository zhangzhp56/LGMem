"""Public LGMem engine and answer generation."""

from __future__ import annotations

import os
import re
import time
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from . import prompts
from .config import resolve_provider
from .reflection import ReflectionMixin
from .retrieval import GraphRetriever
from .temporal import (
    direct_replace_relative_time_expressions,
    inline_rewrite_relative_time_expressions,
    is_temporal_query,
    normalize_question_date,
    normalize_relative_time_expressions,
    parse_memory_date,
)
from .text import bool_config, split_sentences, token_set
from .tracking import log_chat_usage


class LGMemEngine(ReflectionMixin, GraphRetriever):
    """Index dialogue sessions and answer questions about the accumulated history."""

    def __init__(self, config: Dict[str, Any], sample_id: str, *, extractor=None):
        super().__init__(config, sample_id, extractor=extractor)
        self._configure_reflection()
        self.answer_backend = str(self.config.get("answer_backend", "heuristic") or "heuristic").strip().lower()
        self.answer_prompt_mode = str(self.config.get("answer_prompt_mode", "default") or "default").strip().lower()
        self.reflection_prompt_mode = (
            str(self.config.get("reflection_prompt_mode", "default") or "default").strip().lower()
        )
        if self.answer_prompt_mode not in prompts.SYSTEM_PROMPTS:
            raise ValueError(f"Unsupported answer prompt: {self.answer_prompt_mode}")
        if self.reflection_prompt_mode != "default":
            raise ValueError(f"Unsupported reflection prompt: {self.reflection_prompt_mode}")
        self.include_question_type_in_prompt = bool_config(
            self.config.get("include_question_type_in_prompt"),
            default=False,
        )
        self.answer_max_chars = max(80, int(self.config.get("answer_max_chars", 320)))
        self.llm_model = str(self.config.get("llm_model") or self.config.get("answer_model") or "").strip()
        raw_llm_api_key = str(self.config.get("llm_api_key") or self.config.get("answer_api_key") or "EMPTY")
        if raw_llm_api_key.startswith("@env:"):
            self.llm_api_key = os.environ.get(raw_llm_api_key[len("@env:") :], "EMPTY")
        else:
            self.llm_api_key = raw_llm_api_key
        self.llm_base_url = str(
            self.config.get("llm_base_url") or self.config.get("answer_base_url") or "http://127.0.0.1:8000/v1"
        )
        self.llm_provider = resolve_provider(
            self.config.get("llm_provider", "auto"), self.llm_base_url, self.llm_model
        )
        self.response_temperature = float(self.config.get("response_temperature", 0.0))
        self.response_max_tokens = max(1, int(self.config.get("response_max_tokens", 256) or 256))
        self.llm_max_retries = max(1, int(self.config.get("llm_max_retries", 5) or 5))
        self.llm_retry_base_seconds = max(0.0, float(self.config.get("llm_retry_base_seconds", 2.0) or 0.0))
        self.answer_context_max_chars = max(
            1000,
            int(self.config.get("answer_context_max_chars", 24000) or 24000),
        )
        self.post_retrieval_time_normalization = bool_config(
            self.config.get("post_retrieval_time_normalization"),
            default=False,
        )
        self.time_normalization_mode = (
            str(self.config.get("time_normalization_mode", "notes") or "notes").strip().lower()
        )
        self.temporal_answer_prompt = bool_config(
            self.config.get("temporal_answer_prompt"),
            default=False,
        )
        self.time_normalization_max_notes = max(
            1,
            int(self.config.get("time_normalization_max_notes", 12) or 12),
        )
        raw_temporal_keywords = self.config.get("time_normalization_query_keywords")
        if raw_temporal_keywords is None:
            raw_temporal_keywords = self.config.get("temporal_query_keywords", [])
        self.time_normalization_query_keywords = [
            str(keyword).strip().lower() for keyword in (raw_temporal_keywords or []) if str(keyword).strip()
        ]
        self._last_time_normalization_debug: Dict[str, Any] = {}
        self._last_answer_context_debug: Dict[str, Any] = {}
        self._last_numbered_evidence_context_debug: Dict[str, Any] = {}
        self._answer_client = None
        self.current_question_date_raw = ""
        self.current_question_date = ""
        self.current_question_type = ""
        self.current_response_max_tokens = self.response_max_tokens
        self.reset_qa_timing()

        valid_answer_backends = {"heuristic", "openai_compatible", "openai", "llm"}
        if self.answer_backend not in valid_answer_backends:
            raise ValueError(
                f"Unsupported answer_backend={self.answer_backend!r}. "
                f"Expected one of {sorted(valid_answer_backends)}."
            )
        if self.answer_backend in {"openai_compatible", "openai", "llm"} and not self.llm_model:
            raise ValueError("llm_model is required when answer_backend is openai_compatible.")
        if self.iterative_retrieval_enabled and not self.llm_model:
            raise ValueError("llm_model is required when iterative_retrieval_enabled=true.")

    def set_question_context(
        self,
        question_date: Any = None,
        question_type: Any = None,
        response_max_tokens: Any = None,
    ) -> None:
        self.current_question_date_raw = re.sub(r"\s+", " ", str(question_date or "").strip())
        self.current_question_date = normalize_question_date(self.current_question_date_raw)
        self.current_question_type = re.sub(r"\s+", " ", str(question_type or "").strip())
        if response_max_tokens is None or str(response_max_tokens).strip() == "":
            self.current_response_max_tokens = self.response_max_tokens
        else:
            self.current_response_max_tokens = max(1, int(response_max_tokens))

    def _question_date_prompt_line(self, *, show_missing: bool = True) -> str:
        lines = []
        if self.current_question_date:
            lines.append(f"Question date / current date: {self.current_question_date}")
            lines.append("Use this date as question-time context when relevant.")
        elif show_missing:
            lines.append("Question date / current date: unavailable.")
        if self.include_question_type_in_prompt and self.current_question_type:
            lines.append(f"Question type: {self.current_question_type}")
            lines.append("Use this type only as task-format guidance, not as evidence.")
        return "\n".join(lines)

    def _question_date_prompt_block(self) -> str:
        context = self._question_date_prompt_line(show_missing=False)
        return f"# QUESTION CONTEXT\n{context}\n\n" if context else ""

    def generate_answer(self, question: str, evidence: List[str]) -> str:
        if self.answer_backend in {"openai_compatible", "openai", "llm"}:
            return self._generate_answer_openai_compatible(question, evidence)
        return self._generate_answer_heuristic(question, evidence)

    def _generate_answer_heuristic(self, question: str, evidence: List[str]) -> str:
        if not evidence:
            return "Not enough information."
        query_tokens = token_set(question)
        best_sentence = ""
        best_score = -1.0
        for item in evidence:
            body = re.sub(r"^\[[^\]]+\]\s*", "", item.strip())
            for sentence in split_sentences(body, self.max_sentence_chars):
                sentence_tokens = token_set(sentence)
                overlap = len(query_tokens & sentence_tokens)
                score = overlap / max(1, len(query_tokens)) + 0.01 * len(sentence_tokens)
                if score > best_score:
                    best_score = score
                    best_sentence = sentence
        if not best_sentence:
            return "Not enough information."
        best_sentence = re.sub(r"^[A-Za-z0-9:.-]+\s+[A-Za-z]+:\s*", "", best_sentence).strip()
        if len(best_sentence) > self.answer_max_chars:
            return best_sentence[: self.answer_max_chars].rstrip() + " ..."
        return best_sentence

    def _get_answer_client(self):
        if self._answer_client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError("openai package is required for answer_backend=openai_compatible.") from exc
            self._answer_client = OpenAI(api_key=self.llm_api_key, base_url=self.llm_base_url)
        return self._answer_client

    def _create_chat_completion_with_retries(self, client: Any, **request: Any) -> Any:
        """Retry transient OpenAI-compatible failures without rebuilding the graph."""
        thinking = self.config.get("llm_enable_thinking")
        if thinking is not None and not isinstance(thinking, bool):
            raise ValueError("llm_enable_thinking must be a boolean")
        if self.llm_provider == "vllm" and thinking is not None:
            extra = dict(request.get("extra_body") or {})
            template = dict(extra.get("chat_template_kwargs") or {})
            extra["chat_template_kwargs"] = {**template, "enable_thinking": thinking}
            request["extra_body"] = extra
        if self.llm_provider == "openai" and thinking is False and self.llm_model.startswith("gpt-5.6-luna"):
            request.setdefault("reasoning_effort", "none")

        default_limit = "max_completion_tokens" if self.llm_provider == "openai" else "max_tokens"
        token_parameter = self.config.get("llm_token_limit_parameter", default_limit)
        if token_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError(f"Unsupported token limit parameter: {token_parameter}")
        if token_parameter == "max_completion_tokens" and "max_tokens" in request:
            request["max_completion_tokens"] = request.pop("max_tokens")
        last_error: Optional[Exception] = None
        for attempt in range(1, self.llm_max_retries + 1):
            try:
                completion = client.chat.completions.create(**request)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                # Some compatible gateways only accept the newer token limit field.
                if (
                    status == 400 and "max_tokens" in request
                    and "llm_token_limit_parameter" not in self.config
                    and "max_tokens" in str(exc) and "max_completion_tokens" in str(exc)
                    and attempt < self.llm_max_retries
                ):
                    request["max_completion_tokens"] = request.pop("max_tokens")
                    continue
                if status is not None and 400 <= status < 500 and status not in {408, 409, 429}:
                    raise
                last_error = exc
                if attempt >= self.llm_max_retries:
                    break
                delay = self.llm_retry_base_seconds * (2 ** (attempt - 1))
                print(
                    f"[LGMem] LLM request failed (attempt "
                    f"{attempt}/{self.llm_max_retries}): {exc}; retrying in {delay:.1f}s",
                    flush=True,
                )
                if delay > 0:
                    time.sleep(delay)
            else:
                return completion
        assert last_error is not None
        raise last_error

    def _extract_evidence_timestamp(self, evidence_item: str) -> Tuple[str, Optional[date]]:
        item = str(evidence_item or "")
        meta_match = re.match(r"\[([^\]]+)\]", item)
        meta = meta_match.group(1) if meta_match else ""
        timestamp_date = parse_memory_date(meta)
        if timestamp_date is not None:
            timestamp_text = re.search(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}(?:[^|]*)?", meta)
            return (
                timestamp_text.group(0).strip() if timestamp_text else timestamp_date.isoformat(),
                timestamp_date,
            )

        timestamp_date = parse_memory_date(item[:300])
        if timestamp_date is None:
            return "", None
        timestamp_text = re.search(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}(?:[^|\n]*)?", item[:300])
        return (
            timestamp_text.group(0).strip() if timestamp_text else timestamp_date.isoformat(),
            timestamp_date,
        )

    def _build_time_normalization_notes(
        self, question: str, evidence: List[str]
    ) -> Tuple[List[str], Dict[str, Any]]:
        temporal_query = is_temporal_query(
            question,
            extra_keywords=self.time_normalization_query_keywords,
        )
        debug: Dict[str, Any] = {
            "enabled": self.post_retrieval_time_normalization,
            "mode": self.time_normalization_mode,
            "temporal_query": temporal_query,
            "notes": [],
        }
        if not self.post_retrieval_time_normalization or not temporal_query:
            return [], debug

        notes: List[str] = []
        seen_notes = set()
        for evidence_index, item in enumerate(evidence, start=1):
            timestamp_text, anchor = self._extract_evidence_timestamp(item)
            if anchor is None:
                continue
            body = re.sub(r"^\[[^\]]+\]\s*", "", str(item or "").strip(), flags=re.DOTALL)
            for row in normalize_relative_time_expressions(body, anchor):
                key = (
                    evidence_index,
                    row.get("expression", "").lower(),
                    row.get("normalized_date", ""),
                )
                if key in seen_notes:
                    continue
                seen_notes.add(key)
                note = (
                    f"Evidence {evidence_index} timestamp {timestamp_text or anchor.isoformat()}: "
                    f'"{row.get("expression")}" refers to {row.get("normalized_date")}.'
                )
                notes.append(note)
                debug["notes"].append(
                    {
                        "evidence_index": evidence_index,
                        "timestamp": timestamp_text or anchor.isoformat(),
                        **row,
                    }
                )
                if len(notes) >= self.time_normalization_max_notes:
                    debug["truncated"] = True
                    return notes, debug

        debug["truncated"] = False
        return notes, debug

    def _rewrite_evidence_time_inline(self, question: str, evidence: List[str]) -> Tuple[List[str], Dict[str, Any]]:
        temporal_query = is_temporal_query(
            question,
            extra_keywords=self.time_normalization_query_keywords,
        )
        debug: Dict[str, Any] = {
            "enabled": self.post_retrieval_time_normalization,
            "mode": self.time_normalization_mode,
            "temporal_query": temporal_query,
            "rewrites": [],
        }
        if not self.post_retrieval_time_normalization or not temporal_query:
            return evidence, debug

        rewritten_evidence: List[str] = []
        for evidence_index, item in enumerate(evidence, start=1):
            item_text = str(item or "")
            timestamp_text, anchor = self._extract_evidence_timestamp(item_text)
            if anchor is None:
                rewritten_evidence.append(item_text)
                continue

            meta_match = re.match(r"^(\[[^\]]+\]\s*)(.*)$", item_text, flags=re.DOTALL)
            if meta_match:
                prefix = meta_match.group(1)
                body = meta_match.group(2)
            else:
                prefix = ""
                body = item_text

            if self.time_normalization_mode in {"direct", "direct_replace", "replace"}:
                rewritten_body, rows = direct_replace_relative_time_expressions(body, anchor)
            else:
                rewritten_body, rows = inline_rewrite_relative_time_expressions(body, anchor)
            rewritten_evidence.append(prefix + rewritten_body)
            for row in rows:
                debug["rewrites"].append(
                    {
                        "evidence_index": evidence_index,
                        "timestamp": timestamp_text or anchor.isoformat(),
                        **row,
                    }
                )

        return rewritten_evidence, debug

    def _build_answer_user_prompt(self, question: str, evidence: List[str]) -> str:
        time_notes: List[str] = []
        normalized_evidence = evidence
        question_date_block = self._question_date_prompt_block()
        if self.time_normalization_mode in {
            "inline",
            "inline_rewrite",
            "rewrite",
            "direct",
            "direct_replace",
            "replace",
        }:
            normalized_evidence, time_debug = self._rewrite_evidence_time_inline(question, evidence)
        else:
            time_notes, time_debug = self._build_time_normalization_notes(question, evidence)
        time_debug["question_date"] = {
            "raw": self.current_question_date_raw,
            "current_date": self.current_question_date,
        }
        self._last_time_normalization_debug = time_debug

        context_parts: List[str] = []
        used_chars = 0
        available_formatted: List[str] = []
        partial_last_evidence = False
        for idx, item in enumerate(normalized_evidence, start=1):
            item_text = str(item or "").strip()
            if not item_text:
                continue
            formatted = f"[{idx}]\n{item_text}"
            available_formatted.append(formatted)
        for formatted in available_formatted:
            remaining = self.answer_context_max_chars - used_chars
            if remaining <= 0:
                break
            if len(formatted) > remaining:
                formatted = formatted[:remaining].rstrip() + " ..."
                partial_last_evidence = True
            context_parts.append(formatted)
            used_chars += len(formatted)

        context = "\n\n".join(context_parts)
        self._last_answer_context_debug = {
            "budget_chars": self.answer_context_max_chars,
            "available_evidence_count": len(available_formatted),
            "included_evidence_count": len(context_parts),
            "fully_included_evidence_count": len(context_parts) - int(partial_last_evidence),
            "available_block_chars": sum(len(block) for block in available_formatted),
            "available_rendered_chars": len("\n\n".join(available_formatted)),
            "included_block_chars": used_chars,
            "included_rendered_chars": len(context),
            "partial_last_evidence": partial_last_evidence,
            "clipped": partial_last_evidence or len(context_parts) < len(available_formatted),
        }
        temporal_prompt_applied = bool(self.temporal_answer_prompt and time_debug.get("temporal_query"))
        time_debug["temporal_answer_prompt_applied"] = temporal_prompt_applied
        if self.answer_prompt_mode != "default":
            time_debug["answer_type_hint"] = self.answer_prompt_mode
        return prompts.answer_prompt(
            self.answer_prompt_mode,
            question=question,
            question_date_block=question_date_block,
            context=context,
            temporal_prompt_applied=temporal_prompt_applied,
            time_notes=time_notes,
        )

    def _answer_system_prompt(self) -> str:
        return prompts.SYSTEM_PROMPTS[self.answer_prompt_mode]

    def _generate_answer_openai_compatible(self, question: str, evidence: List[str]) -> str:
        if not evidence and self.answer_prompt_mode != "beam_final_answer":
            return "Insufficient context"
        client = self._get_answer_client()
        prompt = self._build_answer_user_prompt(question, evidence)
        cap = self.current_response_max_tokens
        retry_cap = int(self.config.get("empty_answer_retry_tokens", 0))
        caps = [cap, retry_cap] if retry_cap > cap else [cap]
        messages = [
            {"role": "system", "content": self._answer_system_prompt()},
            {"role": "user", "content": prompt},
        ]
        for limit in caps:
            started = time.perf_counter()
            try:
                response = self._create_chat_completion_with_retries(
                    client,
                    model=self.llm_model,
                    messages=messages,
                    temperature=self.response_temperature,
                    max_tokens=limit,
                )
            finally:
                self._record_qa_timing("answer_llm_seconds", time.perf_counter() - started)
            log_chat_usage(
                response,
                scope="method",
                phase="answer",
                model=self.llm_model,
                provider="openai_compatible",
                sample_id=self.sample_id,
                extra={
                    "temperature": self.response_temperature,
                    "max_tokens": limit,
                    "evidence_count": len(evidence),
                },
            )
            text = response.choices[0].message.content if response.choices else ""
            if str(text or "").strip():
                return text.strip()
        return "No response generated"


def run_lgmem(config=None, config_path=None, **overrides):
    """Compatibility entry point for callers importing from lgmem.engine."""
    from .runner import run_lgmem as run

    return run(config=config, config_path=config_path, **overrides)

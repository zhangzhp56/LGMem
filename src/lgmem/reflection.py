"""Query-local state, evidence filtering and reflective retrieval."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import prompts
from .temporal import needs_structured_fact_summary
from .text import bool_config
from .tracking import log_chat_usage


class ReflectionMixin:
    """Iterative retrieval over the graph and the engine's chat client."""

    def _configure_reflection(self):
        self.iterative_retrieval_enabled = bool_config(
            self.config.get("iterative_retrieval_enabled"),
            default=False,
        )
        self.iterative_retrieval_max_rounds = max(
            1,
            int(self.config.get("iterative_retrieval_max_rounds", 3) or 3),
        )
        self.iterative_retrieval_max_subqueries_per_round = max(
            1,
            int(self.config.get("iterative_retrieval_max_subqueries_per_round", 3) or 3),
        )
        self.iterative_retrieval_confidence_threshold = float(
            self.config.get("iterative_retrieval_confidence_threshold", 0.75)
        )
        self.iterative_retrieval_final_evidence_k = max(
            1,
            int(
                self.config.get(
                    "iterative_retrieval_final_evidence_k",
                    self.retrieve_k + self.evidence_sentence_k,
                )
                or (self.retrieve_k + self.evidence_sentence_k)
            ),
        )
        self.iterative_retrieval_preserve_initial_top_n = max(
            0,
            int(self.config.get("iterative_retrieval_preserve_initial_top_n", 5) or 0),
        )
        self.iterative_retrieval_filter_threshold = max(
            1,
            int(self.config.get("iterative_retrieval_filter_threshold", 20) or 20),
        )
        self.iterative_retrieval_filter_target_k = max(
            1,
            int(
                self.config.get(
                    "iterative_retrieval_filter_target_k",
                    self.iterative_retrieval_final_evidence_k,
                )
                or self.iterative_retrieval_final_evidence_k
            ),
        )
        self.iterative_retrieval_repeat_bonus_weight = float(
            self.config.get("iterative_retrieval_repeat_bonus_weight", 0.15)
        )
        self.iterative_retrieval_reflection_temperature = float(
            self.config.get("iterative_retrieval_reflection_temperature", 0.0)
        )
        self.iterative_retrieval_reflection_max_tokens = max(
            128,
            int(self.config.get("iterative_retrieval_reflection_max_tokens", 768) or 768),
        )
        self.iterative_retrieval_context_max_chars = max(
            1000,
            int(self.config.get("iterative_retrieval_context_max_chars", 12000) or 12000),
        )
        iterative_preview_chars_raw = self.config.get(
            "iterative_retrieval_evidence_preview_chars",
            900,
        )
        self.iterative_retrieval_evidence_preview_chars = max(
            0,
            int(iterative_preview_chars_raw if iterative_preview_chars_raw not in {None, ""} else 900),
        )
        self.iterative_retrieval_stop_on_no_new_evidence = bool_config(
            self.config.get("iterative_retrieval_stop_on_no_new_evidence"),
            default=True,
        )
        self.iterative_retrieval_block_irrelevant_enabled = bool_config(
            self.config.get("iterative_retrieval_block_irrelevant_enabled"),
            default=False,
        )
        self.iterative_retrieval_block_irrelevant_confidence_threshold = float(
            self.config.get("iterative_retrieval_block_irrelevant_confidence_threshold", 0.85)
        )
        self.iterative_retrieval_state_summary_enabled = bool_config(
            self.config.get("iterative_retrieval_state_summary_enabled"),
            default=False,
        )
        self.iterative_retrieval_include_state_in_final_answer = bool_config(
            self.config.get("iterative_retrieval_include_state_in_final_answer"),
            default=False,
        )
        self.iterative_retrieval_state_max_chars = max(
            500,
            int(self.config.get("iterative_retrieval_state_max_chars", 2500) or 2500),
        )

    @staticmethod
    def _extract_json_object_from_text(text: str) -> Dict[str, Any]:
        content = str(text or "").strip()
        if not content:
            return {}
        try:
            payload = json.loads(content)
            return payload if isinstance(payload, dict) else {}
        except Exception:
            pass

        start = content.find("{")
        if start < 0:
            return {}
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(content)):
            char = content[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        payload = json.loads(content[start : index + 1])
                        return payload if isinstance(payload, dict) else {}
                    except Exception:
                        return {}
        return {}

    @staticmethod
    def _normalize_query_key(query: str) -> str:
        return re.sub(r"\s+", " ", str(query or "").strip().lower())

    @staticmethod
    def _evidence_key(evidence_item: str) -> str:
        text = str(evidence_item or "").strip()
        meta_match = re.match(r"^\[([^\]]+)\]", text)
        if meta_match:
            parts = [part.strip() for part in meta_match.group(1).split("|")]
            if parts and parts[0] == "SUPPORTING_SENTENCE" and len(parts) > 1 and parts[1]:
                return f"sentence::{parts[1]}"
            if parts and parts[0]:
                return f"segment::{parts[0]}"
        body = re.sub(r"^\[[^\]]+\]\s*", "", text, flags=re.DOTALL)
        normalized = re.sub(r"\s+", " ", body.lower()).strip()
        return f"text::{normalized[:500]}"

    @staticmethod
    def _evidence_body_preview(evidence_item: str, max_chars: int = 900) -> str:
        text = re.sub(r"\s+", " ", str(evidence_item or "").strip())
        if max_chars <= 0:
            return text
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + " ..."

    def _numbered_evidence_context(self, evidence: Sequence[str]) -> str:
        parts: List[str] = []
        used_chars = 0
        evidence_id_by_index = {
            str(index): self._evidence_key(item) for index, item in enumerate(evidence, start=1)
        }
        available_blocks = [
            f"[{index}] {self._evidence_body_preview(item, max_chars=self.iterative_retrieval_evidence_preview_chars)}"
            for index, item in enumerate(evidence, start=1)
        ]
        partial_last_evidence = False
        for block in available_blocks:
            remaining = self.iterative_retrieval_context_max_chars - used_chars
            if remaining <= 0:
                break
            if len(block) > remaining:
                block = block[:remaining].rstrip() + " ..."
                partial_last_evidence = True
            parts.append(block)
            used_chars += len(block)
        context = "\n\n".join(parts)
        self._last_numbered_evidence_context_debug = {
            "budget_chars": self.iterative_retrieval_context_max_chars,
            "preview_chars": self.iterative_retrieval_evidence_preview_chars,
            "available_evidence_count": len(available_blocks),
            "included_evidence_count": len(parts),
            "fully_included_evidence_count": len(parts) - int(partial_last_evidence),
            "available_block_chars": sum(len(block) for block in available_blocks),
            "available_rendered_chars": len("\n\n".join(available_blocks)),
            "included_block_chars": used_chars,
            "included_rendered_chars": len(context),
            "partial_last_evidence": partial_last_evidence,
            "clipped": partial_last_evidence or len(parts) < len(available_blocks),
            "evidence_id_by_index": evidence_id_by_index,
        }
        return context

    def _call_iterative_json_untimed(self, prompt: str, *, max_tokens: Optional[int] = None) -> Dict[str, Any]:
        client = self._get_answer_client()
        request = {
            "model": self.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict JSON assistant for retrieval planning. Return only one valid JSON object."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.iterative_retrieval_reflection_temperature,
            "max_tokens": max_tokens or self.iterative_retrieval_reflection_max_tokens,
        }
        try:
            completion = self._create_chat_completion_with_retries(
                client,
                **request,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            message = str(exc).lower()
            if "response_format" not in message and "json_object" not in message:
                raise
            completion = self._create_chat_completion_with_retries(client, **request)
        log_chat_usage(
            completion,
            scope="method",
            phase="retrieve_reflect",
            model=self.llm_model,
            provider="openai_compatible",
            sample_id=self.sample_id,
            extra={
                "temperature": self.iterative_retrieval_reflection_temperature,
                "max_tokens": request.get("max_tokens"),
                "response_format": "json_object",
            },
        )
        content = completion.choices[0].message.content if completion.choices else ""
        return self._extract_json_object_from_text(str(content or ""))

    def _call_iterative_json(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        timing_phase: str = "reflection",
    ) -> Dict[str, Any]:
        timing_key = (
            "evidence_filter_llm_seconds" if timing_phase == "evidence_filter" else "reflection_llm_seconds"
        )
        started = time.perf_counter()
        try:
            return self._call_iterative_json_untimed(prompt, max_tokens=max_tokens)
        finally:
            self._record_qa_timing(timing_key, time.perf_counter() - started)

    @staticmethod
    def _coerce_index_list(value: Any, upper_bound: int) -> List[int]:
        if not isinstance(value, list):
            return []
        indices: List[int] = []
        seen = set()
        for item in value:
            try:
                index = int(item)
            except Exception:
                continue
            if index < 1 or index > upper_bound or index in seen:
                continue
            seen.add(index)
            indices.append(index)
        return indices

    @staticmethod
    def _coerce_float_by_index_map(value: Any, upper_bound: int, default: float = 1.0) -> Dict[int, float]:
        output: Dict[int, float] = {}
        if isinstance(value, dict):
            iterable = value.items()
        elif isinstance(value, list):
            iterable = []
            for item in value:
                if isinstance(item, dict):
                    index = item.get("index", item.get("evidence_index", item.get("id")))
                    confidence = item.get("confidence", item.get("score", default))
                    iterable.append((index, confidence))
        else:
            iterable = []
        for raw_index, raw_confidence in iterable:
            try:
                index = int(raw_index)
            except Exception:
                continue
            if index < 1 or index > upper_bound:
                continue
            try:
                confidence = float(raw_confidence)
            except Exception:
                confidence = default
            output[index] = max(0.0, min(1.0, confidence))
        return output

    def _evidence_ids_from_indices(self, value: Any, evidence: Sequence[str]) -> List[str]:
        indices = self._coerce_index_list(value, len(evidence))
        return [self._evidence_key(evidence[index - 1]) for index in indices]

    def _clean_known_facts(self, value: Any, evidence: Sequence[str]) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        facts: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict):
                fact = re.sub(r"\s+", " ", str(item.get("fact", "") or "").strip())
                evidence_ids = self._evidence_ids_from_indices(item.get("evidence_indices"), evidence)
                answer_relevance = str(item.get("answer_relevance", "") or "").strip().lower()
            else:
                fact = re.sub(r"\s+", " ", str(item or "").strip())
                evidence_ids = []
                answer_relevance = ""
            if not fact:
                continue
            facts.append(
                {
                    "fact": fact[:700].rstrip(),
                    "evidence_ids": evidence_ids,
                    "answer_relevance": answer_relevance or "unknown",
                }
            )
            if len(facts) >= 12:
                break
        return facts

    def _clean_structured_facts(self, value: Any, evidence: Sequence[str]) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        facts: List[Dict[str, Any]] = []
        seen = set()
        for item in value:
            if not isinstance(item, dict):
                continue
            date_text = re.sub(r"\s+", " ", str(item.get("date", "") or "").strip())[:40]
            event_or_item = re.sub(r"\s+", " ", str(item.get("event_or_item", "") or "").strip())[:500]
            value_text = re.sub(r"\s+", " ", str(item.get("value", "") or "").strip())[:160]
            relevance = str(item.get("relevance", "") or "").strip().lower()
            evidence_ids = self._evidence_ids_from_indices(item.get("evidence_indices"), evidence)
            if not event_or_item and not value_text:
                continue
            key = (date_text.lower(), event_or_item.lower(), value_text.lower())
            if key in seen:
                continue
            seen.add(key)
            facts.append(
                {
                    "date": date_text,
                    "event_or_item": event_or_item,
                    "value": value_text,
                    "evidence_ids": evidence_ids,
                    "relevance": relevance or "unknown",
                }
            )
            if len(facts) >= 16:
                break
        return facts

    def _format_retrieval_state_for_prompt(self, state: Optional[Dict[str, Any]]) -> str:
        if not state:
            return "None yet."
        payload = {
            "draft_answer": state.get("draft_answer", ""),
            "known_facts": state.get("known_facts", []),
            "structured_facts": state.get("structured_facts", []),
            "missing_information": state.get("missing_information", []),
            "blocked_evidence_count": state.get("blocked_evidence_count", 0),
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if len(text) > self.iterative_retrieval_state_max_chars:
            text = text[: self.iterative_retrieval_state_max_chars].rstrip() + " ..."
        return text

    def _format_retrieval_state_evidence(self, state: Optional[Dict[str, Any]]) -> Optional[str]:
        if not state:
            return None
        lines = [
            "[RETRIEVAL_STATE | derived summary | use as guidance, not original evidence]",
            "This block is generated from retrieved evidence. The final answer must still be supported by original evidence below.",
        ]
        if self.current_question_date:
            lines.append(f"Question date / current date: {self.current_question_date}")
        draft = re.sub(r"\s+", " ", str(state.get("draft_answer", "") or "").strip())
        if draft:
            lines.append(f"Draft answer: {draft}")
        known_facts = state.get("known_facts", []) or []
        if known_facts:
            lines.append("Known facts:")
            for fact in known_facts[:10]:
                if isinstance(fact, dict):
                    fact_text = re.sub(r"\s+", " ", str(fact.get("fact", "") or "").strip())
                    evidence_ids = fact.get("evidence_ids", [])
                    suffix = f" evidence_ids={evidence_ids}" if evidence_ids else ""
                    if fact_text:
                        lines.append(f"- {fact_text}{suffix}")
        structured_facts = state.get("structured_facts", []) or []
        if structured_facts:
            lines.append("Structured facts:")
            for fact in structured_facts[:12]:
                if not isinstance(fact, dict):
                    continue
                date_text = re.sub(r"\s+", " ", str(fact.get("date", "") or "").strip())
                event_or_item = re.sub(r"\s+", " ", str(fact.get("event_or_item", "") or "").strip())
                value_text = re.sub(r"\s+", " ", str(fact.get("value", "") or "").strip())
                evidence_ids = fact.get("evidence_ids", [])
                parts = []
                if date_text:
                    parts.append(f"date={date_text}")
                if event_or_item:
                    parts.append(f"event_or_item={event_or_item}")
                if value_text:
                    parts.append(f"value={value_text}")
                if evidence_ids:
                    parts.append(f"evidence_ids={evidence_ids}")
                if parts:
                    lines.append("- " + "; ".join(parts))
        missing = state.get("missing_information", []) or []
        if missing:
            lines.append("Missing or uncertain information:")
            for item in missing[:8]:
                text = re.sub(r"\s+", " ", str(item or "").strip())
                if text:
                    lines.append(f"- {text}")
        text = "\n".join(lines)
        if len(text) > self.iterative_retrieval_state_max_chars:
            text = text[: self.iterative_retrieval_state_max_chars].rstrip() + " ..."
        return text

    def _merge_retrieval_state(
        self,
        previous_state: Optional[Dict[str, Any]],
        reflection: Dict[str, Any],
        *,
        blocked_evidence_count: int,
    ) -> Dict[str, Any]:
        previous_state = previous_state or {}
        draft_answer = str(reflection.get("draft_answer", "") or "").strip() or str(
            previous_state.get("draft_answer", "") or ""
        )
        known_facts: List[Dict[str, Any]] = []
        seen_facts = set()
        for source in [previous_state.get("known_facts", []), reflection.get("known_facts", [])]:
            for fact in source or []:
                if not isinstance(fact, dict):
                    continue
                fact_text = re.sub(r"\s+", " ", str(fact.get("fact", "") or "").strip())
                if not fact_text:
                    continue
                key = fact_text.lower()
                if key in seen_facts:
                    continue
                seen_facts.add(key)
                known_facts.append(
                    {
                        "fact": fact_text,
                        "evidence_ids": fact.get("evidence_ids", []),
                        "answer_relevance": fact.get("answer_relevance", "unknown"),
                    }
                )
                if len(known_facts) >= 12:
                    break
        structured_facts: List[Dict[str, Any]] = []
        seen_structured = set()
        for source in [previous_state.get("structured_facts", []), reflection.get("structured_facts", [])]:
            for fact in source or []:
                if not isinstance(fact, dict):
                    continue
                date_text = re.sub(r"\s+", " ", str(fact.get("date", "") or "").strip())
                event_or_item = re.sub(r"\s+", " ", str(fact.get("event_or_item", "") or "").strip())
                value_text = re.sub(r"\s+", " ", str(fact.get("value", "") or "").strip())
                if not event_or_item and not value_text:
                    continue
                key = (date_text.lower(), event_or_item.lower(), value_text.lower())
                if key in seen_structured:
                    continue
                seen_structured.add(key)
                structured_facts.append(
                    {
                        "date": date_text,
                        "event_or_item": event_or_item,
                        "value": value_text,
                        "evidence_ids": fact.get("evidence_ids", []),
                        "relevance": fact.get("relevance", "unknown"),
                    }
                )
                if len(structured_facts) >= 16:
                    break
        missing = reflection.get("missing_information", []) or previous_state.get("missing_information", []) or []
        return {
            "draft_answer": draft_answer,
            "known_facts": known_facts,
            "structured_facts": structured_facts,
            "missing_information": missing[:12],
            "blocked_evidence_count": blocked_evidence_count,
        }

    def _reflect_evidence(
        self,
        *,
        question: str,
        evidence: Sequence[str],
        previous_queries: Sequence[str],
        round_index: int,
        previous_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        evidence_context = self._numbered_evidence_context(evidence)
        context_debug = dict(self._last_numbered_evidence_context_debug)
        structured_facts_enabled = needs_structured_fact_summary(question)
        prompt = prompts.reflection_prompt(
            question=question,
            question_date_context=self._question_date_prompt_line(),
            state_context=self._format_retrieval_state_for_prompt(previous_state),
            previous_queries=previous_queries,
            evidence_context=evidence_context,
            structured_facts_enabled=structured_facts_enabled,
            max_subqueries=self.iterative_retrieval_max_subqueries_per_round,
        )
        try:
            raw = self._call_iterative_json(prompt)
            error = None
        except Exception as exc:
            raw = {}
            error = repr(exc)

        confidence = 0.0
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.0))))
        except Exception:
            confidence = 0.0
        can_answer_raw = bool_config(raw.get("can_answer"), default=False)
        can_answer = bool(can_answer_raw and confidence >= self.iterative_retrieval_confidence_threshold)

        previous_query_keys = {self._normalize_query_key(query) for query in previous_queries}
        subqueries: List[str] = []
        for item in raw.get("subqueries", []) if isinstance(raw.get("subqueries"), list) else []:
            query = re.sub(r"\s+", " ", str(item or "").strip())
            if not query:
                continue
            query_key = self._normalize_query_key(query)
            if not query_key or query_key in previous_query_keys:
                continue
            previous_query_keys.add(query_key)
            subqueries.append(query)
            if len(subqueries) >= self.iterative_retrieval_max_subqueries_per_round:
                break

        evidence_count = len(evidence)
        irrelevant_indices = self._coerce_index_list(
            raw.get("irrelevant_evidence_indices"),
            evidence_count,
        )
        irrelevant_confidence = self._coerce_float_by_index_map(
            raw.get("irrelevant_evidence_confidence"),
            evidence_count,
            default=1.0,
        )
        for index in irrelevant_indices:
            irrelevant_confidence.setdefault(index, 1.0)
        return {
            "round": round_index,
            "reflection_prompt_mode": self.reflection_prompt_mode,
            "can_answer": can_answer,
            "raw_can_answer": can_answer_raw,
            "confidence": confidence,
            "draft_answer": re.sub(r"\s+", " ", str(raw.get("draft_answer", "") or "").strip())[:700],
            "known_facts": self._clean_known_facts(raw.get("known_facts"), evidence),
            "structured_facts": self._clean_structured_facts(raw.get("structured_facts"), evidence)
            if structured_facts_enabled
            else [],
            "structured_facts_enabled": structured_facts_enabled,
            "missing_information": [
                str(item).strip() for item in raw.get("missing_information", []) if str(item).strip()
            ]
            if isinstance(raw.get("missing_information"), list)
            else [],
            "subqueries": subqueries,
            "directly_relevant_evidence_indices": self._coerce_index_list(
                raw.get("directly_relevant_evidence_indices"),
                evidence_count,
            ),
            "possibly_relevant_evidence_indices": self._coerce_index_list(
                raw.get("possibly_relevant_evidence_indices"),
                evidence_count,
            ),
            "irrelevant_evidence_indices": irrelevant_indices,
            "irrelevant_evidence_confidence": {str(k): v for k, v in irrelevant_confidence.items()},
            "rationale": str(raw.get("rationale", "") or "").strip(),
            "error": error,
            "context_debug": context_debug,
        }

    def _apply_iterative_irrelevant_blocks(
        self,
        *,
        evidence: Sequence[str],
        reflection: Dict[str, Any],
        pool: Dict[str, Dict[str, Any]],
        blocked_evidence: Dict[str, Dict[str, Any]],
        round_index: int,
    ) -> Dict[str, Any]:
        if not self.iterative_retrieval_block_irrelevant_enabled:
            return {"enabled": False, "blocked_count": 0, "blocked_keys": []}

        direct = set(reflection.get("directly_relevant_evidence_indices", []) or [])
        possible = set(reflection.get("possibly_relevant_evidence_indices", []) or [])
        irrelevant = set(reflection.get("irrelevant_evidence_indices", []) or [])
        confidence_map = {}
        for key, value in (reflection.get("irrelevant_evidence_confidence", {}) or {}).items():
            try:
                confidence_map[int(key)] = float(value)
            except Exception:
                continue

        blocked_keys: List[str] = []
        for index in sorted(irrelevant):
            if index in direct or index in possible:
                continue
            if index < 1 or index > len(evidence):
                continue
            confidence = max(0.0, min(1.0, float(confidence_map.get(index, 1.0))))
            if confidence < self.iterative_retrieval_block_irrelevant_confidence_threshold:
                continue
            evidence_item = evidence[index - 1]
            evidence_key = self._evidence_key(evidence_item)
            if evidence_key not in blocked_evidence:
                blocked_evidence[evidence_key] = {
                    "key": evidence_key,
                    "blocked_round": round_index,
                    "confidence": confidence,
                    "reason": reflection.get("rationale", ""),
                    "preview": self._evidence_body_preview(evidence_item, max_chars=300),
                }
            pool.pop(evidence_key, None)
            blocked_keys.append(evidence_key)

        return {
            "enabled": True,
            "blocked_count": len(blocked_keys),
            "blocked_keys": blocked_keys,
            "blocked_total": len(blocked_evidence),
        }

    def _add_iterative_evidence_hits(
        self,
        pool: Dict[str, Dict[str, Any]],
        evidence: Sequence[str],
        *,
        query: str,
        round_index: int,
        source: str,
        blocked_evidence: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, int]:
        new_count = 0
        repeated_count = 0
        blocked_skip_count = 0
        for rank, item in enumerate(evidence, start=1):
            key = self._evidence_key(item)
            if blocked_evidence is not None and key in blocked_evidence:
                blocked_skip_count += 1
                continue
            rank_score = 1.0 / max(1, rank)
            if key not in pool:
                pool[key] = {
                    "key": key,
                    "text": str(item),
                    "hit_count": 0,
                    "queries": [],
                    "rounds": [],
                    "sources": [],
                    "first_round": round_index,
                    "first_rank": rank,
                    "best_rank": rank,
                    "best_rank_score": rank_score,
                    "initial_rank": rank if round_index == 1 and source == "original" else None,
                }
                new_count += 1
            else:
                repeated_count += 1
            entry = pool[key]
            entry["hit_count"] = int(entry.get("hit_count", 0)) + 1
            if query not in entry["queries"]:
                entry["queries"].append(query)
            if round_index not in entry["rounds"]:
                entry["rounds"].append(round_index)
            if source not in entry["sources"]:
                entry["sources"].append(source)
            if rank_score > float(entry.get("best_rank_score", 0.0)):
                entry["best_rank_score"] = rank_score
                entry["best_rank"] = rank
                entry["text"] = str(item)
            if entry.get("initial_rank") is None and round_index == 1 and source == "original":
                entry["initial_rank"] = rank
        return {
            "new_count": new_count,
            "repeated_count": repeated_count,
            "blocked_skip_count": blocked_skip_count,
        }

    def _score_iterative_evidence_entry(self, entry: Dict[str, Any]) -> float:
        hit_count = max(1, int(entry.get("hit_count", 1) or 1))
        return float(entry.get("best_rank_score", 0.0)) + (
            self.iterative_retrieval_repeat_bonus_weight * math.log(hit_count)
        )

    def _select_iterative_evidence(
        self,
        pool: Dict[str, Dict[str, Any]],
        *,
        keep_keys: Optional[set[str]] = None,
        limit: Optional[int] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        limit = max(1, int(limit or self.iterative_retrieval_final_evidence_k))
        keep_keys = keep_keys or set()
        entries = list(pool.values())
        if keep_keys:
            filtered_entries = [entry for entry in entries if entry.get("key") in keep_keys]
            if filtered_entries:
                entries = filtered_entries
        for entry in entries:
            entry["fusion_score"] = self._score_iterative_evidence_entry(entry)

        preserved = [
            entry
            for entry in entries
            if entry.get("initial_rank") is not None
            and int(entry.get("initial_rank") or 10**9) <= self.iterative_retrieval_preserve_initial_top_n
        ]
        forced = [
            entry for entry in entries if entry["key"] in keep_keys or int(entry.get("hit_count", 1) or 1) > 1
        ]
        selected_by_key: Dict[str, Dict[str, Any]] = {}
        for entry in sorted(
            preserved + forced,
            key=lambda row: (
                int(row.get("initial_rank") or 10**9),
                -float(row.get("fusion_score", 0.0)),
            ),
        ):
            selected_by_key.setdefault(entry["key"], entry)

        remaining = [
            entry
            for entry in entries
            if entry["key"] not in selected_by_key and (not keep_keys or entry["key"] in keep_keys)
        ]
        if not remaining and not keep_keys:
            remaining = [entry for entry in entries if entry["key"] not in selected_by_key]

        remaining.sort(
            key=lambda row: (
                -float(row.get("fusion_score", 0.0)),
                int(row.get("first_round", 10**9)),
                int(row.get("best_rank", 10**9)),
            )
        )
        for entry in remaining:
            if len(selected_by_key) >= limit:
                break
            selected_by_key.setdefault(entry["key"], entry)

        selected = list(selected_by_key.values())[:limit]
        selected.sort(
            key=lambda row: (
                -float(row.get("fusion_score", 0.0)),
                int(row.get("initial_rank") or 10**9),
                int(row.get("first_round", 10**9)),
                int(row.get("best_rank", 10**9)),
            )
        )
        evidence = [str(entry.get("text", "")) for entry in selected if str(entry.get("text", "")).strip()]
        rows = [
            {
                "key": entry.get("key"),
                "hit_count": int(entry.get("hit_count", 0) or 0),
                "fusion_score": float(entry.get("fusion_score", 0.0)),
                "best_rank": int(entry.get("best_rank", 0) or 0),
                "first_round": int(entry.get("first_round", 0) or 0),
                "initial_rank": entry.get("initial_rank"),
                "queries": list(entry.get("queries", [])),
                "preview": self._evidence_body_preview(str(entry.get("text", "")), max_chars=300),
            }
            for entry in selected
        ]
        return evidence, rows

    def _llm_filter_iterative_evidence(
        self,
        *,
        question: str,
        evidence: Sequence[str],
        protected_indices: Sequence[int],
    ) -> Dict[str, Any]:
        evidence_context = self._numbered_evidence_context(evidence)
        context_debug = dict(self._last_numbered_evidence_context_debug)
        target_k = min(len(evidence), self.iterative_retrieval_filter_target_k)
        prompt = prompts.filter_prompt(
            question=question,
            protected_indices=protected_indices,
            evidence_context=evidence_context,
            target_k=target_k,
        )
        try:
            raw = self._call_iterative_json(
                prompt,
                max_tokens=self.iterative_retrieval_reflection_max_tokens,
                timing_phase="evidence_filter",
            )
            error = None
        except Exception as exc:
            raw = {}
            error = repr(exc)
        keep = self._coerce_index_list(raw.get("keep_evidence_indices"), len(evidence))
        protected_set = {
            index for index in protected_indices if isinstance(index, int) and 1 <= index <= len(evidence)
        }
        keep_set = set(keep) | protected_set
        if not keep_set:
            keep_set = set(range(1, min(len(evidence), target_k) + 1))
        keep_sorted = sorted(protected_set)
        for index in sorted(keep_set):
            if index in protected_set:
                continue
            if len(keep_sorted) >= max(target_k, len(protected_set)):
                break
            keep_sorted.append(index)
        keep_sorted = sorted(keep_sorted)
        return {
            "keep_evidence_indices": keep_sorted,
            "remove_evidence_indices": self._coerce_index_list(raw.get("remove_evidence_indices"), len(evidence)),
            "rationale": str(raw.get("rationale", "") or "").strip(),
            "error": error,
            "context_debug": context_debug,
        }

    def _summarize_subquery_diagnostics(self, diagnostics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "seed_entities": diagnostics.get("seed_entities", {}),
            "activated_entity_count": diagnostics.get("activated_entity_count", 0),
            "activated_sentence_count": diagnostics.get("activated_sentence_count", 0),
            "top_segments": (diagnostics.get("top_segments", []) or [])[:5],
            "top_supporting_sentences": (diagnostics.get("top_supporting_sentences", []) or [])[:5],
            "seed_debug": diagnostics.get("seed_debug", {}),
        }

    def retrieve_iterative(self, question: str) -> Tuple[List[str], Dict[str, Any]]:
        """Reflective iterative retrieval wrapper.

        The base retrieve() method is intentionally unchanged. This wrapper calls
        retrieve() with the original question and later subqueries, then fuses and
        filters evidence before final answer generation.
        """

        pool: Dict[str, Dict[str, Any]] = {}
        blocked_evidence: Dict[str, Dict[str, Any]] = {}
        retrieval_state: Optional[Dict[str, Any]] = None
        previous_queries: List[str] = []
        round_records: List[Dict[str, Any]] = []
        final_keep_keys: Optional[set[str]] = None

        initial_retrieved, initial_diagnostics = self.retrieve(question)
        previous_queries.append(question)
        initial_add_stats = self._add_iterative_evidence_hits(
            pool,
            initial_retrieved,
            query=question,
            round_index=1,
            source="original",
            blocked_evidence=blocked_evidence,
        )
        current_evidence, selected_rows = self._select_iterative_evidence(pool)
        reflection = self._reflect_evidence(
            question=question,
            evidence=current_evidence,
            previous_queries=previous_queries,
            round_index=1,
            previous_state=retrieval_state,
        )
        block_record = self._apply_iterative_irrelevant_blocks(
            evidence=current_evidence,
            reflection=reflection,
            pool=pool,
            blocked_evidence=blocked_evidence,
            round_index=1,
        )
        if block_record.get("blocked_count"):
            current_evidence, selected_rows = self._select_iterative_evidence(pool)
        if self.iterative_retrieval_state_summary_enabled:
            retrieval_state = self._merge_retrieval_state(
                retrieval_state,
                reflection,
                blocked_evidence_count=len(blocked_evidence),
            )
        round_records.append(
            {
                "round": 1,
                "queries": [question],
                "retrieved_count": len(initial_retrieved),
                "new_evidence_count": initial_add_stats.get("new_count", 0),
                "repeated_evidence_count": initial_add_stats.get("repeated_count", 0),
                "blocked_skip_count": initial_add_stats.get("blocked_skip_count", 0),
                "blocked": block_record,
                "pool_size": len(pool),
                "selected_evidence_count": len(current_evidence),
                "reflection": reflection,
                "retrieval_state": retrieval_state,
                "base_retrieval": self._summarize_subquery_diagnostics(initial_diagnostics),
            }
        )
        pending_queries = list(reflection.get("subqueries", []))
        stopped_reason = "can_answer" if reflection.get("can_answer") else ""

        for round_index in range(2, self.iterative_retrieval_max_rounds + 1):
            if stopped_reason:
                break
            round_queries: List[str] = []
            seen_query_keys = {self._normalize_query_key(query) for query in previous_queries}
            for query in pending_queries:
                query = re.sub(r"\s+", " ", str(query or "").strip())
                query_key = self._normalize_query_key(query)
                if not query or not query_key or query_key in seen_query_keys:
                    continue
                seen_query_keys.add(query_key)
                round_queries.append(query)
                if len(round_queries) >= self.iterative_retrieval_max_subqueries_per_round:
                    break
            if not round_queries:
                stopped_reason = "no_new_subqueries"
                break

            before_size = len(pool)
            query_records: List[Dict[str, Any]] = []
            round_add_new = 0
            round_add_repeated = 0
            round_blocked_skips = 0
            for subquery in round_queries:
                sub_retrieved, sub_diagnostics = self.retrieve(subquery)
                previous_queries.append(subquery)
                add_stats = self._add_iterative_evidence_hits(
                    pool,
                    sub_retrieved,
                    query=subquery,
                    round_index=round_index,
                    source="subquery",
                    blocked_evidence=blocked_evidence,
                )
                round_add_new += add_stats.get("new_count", 0)
                round_add_repeated += add_stats.get("repeated_count", 0)
                round_blocked_skips += add_stats.get("blocked_skip_count", 0)
                query_records.append(
                    {
                        "query": subquery,
                        "retrieved_count": len(sub_retrieved),
                        "new_evidence_count": add_stats.get("new_count", 0),
                        "repeated_evidence_count": add_stats.get("repeated_count", 0),
                        "blocked_skip_count": add_stats.get("blocked_skip_count", 0),
                        "retrieval": self._summarize_subquery_diagnostics(sub_diagnostics),
                    }
                )

            new_count = len(pool) - before_size
            current_evidence, selected_rows = self._select_iterative_evidence(pool)
            filter_record: Dict[str, Any] = {"applied": False}
            keep_keys: Optional[set[str]] = None
            if len(pool) > self.iterative_retrieval_filter_threshold:
                key_by_index = [self._evidence_key(item) for item in current_evidence]
                protected_indices = [
                    index
                    for index, key in enumerate(key_by_index, start=1)
                    if pool.get(key, {}).get("initial_rank") is not None
                    and int(pool[key].get("initial_rank") or 10**9)
                    <= self.iterative_retrieval_preserve_initial_top_n
                ]
                protected_indices.extend(
                    index
                    for index, key in enumerate(key_by_index, start=1)
                    if int(pool.get(key, {}).get("hit_count", 1) or 1) > 1
                )
                protected_indices = sorted(set(protected_indices))
                filter_record = self._llm_filter_iterative_evidence(
                    question=question,
                    evidence=current_evidence,
                    protected_indices=protected_indices,
                )
                filter_record["applied"] = True
                keep_indices = filter_record.get("keep_evidence_indices", [])
                keep_keys = {
                    key_by_index[index - 1]
                    for index in keep_indices
                    if isinstance(index, int) and 1 <= index <= len(key_by_index)
                }
                final_keep_keys = set(keep_keys)
                current_evidence, selected_rows = self._select_iterative_evidence(
                    pool,
                    keep_keys=keep_keys,
                    limit=self.iterative_retrieval_filter_target_k,
                )

            reflection = self._reflect_evidence(
                question=question,
                evidence=current_evidence,
                previous_queries=previous_queries,
                round_index=round_index,
                previous_state=retrieval_state,
            )
            block_record = self._apply_iterative_irrelevant_blocks(
                evidence=current_evidence,
                reflection=reflection,
                pool=pool,
                blocked_evidence=blocked_evidence,
                round_index=round_index,
            )
            if block_record.get("blocked_count"):
                current_evidence, selected_rows = self._select_iterative_evidence(
                    pool,
                    keep_keys=keep_keys,
                    limit=self.iterative_retrieval_filter_target_k if keep_keys else None,
                )
            if self.iterative_retrieval_state_summary_enabled:
                retrieval_state = self._merge_retrieval_state(
                    retrieval_state,
                    reflection,
                    blocked_evidence_count=len(blocked_evidence),
                )
            round_records.append(
                {
                    "round": round_index,
                    "queries": round_queries,
                    "query_records": query_records,
                    "new_evidence_count": new_count,
                    "added_new_evidence_count": round_add_new,
                    "added_repeated_evidence_count": round_add_repeated,
                    "blocked_skip_count": round_blocked_skips,
                    "blocked": block_record,
                    "pool_size": len(pool),
                    "selected_evidence_count": len(current_evidence),
                    "filter": filter_record,
                    "reflection": reflection,
                    "retrieval_state": retrieval_state,
                }
            )

            if reflection.get("can_answer"):
                stopped_reason = "can_answer"
                break
            if self.iterative_retrieval_stop_on_no_new_evidence and new_count <= 0:
                stopped_reason = "no_new_evidence"
                break
            pending_queries = list(reflection.get("subqueries", []))

        if not stopped_reason:
            stopped_reason = "max_rounds"

        final_evidence, final_rows = self._select_iterative_evidence(pool, keep_keys=final_keep_keys)
        retrieval_state_evidence = None
        if (
            self.iterative_retrieval_state_summary_enabled
            and self.iterative_retrieval_include_state_in_final_answer
        ):
            retrieval_state_evidence = self._format_retrieval_state_evidence(retrieval_state)
            if retrieval_state_evidence:
                final_evidence = [retrieval_state_evidence, *final_evidence]
        diagnostics = dict(initial_diagnostics)
        diagnostics["iterative_retrieval"] = {
            "enabled": True,
            "reflection_prompt_mode": self.reflection_prompt_mode,
            "state_summary_enabled": self.iterative_retrieval_state_summary_enabled,
            "include_state_in_final_answer": self.iterative_retrieval_include_state_in_final_answer,
            "block_irrelevant_enabled": self.iterative_retrieval_block_irrelevant_enabled,
            "block_irrelevant_confidence_threshold": self.iterative_retrieval_block_irrelevant_confidence_threshold,
            "max_rounds": self.iterative_retrieval_max_rounds,
            "confidence_threshold": self.iterative_retrieval_confidence_threshold,
            "final_evidence_k": self.iterative_retrieval_final_evidence_k,
            "preserve_initial_top_n": self.iterative_retrieval_preserve_initial_top_n,
            "filter_threshold": self.iterative_retrieval_filter_threshold,
            "filter_target_k": self.iterative_retrieval_filter_target_k,
            "repeat_bonus_weight": self.iterative_retrieval_repeat_bonus_weight,
            "stop_reason": stopped_reason,
            "query_count": len(previous_queries),
            "pool_size": len(pool),
            "blocked_evidence_count": len(blocked_evidence),
            "final_evidence_count": len(final_evidence),
            "repeated_evidence_count": sum(1 for entry in pool.values() if int(entry.get("hit_count", 1) or 1) > 1),
            "rounds": round_records,
            "final_retrieval_state": retrieval_state,
            "blocked_evidence_rows": list(blocked_evidence.values())[:50],
            "final_evidence_rows": final_rows,
        }
        return final_evidence, diagnostics

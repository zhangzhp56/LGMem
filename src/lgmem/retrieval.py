"""Anchor activation, local propagation, segment ranking and evidence formatting."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .graph import GraphMemory
from .text import (
    anchor_display_text,
    anchor_type,
    bool_config,
    candidate_acronym_keys,
    cosine_counter,
    dedupe_preserve_order,
    entity_acronym_keys,
    min_max_normalize,
    seed_exact_keys,
    token_counter,
)
from .tracking import _round_seconds


class SimilarityBackend:
    """MiniLM embeddings shared across histories, with a local bag-of-words test mode."""

    _MODEL_CACHE: Dict[str, Any] = {}

    def __init__(self, config: Dict[str, Any]):
        self.backend = str(config.get("similarity_backend", "bow") or "bow").strip().lower()
        self.embedding_model_name = config.get("embedding_model_name")
        self.seed_matching_backend = str(config.get("seed_matching_backend") or self.backend).strip().lower()
        self.allow_seed_embedding_fallback = bool_config(
            config.get("allow_seed_embedding_fallback"),
            default=False,
        )
        self._model = None
        needs_embedding_model = (
            self.backend == "sentence_transformer" or self.seed_matching_backend == "sentence_transformer"
        )
        if needs_embedding_model:
            try:
                model_key = str(self.embedding_model_name)
                if model_key in self._MODEL_CACHE:
                    self._model = self._MODEL_CACHE[model_key]
                else:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.embedding_model_name)
                    self._MODEL_CACHE[model_key] = self._model
            except Exception as exc:
                if not self.allow_seed_embedding_fallback:
                    raise RuntimeError(
                        f"LGMem requires a working sentence-transformer "
                        f"embedding model, but {self.embedding_model_name!r} could not be loaded."
                    ) from exc
                print(
                    f"[LGMem] Warning: sentence_transformer backend unavailable ({exc}); "
                    "falling back to bow similarity.",
                    flush=True,
                )
                self.backend = "bow"

    def similarity_from_counters(self, query_counter: Counter, candidate_counter: Counter) -> float:
        return cosine_counter(query_counter, candidate_counter)

    def encode_texts(self, texts: Sequence[str]) -> Optional[np.ndarray]:
        if self._model is None or not texts:
            return None
        embeddings = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(embeddings, dtype=np.float32)


class GraphRetriever(GraphMemory):
    """Find query anchors, propagate to sentences, and rank original evidence."""

    def __init__(self, config, sample_id, *, extractor=None):
        super().__init__(config, sample_id, extractor=extractor)
        self.similarity = SimilarityBackend(self.config)
        self._query_embedding_cache: Dict[str, np.ndarray] = {}
        self._last_seed_debug: Dict[str, Any] = {}
        self._last_active_sentence_channel_scores: Dict[str, Dict[str, float]] = {}
        self.reset_qa_timing()
        # These are the only retrieval modes used by the released configurations.
        for key, supported in {
            "query_seed_strategy": "linearrag",
            "propagation_score_mode": "linearrag",
            "evidence_ordering": "segments_then_sentences",
            "segment_evidence_window_mode": "prefix",
        }.items():
            if self.config.get(key, supported) != supported:
                raise ValueError(f"Unsupported {key}: {self.config[key]}")
        for key in ("skip_graph_construction", "segment_dense_chunking_enabled", "concept_reverse_seed_enabled"):
            if bool_config(self.config.get(key), False):
                raise ValueError(f"{key} is not supported by the benchmark engine")
        self.evidence_ordering = "segments_then_sentences"
        self.hybrid_ner_ranking_weight = float(self.config.get("hybrid_ner_ranking_weight", 1.0))
        self.hybrid_textrank_ranking_weight = float(self.config.get("hybrid_textrank_ranking_weight", 1.0))
        self.retrieve_k = max(1, int(self.config.get("retrieve_k", 10)))
        self.append_top_supporting_sentences_to_evidence = bool_config(
            self.config.get("append_top_supporting_sentences_to_evidence"),
            default=False,
        )
        self.evidence_sentence_k = max(0, int(self.config.get("evidence_sentence_k", 5) or 0))
        self.seed_top_k = max(1, int(self.config.get("seed_top_k", 8)))
        self.seed_similarity_threshold = float(self.config.get("seed_similarity_threshold", 0.0))
        self.linearrag_filter_cardinal_ordinal = bool_config(
            self.config.get("linearrag_filter_cardinal_ordinal"),
            default=True,
        )
        self.reverse_seed_top_k_sentences = max(1, int(self.config.get("reverse_seed_top_k_sentences", 3) or 3))
        self.reverse_seed_similarity_threshold = float(self.config.get("reverse_seed_similarity_threshold", 0.5))
        self.reverse_seed_weight = float(self.config.get("reverse_seed_weight", 0.8))
        reverse_seed_default_max_entities = max(1, int(self.config.get("max_entities_per_text", 24) or 24))
        self.reverse_seed_max_entities_per_sentence = max(
            1,
            int(
                self.config.get(
                    "reverse_seed_max_entities_per_sentence",
                    reverse_seed_default_max_entities,
                )
                or reverse_seed_default_max_entities
            ),
        )
        self.no_seed_fallback_mode = (
            str(self.config.get("no_seed_fallback_mode", "dense_segment_only") or "dense_segment_only")
            .strip()
            .lower()
        )
        if self.no_seed_fallback_mode not in {"dense_sentence_reverse_seed", "dense_segment_only"}:
            raise ValueError(f"Unsupported fallback: {self.no_seed_fallback_mode}")
        self.no_seed_dense_sentence_top_k = max(
            1,
            int(
                self.config.get("no_seed_dense_sentence_top_k", self.reverse_seed_top_k_sentences)
                or self.reverse_seed_top_k_sentences
            ),
        )
        self.no_seed_dense_sentence_threshold = float(
            self.config.get("no_seed_dense_sentence_threshold", self.reverse_seed_similarity_threshold)
        )
        self.no_seed_dense_sentence_weight = float(self.config.get("no_seed_dense_sentence_weight", 1.0))
        self.max_hops = max(1, int(self.config.get("max_hops", 2)))
        self.reverse_seed_max_hops = max(
            1,
            int(self.config.get("reverse_seed_max_hops", self.max_hops) or self.max_hops),
        )
        self.top_k_sentences_per_entity = max(1, int(self.config.get("top_k_sentences_per_entity", 3)))
        self.iteration_threshold = float(self.config.get("iteration_threshold", 0.05))
        self.evidence_sentence_max_chars = max(
            80,
            int(self.config.get("evidence_sentence_max_chars", self.max_sentence_chars) or self.max_sentence_chars),
        )
        self.segment_head = str(self.config.get("segment_head", "sentdirect")).strip().lower()
        self.graph_weight = float(self.config.get("graph_weight", 1.0))
        # Only promote the strongest sentence's parent if it already ranks near the top.
        self.best_sentence_promote_top_n = max(0, int(self.config.get("best_sentence_promote_top_n", 3) or 0))
        if self.segment_head != "sentdirect":
            raise ValueError(f"Unsupported segment ranking mode: {self.segment_head}")
        self.length_penalty_mode = (
            str(self.config.get("length_penalty", "log_tokens") or "log_tokens").strip().lower()
        )
        self.dense_weight = float(self.config.get("dense_weight", 0.15))
        self.recency_weight = float(self.config.get("recency_weight", 0.05))
        self.evidence_max_chars = max(120, int(self.config.get("evidence_max_chars", 1200)))

    def reset_qa_timing(self) -> None:
        self._qa_timing_counters: Dict[str, float] = {
            "retrieval_compute_seconds": 0.0,
            "retrieval_compute_calls": 0.0,
            "reflection_llm_seconds": 0.0,
            "reflection_llm_calls": 0.0,
            "evidence_filter_llm_seconds": 0.0,
            "evidence_filter_llm_calls": 0.0,
            "answer_llm_seconds": 0.0,
            "answer_llm_calls": 0.0,
        }

    def _record_qa_timing(self, key: str, seconds: float) -> None:
        self._qa_timing_counters[key] = self._qa_timing_counters.get(key, 0.0) + float(seconds)
        calls_key = key.replace("_seconds", "_calls")
        self._qa_timing_counters[calls_key] = self._qa_timing_counters.get(calls_key, 0.0) + 1.0

    def qa_timing_snapshot(self) -> Dict[str, Any]:
        return {
            key: int(value) if key.endswith("_calls") else _round_seconds(value)
            for key, value in self._qa_timing_counters.items()
        }

    @staticmethod
    def _anchor_channel(entity: str) -> str:
        return anchor_type(entity) or "untyped"

    @staticmethod
    def _anchor_embedding_text(entity: str) -> str:
        return anchor_display_text(entity)

    @staticmethod
    def _same_anchor_type_or_untyped(candidate: str, entity: str) -> bool:
        candidate_kind = anchor_type(candidate)
        entity_kind = anchor_type(entity)
        return not candidate_kind or not entity_kind or candidate_kind == entity_kind

    def _query_seed_entities(self, question: str) -> Dict[str, float]:
        query_entities = self.entity_extractor.extract_question_entities(
            question,
            filter_cardinal_ordinal=self.linearrag_filter_cardinal_ordinal,
        )
        self._last_seed_debug = {
            "strategy": "linearrag",
            "query_entities": query_entities,
            "seed_matches": [],
            "seed_similarity_threshold": self.seed_similarity_threshold,
            "filter_cardinal_ordinal": self.linearrag_filter_cardinal_ordinal,
        }
        if not query_entities:
            self._last_seed_debug["fallback"] = "dense_scores_only_no_question_entities"
            return {}

        seeds, seed_matches = self._match_seed_candidates_to_entities(
            query_entities,
            threshold=self.seed_similarity_threshold,
        )
        self._last_seed_debug["seed_matches"] = seed_matches
        if not seeds:
            self._last_seed_debug["fallback"] = "dense_scores_only_no_seed_above_threshold"
        return seeds

    def _match_seed_candidates_to_entities(
        self,
        candidates: Sequence[str],
        *,
        threshold: float,
    ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
        candidates = dedupe_preserve_order(candidates)
        if not candidates:
            return {}, []

        entity_texts = list(self.entity_to_sentence.keys())
        if not entity_texts:
            return {}, []

        exact_lookup: Dict[Tuple[str, str], str] = {}
        untyped_exact_lookup: Dict[str, str] = {}
        acronym_candidates: Dict[Tuple[str, str], List[str]] = defaultdict(list)
        untyped_acronym_candidates: Dict[str, List[str]] = defaultdict(list)
        for entity in entity_texts:
            entity_kind = anchor_type(entity)
            for key in seed_exact_keys(entity):
                if entity_kind:
                    exact_lookup.setdefault((entity_kind, key), entity)
                else:
                    untyped_exact_lookup.setdefault(key, entity)
            for key in entity_acronym_keys(entity):
                if entity_kind:
                    typed_key = (entity_kind, key)
                    if entity not in acronym_candidates[typed_key]:
                        acronym_candidates[typed_key].append(entity)
                elif entity not in untyped_acronym_candidates[key]:
                    untyped_acronym_candidates[key].append(entity)
        acronym_lookup = {key: values[0] for key, values in acronym_candidates.items() if len(values) == 1}
        untyped_acronym_lookup = {
            key: values[0] for key, values in untyped_acronym_candidates.items() if len(values) == 1
        }

        seeds: Dict[str, float] = {}
        seed_matches: List[Dict[str, Any]] = []
        embedding_candidates: List[str] = []

        for candidate_index, candidate in enumerate(candidates):
            matched_entity = None
            candidate_kind = anchor_type(candidate)
            for key in seed_exact_keys(candidate):
                if candidate_kind and (candidate_kind, key) in exact_lookup:
                    matched_entity = exact_lookup[(candidate_kind, key)]
                    break
                if not candidate_kind and key in untyped_exact_lookup:
                    matched_entity = untyped_exact_lookup[key]
                    break
            if matched_entity is not None:
                raw_score = 1.0
                score = raw_score * self._anchor_activation_weight(matched_entity)
                seeds[matched_entity] = max(seeds.get(matched_entity, 0.0), score)
                seed_matches.append(
                    {
                        "query_entity": candidate,
                        "seed_entity": matched_entity,
                        "score": score,
                        "raw_score": raw_score,
                        "dropped": False,
                        "match_type": "exact",
                    }
                )
                continue

            for key in candidate_acronym_keys(candidate):
                if candidate_kind and (candidate_kind, key) in acronym_lookup:
                    matched_entity = acronym_lookup[(candidate_kind, key)]
                    break
                if not candidate_kind and key in untyped_acronym_lookup:
                    matched_entity = untyped_acronym_lookup[key]
                    break
            if matched_entity is not None:
                raw_score = 0.98
                score = raw_score * self._anchor_activation_weight(matched_entity)
                seeds[matched_entity] = max(seeds.get(matched_entity, 0.0), score)
                seed_matches.append(
                    {
                        "query_entity": candidate,
                        "seed_entity": matched_entity,
                        "score": score,
                        "raw_score": raw_score,
                        "dropped": False,
                        "match_type": "acronym",
                    }
                )
                continue

            embedding_candidates.append(candidate)

        if not embedding_candidates:
            seeds = dict(sorted(seeds.items(), key=lambda item: item[1], reverse=True)[: self.seed_top_k])
            return seeds, seed_matches

        if not self._ensure_entity_seed_embeddings():
            for candidate in embedding_candidates:
                seed_matches.append(
                    {
                        "query_entity": candidate,
                        "seed_entity": None,
                        "score": 0.0,
                        "dropped": True,
                        "match_type": "embedding_unavailable",
                    }
                )
            seeds = dict(sorted(seeds.items(), key=lambda item: item[1], reverse=True)[: self.seed_top_k])
            return seeds, seed_matches

        candidate_embeddings = self.similarity.encode_texts(
            [self._anchor_embedding_text(candidate) for candidate in embedding_candidates]
        )
        if candidate_embeddings is None or self._entity_seed_embeddings is None or self._entity_seed_texts is None:
            for candidate in embedding_candidates:
                seed_matches.append(
                    {
                        "query_entity": candidate,
                        "seed_entity": None,
                        "score": 0.0,
                        "dropped": True,
                        "match_type": "embedding_failed",
                    }
                )
            seeds = dict(sorted(seeds.items(), key=lambda item: item[1], reverse=True)[: self.seed_top_k])
            return seeds, seed_matches

        similarities = np.dot(self._entity_seed_embeddings, candidate_embeddings.T)
        for candidate_index, candidate in enumerate(embedding_candidates):
            entity_scores = np.array(similarities[:, candidate_index], copy=True)
            if entity_scores.size == 0:
                continue
            candidate_kind = anchor_type(candidate)
            if candidate_kind:
                for entity_index, entity in enumerate(self._entity_seed_texts):
                    if not self._same_anchor_type_or_untyped(candidate, entity):
                        entity_scores[entity_index] = -1.0
            best_entity_index = int(np.argmax(entity_scores))
            best_entity_score = float(entity_scores[best_entity_index])
            if best_entity_score < threshold:
                seed_matches.append(
                    {
                        "query_entity": candidate,
                        "seed_entity": None,
                        "score": best_entity_score,
                        "dropped": True,
                        "match_type": "embedding",
                    }
                )
                continue
            best_entity = self._entity_seed_texts[best_entity_index]
            weighted_score = best_entity_score * self._anchor_activation_weight(best_entity)
            seeds[best_entity] = max(seeds.get(best_entity, 0.0), weighted_score)
            seed_matches.append(
                {
                    "query_entity": candidate,
                    "seed_entity": best_entity,
                    "score": weighted_score,
                    "raw_score": best_entity_score,
                    "dropped": False,
                    "match_type": "embedding",
                }
            )

        seeds = dict(sorted(seeds.items(), key=lambda item: item[1], reverse=True)[: self.seed_top_k])
        return seeds, seed_matches

    def _dense_sentence_anchor_rows(
        self,
        question: str,
        query_counter: Optional[Counter] = None,
        *,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        top_k = max(1, int(top_k or self.no_seed_dense_sentence_top_k))
        threshold = self.no_seed_dense_sentence_threshold if threshold is None else float(threshold)
        query_counter = query_counter or token_counter(question)
        sentence_scores = self._sentence_similarity_scores(question, query_counter)
        rows: List[Dict[str, Any]] = []
        for sentence_id, score in sorted(sentence_scores.items(), key=lambda item: item[1], reverse=True):
            score = float(score)
            if score < threshold:
                continue
            sentence = self.sentences.get(sentence_id)
            if sentence is None:
                continue
            rows.append(
                {
                    "sentence_id": sentence_id,
                    "segment_id": sentence.segment_id,
                    "score": score,
                    "text": sentence.text[:300],
                    "entities": sentence.entities[:10],
                }
            )
            if len(rows) >= top_k:
                break
        return rows

    def _reverse_seed_from_similar_sentences(self, anchor_rows):
        weight = self.reverse_seed_weight
        max_entities_per_sentence = self.reverse_seed_max_entities_per_sentence
        seeds: Dict[str, float] = {}
        rows: List[Dict[str, Any]] = []
        for anchor in anchor_rows:
            sentence_id = str(anchor.get("sentence_id", ""))
            sentence = self.sentences.get(sentence_id)
            if sentence is None or not sentence.entities:
                continue
            similarity = float(anchor.get("score", 0.0))
            entities = sentence.entities[:max_entities_per_sentence]
            for entity in entities:
                seed_score = similarity * weight * self._anchor_activation_weight(entity)
                seeds[entity] = max(seeds.get(entity, 0.0), seed_score)
            rows.append(
                {
                    "sentence_id": sentence_id,
                    "segment_id": sentence.segment_id,
                    "score": similarity,
                    "seed_score": max(
                        [similarity * weight * self._anchor_activation_weight(entity) for entity in entities]
                        or [0.0]
                    ),
                    "text": sentence.text[:300],
                    "entities": entities[:10],
                }
            )
        seeds = dict(sorted(seeds.items(), key=lambda item: item[1], reverse=True)[: self.seed_top_k])
        return seeds, rows

    def _ensure_sentence_seed_embeddings(self) -> bool:
        if self._sentence_seed_embeddings is not None and self._sentence_seed_ids is not None:
            return True
        sentence_ids = list(self.sentences.keys())
        if not sentence_ids:
            return False
        sentence_texts = [self.sentences[sentence_id].text for sentence_id in sentence_ids]
        embeddings = self.similarity.encode_texts(sentence_texts)
        if embeddings is None:
            return False
        self._sentence_seed_ids = sentence_ids
        self._sentence_seed_embeddings = embeddings
        return True

    def _ensure_segment_embeddings(self) -> bool:
        if self._segment_seed_embeddings is not None and self._segment_seed_ids is not None:
            return True
        segment_ids = list(self.segments.keys())
        if not segment_ids:
            return False
        embeddings = self.similarity.encode_texts([self.segments[sid].text for sid in segment_ids])
        if embeddings is None:
            return False
        self._segment_seed_ids = segment_ids
        self._segment_seed_embeddings = embeddings
        return True

    def _query_embedding(self, question: str) -> Optional[np.ndarray]:
        if question in self._query_embedding_cache:
            return self._query_embedding_cache[question]
        embedding = self.similarity.encode_texts([question])
        if embedding is None:
            return None
        query_embedding = embedding[0]
        self._query_embedding_cache[question] = query_embedding
        return query_embedding

    def _ensure_entity_seed_embeddings(self) -> bool:
        if self._entity_seed_embeddings is not None and self._entity_seed_texts is not None:
            return True
        entity_texts = list(self.entity_to_sentence.keys())
        if not entity_texts:
            return False
        embeddings = self.similarity.encode_texts([self._anchor_embedding_text(entity) for entity in entity_texts])
        if embeddings is None:
            return False
        self._entity_seed_texts = entity_texts
        self._entity_seed_embeddings = embeddings
        return True

    def _sentence_similarity_scores(self, question: str, query_counter: Counter) -> Dict[str, float]:
        if self.similarity.backend == "sentence_transformer" and self._ensure_sentence_seed_embeddings():
            query_embedding = self._query_embedding(question)
            if (
                query_embedding is not None
                and self._sentence_seed_embeddings is not None
                and self._sentence_seed_ids is not None
            ):
                similarities = np.dot(self._sentence_seed_embeddings, query_embedding)
                return {
                    sentence_id: max(0.0, float(score))
                    for sentence_id, score in zip(self._sentence_seed_ids, similarities)
                }

        return {
            sentence_id: self.similarity.similarity_from_counters(query_counter, sentence.tokens)
            for sentence_id, sentence in self.sentences.items()
        }

    def _dense_segment_scores(self, question: str, query_counter=None) -> Dict[str, float]:
        if self.similarity.backend == "sentence_transformer" and self._ensure_segment_embeddings():
            query = self._query_embedding(question)
            if query is not None:
                values = np.dot(self._segment_seed_embeddings, query)
                return {sid: max(0.0, float(score)) for sid, score in zip(self._segment_seed_ids, values)}
        query_counter = query_counter or token_counter(question)
        return {
            sid: self.similarity.similarity_from_counters(query_counter, segment.tokens)
            for sid, segment in self.segments.items()
        }

    def _channel_ranking_weight(self, channel: str) -> float:
        normalized = str(channel or "").strip().lower()
        if normalized == "textrank":
            return self.hybrid_textrank_ranking_weight
        if normalized == "ner":
            return self.hybrid_ner_ranking_weight
        return 1.0

    def _sentence_ranking_score(
        self,
        sentence_id: str,
        activation_score: float,
        channel_scores: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> float:
        channels = (channel_scores or self._last_active_sentence_channel_scores).get(sentence_id, {})
        if not channels:
            return float(activation_score)
        weighted_scores = [
            float(score) * self._channel_ranking_weight(channel) for channel, score in channels.items()
        ]
        if not weighted_scores:
            return float(activation_score)
        aggregate_mode = str(self.config.get("hybrid_channel_score_aggregate", "max") or "max").strip().lower()
        if aggregate_mode in {"sum", "sum_channels"}:
            return float(sum(weighted_scores))
        return float(max(weighted_scores))

    def _rank_active_sentences_for_retrieval(
        self,
        active_sentences: Dict[str, float],
    ) -> Dict[str, float]:
        return {
            sentence_id: self._sentence_ranking_score(sentence_id, score)
            for sentence_id, score in active_sentences.items()
        }

    def propagate(self, question: str) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """Expand each anchor through its most relevant unvisited sentences."""
        seeds = self._query_seed_entities(question)
        active_sentences = {}
        channels = defaultdict(dict)
        max_hops = self.max_hops
        query_counter = token_counter(question)

        self._last_active_sentence_channel_scores = channels
        if not seeds:
            mode = self.no_seed_fallback_mode
            self._last_seed_debug["no_seed_fallback_mode"] = mode
            if mode == "dense_sentence_reverse_seed":
                rows = self._dense_sentence_anchor_rows(question, query_counter)
                self._last_seed_debug["dense_anchor_sentences"] = rows
                for row in rows:
                    sid = row["sentence_id"]
                    score = float(row["score"]) * self.no_seed_dense_sentence_weight
                    active_sentences[sid] = score
                    channels[sid]["dense"] = score
                if not rows and self.reverse_seed_similarity_threshold < self.no_seed_dense_sentence_threshold:
                    rows = self._dense_sentence_anchor_rows(
                        question,
                        query_counter,
                        top_k=self.reverse_seed_top_k_sentences,
                        threshold=self.reverse_seed_similarity_threshold,
                    )
                seeds, reverse_rows = self._reverse_seed_from_similar_sentences(rows)
                self._last_seed_debug["reverse_seed_sentences"] = reverse_rows
                max_hops = min(max_hops, self.reverse_seed_max_hops)
            if not seeds:
                self._last_seed_debug["fallback"] = (
                    "no_seed_dense_sentence_direct" if active_sentences else "dense_segment_only_no_seed"
                )
                return {}, active_sentences, seeds
            self._last_seed_debug["fallback"] = f"no_seed_{mode}"

        similarities = self._sentence_similarity_scores(question, query_counter)
        active_entities = dict(seeds)
        frontier = seeds
        for _ in range(max_hops):
            if not frontier:
                break
            next_entities = {}
            for entity, activation in sorted(frontier.items(), key=lambda item: item[1], reverse=True):
                if activation < self.iteration_threshold:
                    continue
                channel = self._anchor_channel(entity)
                candidates = [
                    sid
                    for sid in self.entity_to_sentence.get(entity, {})
                    if sid not in active_sentences and similarities.get(sid, 0.0) > 0
                ]
                candidates.sort(key=similarities.__getitem__, reverse=True)
                for sid in candidates[: self.top_k_sentences_per_entity]:
                    score = activation * similarities[sid]
                    active_sentences[sid] = score
                    channels[sid][channel] = score
                    if score < self.iteration_threshold:
                        continue
                    for neighbor in self.sentence_to_entity.get(sid, {}):
                        # Track the best score overall and the current hop separately.
                        active_entities[neighbor] = max(active_entities.get(neighbor, 0.0), score)
                        next_entities[neighbor] = max(next_entities.get(neighbor, 0.0), score)
            frontier = next_entities
        return active_entities, active_sentences, seeds

    def _sentence_scores_by_segment(self, active_sentences: Dict[str, float]) -> Dict[str, List[float]]:
        scores: Dict[str, List[float]] = defaultdict(list)
        for sentence_id, score in active_sentences.items():
            sentence = self.sentences.get(sentence_id)
            if sentence is None:
                continue
            scores[sentence.segment_id].append(score)
        return scores

    def _best_sentence_scores(self, active_sentences: Dict[str, float]) -> Dict[str, float]:
        scores = self._sentence_scores_by_segment(active_sentences)
        return {segment_id: max(values) for segment_id, values in scores.items() if values}

    def _sent_direct_scores(self, active_sentences: Dict[str, float]) -> Dict[str, float]:
        scores = self._sentence_scores_by_segment(active_sentences)

        aggregate_mode = str(self.config.get("sentence_aggregate", "sum_top_m")).strip().lower()
        top_m = max(1, int(self.config.get("sentence_top_m", 3)))
        segment_scores: Dict[str, float] = {}
        for segment_id, values in scores.items():
            values = sorted(values, reverse=True)
            if aggregate_mode == "max":
                raw_score = values[0]
            elif aggregate_mode == "mean_top_m":
                top_values = values[:top_m]
                raw_score = sum(top_values) / max(1, len(top_values))
            else:
                raw_score = sum(values[:top_m])
            segment_len = max(1, sum(self.segments[segment_id].tokens.values()))
            if self.length_penalty_mode in {"true", "log", "log_tokens"}:
                raw_score = raw_score / math.log(2 + segment_len)
            elif self.length_penalty_mode in {"sqrt", "sqrt_tokens"}:
                raw_score = raw_score / math.sqrt(segment_len)
            segment_scores[segment_id] = raw_score
        return segment_scores

    def _retrieve_untimed(self, question: str) -> Tuple[List[str], Dict[str, Any]]:
        active_entities, active_sentences, seeds = self.propagate(question)
        retrieval_sentence_scores = self._rank_active_sentences_for_retrieval(active_sentences)
        supporting_hits = self._best_supporting_sentence_hits_by_segment(
            active_sentences,
            retrieval_sentence_scores,
        )
        graph_scores = self._sent_direct_scores(retrieval_sentence_scores)
        best_sentence_scores = self._best_sentence_scores(retrieval_sentence_scores)
        dense_scores = self._dense_segment_scores(question)
        dense_scores_norm = min_max_normalize(dense_scores)
        graph_scores_norm = min_max_normalize(graph_scores)
        n_segments = len(self.segment_order)
        final_scores = {
            sid: self.graph_weight * graph_scores_norm.get(sid, 0.0)
            + self.dense_weight * dense_scores_norm.get(sid, 0.0)
            + self.recency_weight * (idx / max(1, n_segments - 1))
            for idx, sid in enumerate(self.segment_order)
        }

        ranked_all = sorted(final_scores.items(), key=lambda item: item[1], reverse=True)
        promotion = self._best_sentence_promotion(best_sentence_scores, ranked_all)
        ranked = promotion["ranked_all"][: self.retrieve_k]
        top_supporting_sentences = self._top_supporting_sentences(
            active_sentences,
            ranking_scores=retrieval_sentence_scores,
        )
        appended_sentence_evidence = self._format_top_supporting_sentence_evidence(
            top_supporting_sentences,
        )
        segment_evidence = [self._format_evidence(segment_id, score) for segment_id, score in ranked]
        retrieved = list(segment_evidence)
        retrieved.extend(appended_sentence_evidence)
        evidence_ordering_debug = {
            "mode": self.evidence_ordering,
            "segment_budget": self.retrieve_k,
            "sentence_budget": self.evidence_sentence_k if self.append_top_supporting_sentences_to_evidence else 0,
            "segment_count": len(segment_evidence),
            "supporting_sentence_count": len(appended_sentence_evidence),
            "parent_segment_ids": [],
            "filled_segment_ids": [segment_id for segment_id, _ in ranked],
            "total_evidence_count": len(retrieved),
        }
        diagnostics = {
            "segment_head": self.segment_head,
            "seed_entities": seeds,
            "seed_debug": self._last_seed_debug,
            "activated_entity_count": len(active_entities),
            "activated_sentence_count": len(active_sentences),
            "anchor_backend": self.anchor_backend,
            "query_seed_strategy": "linearrag",
            "propagation_score_mode": "linearrag",
            "evidence_ordering_debug": evidence_ordering_debug,
            "best_sentence_promote_top_n": self.best_sentence_promote_top_n,
            "best_sentence_promotion": {key: value for key, value in promotion.items() if key != "ranked_all"},
            "top_activated_entities": [
                {"entity": entity, "score": score}
                for entity, score in sorted(
                    active_entities.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[: self.seed_top_k]
            ],
            "top_segments": [
                {
                    "segment_id": sid,
                    "score": score,
                    "graph_score": graph_scores.get(sid, 0.0),
                    "graph_score_norm": graph_scores_norm.get(sid, 0.0),
                    "best_supporting_sentence_score": best_sentence_scores.get(sid, 0.0),
                    "dense_score": dense_scores.get(sid, 0.0),
                    "dense_score_norm": dense_scores_norm.get(sid, 0.0),
                    "supporting_sentence_hit": dict(supporting_hits.get(sid, {})),
                }
                for sid, score in ranked
            ],
            "top_supporting_sentences": top_supporting_sentences,
        }
        return retrieved, diagnostics

    def retrieve(self, question: str) -> Tuple[List[str], Dict[str, Any]]:
        started = time.perf_counter()
        try:
            return self._retrieve_untimed(question)
        finally:
            self._record_qa_timing(
                "retrieval_compute_seconds",
                time.perf_counter() - started,
            )

    def _best_sentence_promotion(
        self,
        best_sentence_scores: Dict[str, float],
        ranked_all: List[Tuple[str, float]],
    ) -> Dict[str, Any]:
        promotion: Dict[str, Any] = {
            "enabled": self.best_sentence_promote_top_n > 0,
            "top_n": self.best_sentence_promote_top_n,
            "candidate_segment_id": None,
            "candidate_score": 0.0,
            "original_rank": None,
            "applied": False,
            "ranked_all": ranked_all,
        }
        if self.best_sentence_promote_top_n <= 0 or not best_sentence_scores or not ranked_all:
            return promotion

        candidate_segment_id, candidate_score = max(
            best_sentence_scores.items(),
            key=lambda item: item[1],
        )
        promotion["candidate_segment_id"] = candidate_segment_id
        promotion["candidate_score"] = candidate_score

        original_rank = None
        for index, (segment_id, _) in enumerate(ranked_all, start=1):
            if segment_id == candidate_segment_id:
                original_rank = index
                break
        promotion["original_rank"] = original_rank

        if original_rank is not None and original_rank <= self.best_sentence_promote_top_n:
            candidate_row = ranked_all[original_rank - 1]
            promoted = [candidate_row]
            promoted.extend(row for idx, row in enumerate(ranked_all, start=1) if idx != original_rank)
            promotion["ranked_all"] = promoted
            promotion["applied"] = original_rank != 1
        return promotion

    def _top_supporting_sentences(
        self,
        active_sentences: Dict[str, float],
        limit: int = 10,
        ranking_scores: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        rows = []
        ranking_scores = ranking_scores or self._rank_active_sentences_for_retrieval(active_sentences)
        ranked_sentence_ids = sorted(
            active_sentences,
            key=lambda sentence_id: ranking_scores.get(sentence_id, active_sentences.get(sentence_id, 0.0)),
            reverse=True,
        )
        for sentence_id in ranked_sentence_ids[:limit]:
            score = active_sentences.get(sentence_id, 0.0)
            ranking_score = ranking_scores.get(sentence_id, score)
            sentence = self.sentences.get(sentence_id)
            if sentence is None:
                continue
            channel_scores = self._last_active_sentence_channel_scores.get(sentence_id, {})
            rows.append(
                {
                    "sentence_id": sentence_id,
                    "segment_id": sentence.segment_id,
                    "score": score,
                    "ranking_score": ranking_score,
                    "channel_scores": dict(channel_scores),
                    "text": sentence.text[:300],
                    "entities": sentence.entities[:10],
                }
            )
        return rows

    def _best_supporting_sentence_hits_by_segment(
        self,
        active_sentences: Dict[str, float],
        ranking_scores: Dict[str, float],
    ) -> Dict[str, Dict[str, Any]]:
        """Keep the highest graph-ranked active sentence for each parent segment."""
        hits: Dict[str, Dict[str, Any]] = {}
        for sentence_id, active_score in active_sentences.items():
            sentence = self.sentences.get(sentence_id)
            if sentence is None:
                continue
            ranking_score = float(ranking_scores.get(sentence_id, active_score))
            candidate_key = (ranking_score, float(active_score), -sentence.position)
            previous = hits.get(sentence.segment_id)
            if previous is not None and candidate_key <= tuple(previous["selection_key"]):
                continue
            hits[sentence.segment_id] = {
                "sentence_id": sentence_id,
                "position": sentence.position,
                "ranking_score": ranking_score,
                "active_score": float(active_score),
                "selection_key": list(candidate_key),
                "source": "graph_active_sentence_ranking",
            }
        for hit in hits.values():
            hit.pop("selection_key", None)
        return hits

    def _format_top_supporting_sentence_evidence(self, rows: List[Dict[str, Any]]) -> List[str]:
        if not self.append_top_supporting_sentences_to_evidence or self.evidence_sentence_k <= 0:
            return []
        evidence: List[str] = []
        for row in rows[: self.evidence_sentence_k]:
            formatted = self._format_supporting_sentence_evidence(row)
            if formatted:
                evidence.append(formatted)
        return evidence

    def _format_supporting_sentence_evidence(self, row: Dict[str, Any]) -> Optional[str]:
        sentence_id = str(row.get("sentence_id", ""))
        sentence = self.sentences.get(sentence_id)
        if sentence is None:
            return None
        text = sentence.text.strip()
        if len(text) > self.evidence_sentence_max_chars:
            text = text[: self.evidence_sentence_max_chars].rstrip() + " ..."
        meta = (
            f"[SUPPORTING_SENTENCE | {sentence.sentence_id} | {sentence.segment_id} | "
            f"{sentence.session_id} | {sentence.timestamp} | speaker={sentence.speaker or 'unknown'} | "
            f"score={float(row.get('ranking_score', row.get('score', 0.0))):.4f}]"
        )
        return f"{meta}\n{text}"

    def _format_evidence(self, segment_id: str, score: float) -> str:
        segment = self.segments[segment_id]
        speakers = ",".join(segment.speakers) if segment.speakers else "unknown"
        text = segment.text
        if len(text) > self.evidence_max_chars:
            text = text[: self.evidence_max_chars].rstrip() + " ..."
        meta = (
            f"[{segment.segment_id} | {segment.session_id} | {segment.timestamp} "
            f"| speakers={speakers} | score={score:.4f}]"
        )
        return f"{meta}\n{text}"

"""Conversation ingestion, NER, TextRank and graph storage."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .text import (
    QUERY_CONCEPT_STOPWORDS,
    STOPWORDS,
    anchor_display_text,
    anchor_type,
    bool_config,
    canonical_entity,
    chunk_text_by_chars,
    make_typed_anchor,
    normalized_seed_key,
    regex_entities,
    split_sentences,
    token_counter,
)


class EntityExtractor:
    """Configurable entity extractor facade.

    The regex backend is a smoke-test fallback. The spaCy backend is the default
    NER path for the LongMemEval experiments.
    """

    def __init__(self, config: Dict[str, Any]):
        self.backend = str(config.get("ner_backend", "regex") or "regex").strip().lower()
        self.anchor_backend = str(config.get("anchor_backend", "ner") or "ner").strip().lower()
        if self.anchor_backend in {"spacy", "spacy_ner", "entity", "entities"}:
            self.anchor_backend = "ner"
        if self.anchor_backend in {"pytextrank", "text_rank", "keyword", "keywords"}:
            self.anchor_backend = "textrank"
        if self.anchor_backend in {"hybrid", "ner_textrank", "textrank_ner", "ner+textrank"}:
            self.anchor_backend = "hybrid"
        self.max_entities = max(1, int(config.get("max_entities_per_text", 24)))
        self.spacy_model = str(config.get("spacy_model", "en_core_web_trf") or "en_core_web_trf")
        self.allow_fallback = bool(config.get("allow_ner_fallback", True))
        self.spacy_batch_size = max(1, int(config.get("spacy_batch_size", 16)))
        self.sentence_splitter = (
            str(config.get("sentence_splitter", "spacy" if self.backend == "spacy" else "regex") or "regex")
            .strip()
            .lower()
        )
        self.spacy_include_noun_chunks = bool_config(
            config.get("spacy_include_noun_chunks"),
            default=False,
        )
        self.textrank_top_k_per_text = max(1, int(config.get("textrank_top_k_per_text", 12) or 12))
        self.textrank_top_k_per_sentence = max(
            1,
            int(config.get("textrank_top_k_per_sentence", 5) or 5),
        )
        self.textrank_scope = str(config.get("textrank_scope", "text") or "text").strip().lower()
        if self.textrank_scope in {"sent", "sentence", "per_sentence", "sentence_level"}:
            self.textrank_scope = "sentence"
        else:
            self.textrank_scope = "text"
        self.textrank_min_score = float(config.get("textrank_min_score", 0.01))
        self.textrank_min_tokens = max(1, int(config.get("textrank_min_tokens", 1) or 1))
        self.textrank_max_tokens = max(
            self.textrank_min_tokens,
            int(config.get("textrank_max_tokens", 5) or 5),
        )
        self.textrank_min_chars = max(1, int(config.get("textrank_min_chars", 3) or 3))
        raw_gpu_id = config.get("spacy_gpu_id")
        self.spacy_gpu_id = None
        if raw_gpu_id not in (None, "", "none", "None"):
            self.spacy_gpu_id = int(raw_gpu_id)
        self.spacy_require_gpu = bool_config(config.get("spacy_require_gpu"), False)
        self.spacy_prefer_gpu = bool_config(
            config.get("spacy_prefer_gpu"),
            self.spacy_gpu_id is not None or self.spacy_require_gpu,
        )
        self.spacy_gpu_activated = False
        self._spacy_nlp = None
        self._textrank_pipe = None

        if self.backend == "spacy":
            try:
                import spacy  # type: ignore

                if self.spacy_require_gpu:
                    spacy.require_gpu(0 if self.spacy_gpu_id is None else self.spacy_gpu_id)
                    self.spacy_gpu_activated = True
                elif self.spacy_prefer_gpu:
                    self.spacy_gpu_activated = bool(
                        spacy.prefer_gpu(0 if self.spacy_gpu_id is None else self.spacy_gpu_id)
                    )
                    if not self.spacy_gpu_activated:
                        print(
                            "[LGMem] Warning: spaCy GPU requested but unavailable; "
                            "continuing on CPU because spacy_require_gpu is false.",
                            flush=True,
                        )
                self._spacy_nlp = spacy.load(self.spacy_model)
                if self.anchor_backend in {"textrank", "hybrid"}:
                    enabled = {"transformer", "tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer"}
                    if self.anchor_backend == "hybrid":
                        enabled.add("ner")
                else:
                    enabled = {"transformer", "tok2vec", "ner"}
                    if self.sentence_splitter == "spacy":
                        enabled.update({"parser", "senter", "sentencizer"})
                disabled = [name for name in self._spacy_nlp.pipe_names if name not in enabled]
                if disabled:
                    self._spacy_nlp.disable_pipes(*disabled)
                if self.anchor_backend in {"textrank", "hybrid"}:
                    try:
                        import pytextrank  # noqa: F401  # type: ignore
                    except Exception as exc:
                        raise RuntimeError(
                            f"anchor_backend={self.anchor_backend} requires pytextrank. "
                            "Install it in the active environment with `pip install pytextrank`."
                        ) from exc
                    disabled_names = set(getattr(self._spacy_nlp, "disabled", []) or [])
                    active_pipes = [name for name in self._spacy_nlp.pipe_names if name not in disabled_names]
                    if "textrank" not in active_pipes:
                        self._spacy_nlp.add_pipe("textrank", last=True)
                    self._textrank_pipe = self._spacy_nlp.get_pipe("textrank")
                if self.sentence_splitter == "spacy":
                    disabled_names = set(getattr(self._spacy_nlp, "disabled", []) or [])
                    active_pipes = [name for name in self._spacy_nlp.pipe_names if name not in disabled_names]
                    has_sentence_pipe = any(name in active_pipes for name in ("parser", "senter", "sentencizer"))
                    if not has_sentence_pipe:
                        if "ner" in active_pipes:
                            self._spacy_nlp.add_pipe("sentencizer", before="ner")
                        else:
                            self._spacy_nlp.add_pipe("sentencizer")
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(
                        f"spaCy NER backend requested but model {self.spacy_model!r} is unavailable. "
                        "Install it, configure spaCy GPU dependencies, or set "
                        "allow_ner_fallback: true / ner_backend: regex for smoke tests."
                    ) from exc
                print(
                    f"[LGMem] Warning: spaCy backend unavailable ({exc}); falling back to regex NER.",
                    flush=True,
                )
                self.backend = "regex"

    def extract_many(self, texts: List[str]) -> List[List[str]]:
        if self.backend == "spacy" and self._spacy_nlp is not None:
            docs = self._spacy_nlp.pipe(texts, batch_size=self.spacy_batch_size)
            return [self._entities_from_doc(doc) for doc in docs]
        return [regex_entities(text, self.max_entities) for text in texts]

    def split_sentences_with_entities_many(
        self,
        texts: List[str],
        max_sentence_chars: int,
    ) -> Optional[List[List[Tuple[str, List[str]]]]]:
        if self.backend != "spacy" or self._spacy_nlp is None or self.sentence_splitter != "spacy":
            return None
        docs = self._spacy_nlp.pipe(texts, batch_size=self.spacy_batch_size)
        return [self._sentences_with_entities_from_doc(doc, max_sentence_chars) for doc in docs]

    def extract_question_entities(self, text: str, *, filter_cardinal_ordinal: bool = True) -> List[str]:
        if self.backend == "spacy" and self._spacy_nlp is not None:
            doc = self._spacy_nlp(text or "")
            if self.anchor_backend == "textrank":
                return self._textrank_phrases_from_doc(doc, limit=self.textrank_top_k_per_text)
            if self.anchor_backend == "hybrid":
                entities = [
                    make_typed_anchor("ner", ent.text)
                    for ent in doc.ents
                    if not (filter_cardinal_ordinal and ent.label_ in {"CARDINAL", "ORDINAL"})
                ]
                entities.extend(
                    make_typed_anchor("textrank", phrase)
                    for phrase in self._textrank_phrases_from_doc(doc, limit=self.textrank_top_k_per_text)
                )
                return self._dedupe_entities(entities)
            entities = []
            for ent in doc.ents:
                if filter_cardinal_ordinal and ent.label_ in {"CARDINAL", "ORDINAL"}:
                    continue
                entities.append(canonical_entity(ent.text))
            return self._dedupe_entities(entities)
        return regex_entities(text, self.max_entities)

    def _entities_from_doc(self, doc: Any) -> List[str]:
        if self.anchor_backend == "textrank":
            return self._textrank_phrases_from_doc(doc, limit=self.textrank_top_k_per_text)
        if self.anchor_backend == "hybrid":
            entities = [make_typed_anchor("ner", ent.text) for ent in doc.ents]
            if self.spacy_include_noun_chunks:
                try:
                    entities.extend(make_typed_anchor("ner", chunk.text) for chunk in doc.noun_chunks)
                except Exception:
                    pass
            entities.extend(
                make_typed_anchor("textrank", phrase)
                for phrase in self._textrank_phrases_from_doc(doc, limit=self.textrank_top_k_per_text)
            )
            return self._dedupe_entities(entities)
        entities = [canonical_entity(ent.text) for ent in doc.ents]
        # Add noun chunks when parser annotations are available.
        if self.spacy_include_noun_chunks:
            try:
                entities.extend(canonical_entity(chunk.text) for chunk in doc.noun_chunks)
            except Exception:
                pass
        return self._dedupe_entities(entities)

    def _textrank_phrases_from_doc(self, doc: Any, limit: Optional[int] = None) -> List[str]:
        phrases: List[str] = []
        max_phrases = max(1, int(limit or self.textrank_top_k_per_text))
        try:
            doc_phrases = list(doc._.phrases)
        except Exception:
            doc_phrases = []
        for phrase in doc_phrases:
            score = float(getattr(phrase, "rank", 0.0) or 0.0)
            if score < self.textrank_min_score:
                continue
            entity = canonical_entity(getattr(phrase, "text", ""))
            if not entity:
                continue
            tokens = normalized_seed_key(entity).split()
            if len(tokens) < self.textrank_min_tokens or len(tokens) > self.textrank_max_tokens:
                continue
            if len(entity) < self.textrank_min_chars:
                continue
            if entity in STOPWORDS or entity in QUERY_CONCEPT_STOPWORDS:
                continue
            if all(token in STOPWORDS for token in tokens):
                continue
            phrases.append(entity)
            if len(phrases) >= max_phrases:
                break
        return self._dedupe_entities(phrases)

    def _textrank_phrases_from_sentence(self, sent: Any) -> List[str]:
        if self._textrank_pipe is None:
            return self._textrank_phrases_from_doc(
                sent.as_doc(),
                limit=self.textrank_top_k_per_sentence,
            )
        try:
            sent_doc = sent.as_doc()
            self._textrank_pipe(sent_doc)
            return self._textrank_phrases_from_doc(
                sent_doc,
                limit=self.textrank_top_k_per_sentence,
            )
        except Exception:
            return []

    def _sentences_with_entities_from_doc(
        self,
        doc: Any,
        max_sentence_chars: int,
    ) -> List[Tuple[str, List[str]]]:
        try:
            spans = list(doc.sents)
        except Exception:
            spans = []
        if not spans:
            return [(sentence, []) for sentence in split_sentences(doc.text, max_sentence_chars)]

        output: List[Tuple[str, List[str]]] = []
        doc_textrank_entities = (
            self._textrank_phrases_from_doc(doc, limit=self.textrank_top_k_per_text)
            if self.anchor_backend in {"textrank", "hybrid"} and self.textrank_scope == "text"
            else []
        )
        for sent in spans:
            sent_text = re.sub(r"\s+", " ", sent.text or "").strip()
            if not sent_text:
                continue
            if self.anchor_backend == "textrank":
                if self.textrank_scope == "sentence":
                    entities = self._textrank_phrases_from_sentence(sent)
                else:
                    sent_norm = canonical_entity(sent_text)
                    entities = [entity for entity in doc_textrank_entities if entity in sent_norm][
                        : self.textrank_top_k_per_sentence
                    ]
            elif self.anchor_backend == "hybrid":
                entities = [make_typed_anchor("ner", ent.text) for ent in sent.ents]
                if self.textrank_scope == "sentence":
                    textrank_entities = self._textrank_phrases_from_sentence(sent)
                else:
                    sent_norm = canonical_entity(sent_text)
                    textrank_entities = [entity for entity in doc_textrank_entities if entity in sent_norm][
                        : self.textrank_top_k_per_sentence
                    ]
                entities.extend(make_typed_anchor("textrank", entity) for entity in textrank_entities)
                entities = self._dedupe_entities(entities)
            else:
                entities = self._dedupe_entities(canonical_entity(ent.text) for ent in sent.ents)
            for chunk in chunk_text_by_chars(sent_text, max_sentence_chars):
                if chunk == sent_text:
                    chunk_entities = entities
                else:
                    chunk_lower = canonical_entity(chunk)
                    chunk_entities = [entity for entity in entities if anchor_display_text(entity) in chunk_lower]
                output.append((chunk, chunk_entities))
        return output or [(doc.text[:max_sentence_chars], self._entities_from_doc(doc))]

    def _dedupe_entities(self, entities: Iterable[str]) -> List[str]:
        seen = set()
        output = []
        for entity in entities:
            entity = str(entity or "").strip()
            entity_text = anchor_display_text(entity)
            if len(entity_text) < 2 or entity_text in STOPWORDS or entity in seen:
                continue
            seen.add(entity)
            output.append(entity)
            if len(output) >= self.max_entities:
                break
        return output


def format_turn(turn: Dict[str, Any]) -> str:
    speaker = str(turn.get("speaker", "")).strip()
    text = str(turn.get("text", "")).strip()
    dia_id = str(turn.get("dia_id", "")).strip()
    prefix = f"{dia_id} " if dia_id else ""
    if speaker:
        return f"{prefix}{speaker}: {text}"
    return f"{prefix}{text}"


def extract_turns(conversation: Dict[str, Any]) -> List[Tuple[str, str, List[Dict[str, Any]]]]:
    sessions: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    session_keys = [
        key
        for key, value in conversation.items()
        if key.startswith("session_") and not key.endswith("_date_time") and isinstance(value, list)
    ]

    def session_index(key: str) -> int:
        match = re.search(r"session_(\d+)", key)
        return int(match.group(1)) if match else 0

    for key in sorted(session_keys, key=session_index):
        sessions.append((key, str(conversation.get(f"{key}_date_time", "")), conversation.get(key, [])))
    return sessions


@dataclass
class SentenceNode:
    sentence_id: str
    segment_id: str
    text: str
    speaker: str
    session_id: str
    timestamp: str
    turn_id: str
    position: int
    entities: List[str] = field(default_factory=list)
    tokens: Counter = field(default_factory=Counter)


@dataclass
class SegmentNode:
    segment_id: str
    text: str
    session_id: str
    timestamp: str
    speakers: List[str]
    turn_ids: List[str]
    sentence_ids: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    tokens: Counter = field(default_factory=Counter)


class GraphMemory:
    """Append sessions to a per-history anchor, sentence and segment graph."""

    def __init__(self, config: Dict[str, Any], sample_id: str, *, extractor=None):
        self.config = dict(config or {})
        self.sample_id = sample_id
        self.entity_extractor = extractor if extractor is not None else EntityExtractor(self.config)
        self.ner_backend = self.entity_extractor.backend
        self.anchor_backend = self.entity_extractor.anchor_backend
        self.sentence_splitter = self.entity_extractor.sentence_splitter
        self.hybrid_ner_activation_weight = float(self.config.get("hybrid_ner_activation_weight", 1.0))
        self.hybrid_textrank_activation_weight = float(self.config.get("hybrid_textrank_activation_weight", 1.0))
        self.segment_turns = max(1, int(self.config.get("segment_turns", 2)))
        self.segment_overlap_turns = max(0, int(self.config.get("segment_overlap_turns", 0) or 0))
        self.max_segment_tokens = int(self.config.get("max_segment_tokens", 0) or 0)
        self.max_sentence_chars = max(80, int(self.config.get("max_sentence_chars", 700)))
        self.sentences: Dict[str, SentenceNode] = {}
        self.segments: Dict[str, SegmentNode] = {}
        self.entity_to_sentence: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.sentence_to_entity: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.entity_to_segment: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.segment_to_entity: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.entity_df: Counter = Counter()
        self.segment_order: List[str] = []

        self._session_ids: set[str] = set()
        self._turn_count = 0
        self._invalidate_index()

    def _invalidate_index(self) -> None:
        """Rebuild node vectors lazily on the next query after a write."""
        self._entity_seed_texts: Optional[List[str]] = None
        self._entity_seed_embeddings: Optional[np.ndarray] = None
        self._sentence_seed_ids: Optional[List[str]] = None
        self._sentence_seed_embeddings: Optional[np.ndarray] = None
        self._segment_seed_ids: Optional[List[str]] = None
        self._segment_seed_embeddings: Optional[np.ndarray] = None

    def ingest_conversation(self, conversation: Dict[str, Any]) -> None:
        """Add new session IDs. Check the entire batch before modifying the graph."""
        sessions = extract_turns(conversation)
        incoming = {session_id for session_id, _, _ in sessions}
        repeated = incoming & self._session_ids
        if repeated:
            raise ValueError(f"Duplicate session IDs: {sorted(repeated)}")
        if not sessions:
            return
        self._invalidate_index()
        self._session_ids.update(incoming)
        global_turn_index = self._turn_count
        turn_records: List[Tuple[str, str, str, str]] = []
        for session_id, timestamp, turns in sessions:
            step = max(1, self.segment_turns - self.segment_overlap_turns)
            for segment_index, local_start in enumerate(range(0, len(turns), step)):
                turn_batch = turns[local_start : local_start + self.segment_turns]
                if not turn_batch:
                    continue
                if self.max_segment_tokens > 0:
                    turn_batch = self._trim_turn_batch_by_tokens(turn_batch, self.max_segment_tokens)
                segment_id = f"{self.sample_id}:{session_id}:seg{segment_index}"
                segment_text = "\n".join(format_turn(turn) for turn in turn_batch)
                speakers = []
                turn_ids = []
                for turn in turn_batch:
                    speaker = str(turn.get("speaker", "")).strip()
                    if speaker and speaker not in speakers:
                        speakers.append(speaker)
                    if turn.get("dia_id"):
                        turn_ids.append(str(turn.get("dia_id")))
                segment = SegmentNode(
                    segment_id=segment_id,
                    text=segment_text,
                    session_id=session_id,
                    timestamp=timestamp,
                    speakers=speakers,
                    turn_ids=turn_ids,
                    tokens=token_counter(segment_text),
                )
                self.segments[segment_id] = segment
                self.segment_order.append(segment_id)

                for turn in turn_batch:
                    turn_id = str(turn.get("dia_id", f"turn{global_turn_index}"))
                    speaker = str(turn.get("speaker", "")).strip()
                    turn_records.append((segment_id, turn_id, speaker, str(turn.get("text", ""))))
                    global_turn_index += 1

        self._turn_count = global_turn_index
        self._build_sentence_nodes(turn_records)

    def _build_sentence_nodes(self, turn_records: List[Tuple[str, str, str, str]]) -> None:
        if not turn_records:
            return

        turn_texts = [record[3] for record in turn_records]
        sentence_items_by_turn = self.entity_extractor.split_sentences_with_entities_many(
            turn_texts,
            self.max_sentence_chars,
        )
        segment_sentence_positions: Dict[str, int] = defaultdict(int)
        sentence_ids: List[str] = []
        known_entity_lists: List[List[str]] = []
        for i, (segment_id, turn_id, speaker, text) in enumerate(turn_records):
            if sentence_items_by_turn is None:
                sentence_items = [(s, []) for s in split_sentences(text, self.max_sentence_chars)]
            else:
                sentence_items = sentence_items_by_turn[i]
            roles = self._sentence_speakers_for_turn(speaker, text, [s for s, _ in sentence_items])
            for (sentence_text, entities), role in zip(sentence_items, roles):
                sentence_ids.append(
                    self._add_sentence_node(
                        segment_id=segment_id,
                        turn_id=turn_id,
                        speaker=role,
                        sentence_text=sentence_text,
                        sentence_position=segment_sentence_positions[segment_id],
                    )
                )
                segment_sentence_positions[segment_id] += 1
                known_entity_lists.append(entities)
        if sentence_items_by_turn is None:
            known_entity_lists = self.entity_extractor.extract_many(
                [self.sentences[sid].text for sid in sentence_ids]
            )
        self._index_sentence_entities(sentence_ids, known_entity_lists)

    def _add_sentence_node(
        self,
        *,
        segment_id: str,
        turn_id: str,
        speaker: str,
        sentence_text: str,
        sentence_position: int,
    ) -> str:
        segment = self.segments[segment_id]
        sentence_id = f"{segment_id}:s{sentence_position}"
        sentence = SentenceNode(
            sentence_id=sentence_id,
            segment_id=segment_id,
            text=sentence_text,
            speaker=speaker,
            session_id=segment.session_id,
            timestamp=segment.timestamp,
            turn_id=turn_id,
            position=len(self.sentences),
            entities=[],
            tokens=token_counter(sentence_text),
        )
        self.sentences[sentence_id] = sentence
        segment.sentence_ids.append(sentence_id)
        return sentence_id

    def _anchor_activation_weight(self, entity: str) -> float:
        kind = anchor_type(entity)
        if kind == "textrank":
            return self.hybrid_textrank_activation_weight
        if kind == "ner":
            return self.hybrid_ner_activation_weight
        return 1.0

    def _index_sentence_entities(self, sentence_ids: List[str], entity_lists: List[List[str]]) -> None:
        segment_entity_counts: Dict[str, Counter] = defaultdict(Counter)

        for sentence_id, entities in zip(sentence_ids, entity_lists):
            sentence = self.sentences[sentence_id]
            sentence.entities = entities
            for entity in entities:
                anchor_weight = self._anchor_activation_weight(entity)
                self.entity_to_sentence[entity][sentence_id] = (
                    self.entity_to_sentence[entity].get(sentence_id, 0.0) + anchor_weight
                )
                self.sentence_to_entity[sentence_id][entity] = (
                    self.sentence_to_entity[sentence_id].get(entity, 0.0) + anchor_weight
                )
                segment_entity_counts[sentence.segment_id][entity] += anchor_weight

        for segment_id, counts in segment_entity_counts.items():
            segment = self.segments[segment_id]
            total_mentions = sum(counts.values()) or 1
            segment.entities = list(counts.keys())
            for entity, count in counts.items():
                weight = count / total_mentions
                self.entity_to_segment[entity][segment_id] = weight
                self.segment_to_entity[segment_id][entity] = weight
                self.entity_df[entity] += 1

    def _trim_turn_batch_by_tokens(
        self,
        turn_batch: List[Dict[str, Any]],
        max_segment_tokens: int,
    ) -> List[Dict[str, Any]]:
        trimmed = []
        total = 0
        for turn in turn_batch:
            count = len(token_counter(str(turn.get("text", ""))))
            if trimmed and total + count > max_segment_tokens:
                break
            trimmed.append(turn)
            total += count
        return trimmed or turn_batch[:1]

    @staticmethod
    def _role_marker_in_text(text: str) -> Optional[str]:
        matches = re.findall(r"(?:^|\n|\s)(USER|ASSISTANT)\s*:", str(text or ""), flags=re.IGNORECASE)
        return matches[-1].lower() if matches else None

    @staticmethod
    def _sentence_speakers_for_turn(
        declared_speaker: str,
        turn_text: str,
        sentence_texts: List[str],
    ) -> List[str]:
        normalized_speaker = str(declared_speaker or "").strip().lower()
        if normalized_speaker not in {"user_assistant", "user-assistant", "user/assistant"}:
            return [declared_speaker] * len(sentence_texts)

        source = str(turn_text or "")
        assistant_match = re.search(r"(?:^|\n)\s*ASSISTANT\s*:", source, flags=re.IGNORECASE)
        if assistant_match is None:
            return [declared_speaker] * len(sentence_texts)

        assistant_boundary = assistant_match.start()
        cursor = 0
        roles: List[str] = []
        current_role = "user"
        for sentence_text in sentence_texts:
            text = str(sentence_text or "")
            start = source.find(text, cursor)
            if start < 0:
                start = source.find(text)
            if start >= 0:
                end = start + len(text)
                current_role = "assistant" if end > assistant_boundary else "user"
                cursor = max(cursor, end)
            else:
                marker_role = GraphMemory._role_marker_in_text(text)
                if marker_role:
                    current_role = marker_role
            roles.append(current_role)
        return roles

    def graph_stats(self) -> Dict[str, int]:
        return {
            "segments": len(self.segments),
            "sentences": len(self.sentences),
            "entities": len(self.entity_to_sentence),
            "entity_sentence_edges": sum(len(v) for v in self.entity_to_sentence.values()),
            "entity_segment_edges": sum(len(v) for v in self.entity_to_segment.values()),
        }

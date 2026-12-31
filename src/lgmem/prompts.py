"""Prompt text and rendering for LGMem's main benchmark configurations."""

import json
from typing import Sequence

ANSWER_SYSTEM_PROMPT = """You are a helpful expert assistant answering user questions from retrieved conversation memories.
Answer briefly and precisely using only the provided context. If the context is insufficient, say "Insufficient context".

When interpreting memories, use the timestamp to determine when an event happened, not when someone talked about it.
If memories contain conflicting information, prefer the most recent directly relevant memory.
Do not include reasoning or cite metadata in the final answer.
"""

ANSWER_LGMEM_LONGMEMEVAL_SYSTEM_PROMPT = (
    "You are a diligent memory question-answering agent. Use only the retrieved "
    "conversation evidence. Gather and verify all relevant information silently, "
    "then output only the final short answer."
)

SYSTEM_PROMPTS = {
    "lgmem_longmemeval": ANSWER_LGMEM_LONGMEMEVAL_SYSTEM_PROMPT,
    "beam_final_answer": ANSWER_SYSTEM_PROMPT,
    "default": ANSWER_SYSTEM_PROMPT,
}


def reflection_prompt(
    *,
    question: str,
    question_date_context: str,
    state_context: str,
    previous_queries: Sequence[str],
    evidence_context: str,
    structured_facts_enabled: bool,
    max_subqueries: int,
) -> str:
    structured_facts_schema = ""
    structured_facts_instruction = ""
    if structured_facts_enabled:
        structured_facts_instruction = (
            "For questions involving time, order, counts, lists, or totals, also populate structured_facts "
            "with atomic events/items/values. Use dates when available or inferable from evidence timestamps; "
            "leave date empty when no date is available.\n"
        )
        structured_facts_schema = (
            '  "structured_facts": [\n'
            '    {"date": "YYYY-MM-DD or empty", "event_or_item": "...", "value": "...", '
            '"evidence_indices": [1], "relevance": "direct|possible|background"}\n'
            "  ],\n"
        )
    return (
        "We are improving retrieval for a memory QA system.\n"
        "Your job is NOT to answer using outside knowledge. Inspect only the retrieved evidence.\n\n"
        f"Original question:\n{question}\n\n"
        f"{question_date_context}\n\n"
        f"Previous retrieval state:\n{state_context}\n\n"
        f"Previous retrieval queries:\n{json.dumps(list(previous_queries), ensure_ascii=False)}\n\n"
        f"Current retrieved evidence:\n{evidence_context}\n\n"
        "Decide whether the current evidence is sufficient to answer the original question. "
        "Update the retrieval state: summarize known facts, propose a draft answer if possible, "
        "and identify exactly what information is still missing. Be conservative when removing context: "
        "weak clues should be marked as possibly relevant, not irrelevant. Mark evidence as irrelevant only "
        "when it is clearly topic-only, generic advice, or not useful for answering the exact question. "
        "If evidence is insufficient, generate retrieval subqueries that can find missing memory facts. "
        "Subqueries should be search phrases for evidence retrieval, not final answers. "
        "Preserve concrete constraints from the original question, such as entities, object types, actions, "
        "dates, people, locations, and preference words. Avoid generic subqueries that drop the topic "
        "or only ask for the answer type. For count/list questions, split by counted actions or object types "
        "and include useful synonyms from the question. For count/list questions, known_facts should list "
        "atomic candidate items/events/people and their evidence indices.\n"
        f"{structured_facts_instruction}\n"
        "Return JSON with exactly these keys:\n"
        "{\n"
        '  "can_answer": true or false,\n'
        '  "confidence": number between 0 and 1,\n'
        '  "draft_answer": "current best short answer, or empty string",\n'
        '  "known_facts": [\n'
        '    {"fact": "...", "evidence_indices": [1], "answer_relevance": "direct|possible|background"}\n'
        "  ],\n"
        f"{structured_facts_schema}"
        '  "missing_information": ["..."],\n'
        '  "subqueries": ["..."],\n'
        '  "directly_relevant_evidence_indices": [1, 2],\n'
        '  "possibly_relevant_evidence_indices": [3],\n'
        '  "irrelevant_evidence_indices": [4],\n'
        '  "irrelevant_evidence_confidence": {"4": 0.95},\n'
        '  "rationale": "one short sentence"\n'
        "}\n"
        f"At most {max_subqueries} subqueries. "
        "Do not repeat previous retrieval queries."
    )


def filter_prompt(
    *,
    question: str,
    protected_indices: Sequence[int],
    evidence_context: str,
    target_k: int,
) -> str:
    return (
        "Filter retrieved memory evidence for final QA.\n"
        "Be conservative: keep weak but potentially useful clues. "
        "Never remove evidence that may contain a count item, preference, date, place, or user-stated fact relevant to the question.\n\n"
        f"Original question:\n{question}\n\n"
        f"Protected evidence indices that should be kept unless clearly impossible: "
        f"{json.dumps(list(protected_indices), ensure_ascii=False)}\n\n"
        f"Evidence:\n{evidence_context}\n\n"
        "\n"
        "Return JSON:\n"
        "{\n"
        '  "keep_evidence_indices": [1, 2, 3],\n'
        '  "remove_evidence_indices": [4],\n'
        '  "rationale": "one short sentence"\n'
        "}\n"
        f"Keep at most {target_k} evidence items unless more are clearly necessary."
    )


def answer_prompt(
    mode: str,
    *,
    question: str,
    question_date_block: str,
    context: str,
    temporal_prompt_applied: bool,
    time_notes: Sequence[str],
) -> str:
    if mode == "beam_final_answer":
        rules = [
            "Use only the retrieved evidence and timestamp metadata; do not use outside knowledge.",
            "Infer the required answer form from the question wording. Do not assume access to a category label.",
            "Return one final answer only. Do not include reasoning, citations, evidence IDs, or JSON.",
            "Be concise, but include all fields needed to make the answer complete under a BEAM-style rubric.",
            "If the requested information is not supported by the retrieved evidence, explicitly state which requested detail the conversation does not provide. Do not output a bare 'Insufficient context.' or 'I don’t know.'",
            "If the evidence establishes the surrounding topic but not the requested relation, reason, outcome, step, value, or other detail, briefly distinguish what is supported from what is missing; do not infer the missing detail.",
            "For unavailable-information questions, give a concise, question-specific absence statement grounded only in the question and retrieved evidence.",
            "For contradiction or conflict questions, explicitly state that the memories conflict, mention both conflicting statements, and say that confirmation is needed.",
            "For event-ordering questions, output the requested ordered events/items in order and preserve exact names and date clues when available.",
            "For information-extraction questions, output the exact value, name, date, item, or text span requested by the question.",
            "For knowledge-update or latest/current questions, compare old and updated values and answer with the latest directly supported value unless the question asks for the old value.",
            "For count, list, or multi-session questions, aggregate distinct matching facts across all evidence; include the count and a compact list of item names when that prevents ambiguity.",
            "For preference questions, answer with the supported preference or constraint profile, including likes, dislikes, avoid/heavy/lightweight constraints, and accepted options when relevant.",
            "For instruction-following questions, preserve the user-requested format, tool, style, or constraint exactly when evidence states it.",
            "For summarization questions, cover every requested dimension with a compact but complete answer; do not collapse multi-part summaries into a single vague phrase.",
            "For temporal questions, identify the relevant start and end events, use evidence dates or resolved timestamps, and answer in the requested unit.",
        ]
        if temporal_prompt_applied:
            rules.extend(
                [
                    "Use absolute dates written in the evidence as event dates.",
                    "Use conversation timestamps only to resolve relative dates or recency when the event text itself is relative.",
                    "For elapsed-time questions, compute the elapsed time between the exact events named in the question and include endpoints if useful.",
                ]
            )
        return (
            "Answer this BEAM-style memory QA item using the retrieved conversation evidence.\n"
            "The context may contain raw turns, supporting evidence, and a retrieval-state summary.\n\n"
            f"{question_date_block}"
            "# RETRIEVED EVIDENCE\n"
            f"{context}\n\n"
            "# QUESTION\n"
            f"{question}\n\n"
            "# RULES\n" + "\n".join(f"- {rule}" for rule in rules) + "\n\nFinal answer:"
        )

    if mode == "lgmem_longmemeval":
        rules = [
            "For yes/no or binary questions, output 'Yes', 'No', 'Likely yes', or 'Likely no'.",
            "For where/location/place questions, output a concrete and specific place name. If no exact name is mentioned, describe it briefly.",
            "For what/which questions, output one specific concrete item, event, subject, person, organization, place, or titled work directly asked for.",
            "For how many questions, output the number of tasks, objects, people, or events asked for; do not output the number of broad physical categories.",
            "For other questions, output only the minimal answer: a key phrase, entity, value, date, amount, or concise list.",
            "There may be multiple answers; synthesize all relevant retrieved evidence before answering.",
            "Write the answer with exact words or values from the evidence whenever possible.",
            "Do not include reasoning, explanations, citations, evidence IDs, or JSON.",
            "If the retrieved evidence is insufficient, answer exactly: Insufficient context.",
        ]
        if temporal_prompt_applied:
            rules.extend(
                [
                    "For temporal questions, use absolute dates in the evidence and timestamp metadata to compute the requested time difference.",
                    "For elapsed-time questions, compare the relevant event dates and answer in the unit requested by the question.",
                    "For current/latest/most recent questions, choose the newest directly relevant event or value.",
                ]
            )
        return (
            "You need to answer a question from retrieved memory evidence. "
            "Write a short answer with exact words from the event whenever possible.\n\n"
            f"{question_date_block}"
            "# RETRIEVED EVIDENCE\n"
            f"{context}\n\n"
            "# QUESTION\n"
            f"{question}\n\n"
            "Rules:\n" + "\n".join(f"- {rule}" for rule in rules) + "\n\nFinal answer:"
        )

    prompt_parts = []
    if time_notes:
        prompt_parts.append(
            "# TIME NORMALIZATION NOTES\n"
            + "\n".join(f"- {note}" for note in time_notes)
        )
    final_instruction = "Answer briefly and directly based only on the context."
    if temporal_prompt_applied:
        final_instruction += "\nFor temporal questions, use the absolute dates written in the context as event dates."
    prompt_parts.append(
        f"{question_date_block}"
        "# CONTEXT\n"
        f"{context}\n\n"
        "# QUESTION\n"
        f"{question}\n\n"
        f"{final_instruction}"
    )
    return "\n\n".join(prompt_parts)

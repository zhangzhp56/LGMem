"""Temporal queries and date normalization for dialogue evidence."""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

TEMPORAL_QUERY_PATTERNS = [
    r"\bwhen\b",
    r"\bwhat\s+(?:date|day|month|year|time)\b",
    r"\bwhich\s+(?:date|day|month|year)\b",
    r"\bhow\s+long\b",
    r"\bhow\s+many\s+(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b",
    r"\b(?:time|days?|weeks?|months?|years?)\s+(?:passed|elapsed|between)\b",
    r"\bbetween\b.+\b(?:time|date|day|days|week|weeks|month|months|year|years)\b",
    r"\bfrom\b.+\bto\b.+\b(?:time|date|day|days|week|weeks|month|months|year|years)\b",
    r"\bsince\b",
    r"\buntil\b",
    r"\bbefore\b",
    r"\bafter\b",
    r"\btoday\b",
    r"\byesterday\b",
    r"\btomorrow\b",
    r"\blast\s+(?:time|day|week|month|year|night|weekend)\b",
    r"\bnext\s+(?:day|week|month|year|weekend)\b",
    r"\bcurrent(?:ly)?\b",
    r"\blatest\b",
    r"\bmost\s+recent\b",
    r"\brecently\b",
]


STRUCTURED_FACT_QUERY_PATTERNS = [
    *TEMPORAL_QUERY_PATTERNS,
    r"\border\b",
    r"\bchronolog(?:y|ical|ically)\b",
    r"\bearliest\b",
    r"\bfirst\b",
    r"\blast\b",
    r"\bsequence\b",
    r"\bhow\s+many\b",
    r"\bcount\b",
    r"\btotal\b",
    r"\blist\b",
]


NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


MONTH_NAMES = {name.lower(): index for index, name in enumerate(calendar.month_name) if name}
MONTH_NAMES.update({name.lower(): index for index, name in enumerate(calendar.month_abbr) if name})


def is_temporal_query(question: str, extra_keywords: Optional[Sequence[str]] = None) -> bool:
    """Return whether a question contains an explicit temporal cue.

    This is intentionally a positive-only detector: it does not try to exclude
    money/count questions. Time normalization only annotates retrieved context
    and does not alter retrieval scores or compute the final answer.
    """

    text = re.sub(r"\s+", " ", str(question or "")).strip().lower()
    if not text:
        return False
    for pattern in TEMPORAL_QUERY_PATTERNS:
        if re.search(pattern, text):
            return True
    for keyword in extra_keywords or []:
        keyword = str(keyword or "").strip().lower()
        if keyword and re.search(rf"\b{re.escape(keyword)}\b", text):
            return True
    return False


def needs_structured_fact_summary(question: str) -> bool:
    text = re.sub(r"\s+", " ", str(question or "")).strip().lower()
    if not text:
        return False
    return any(re.search(pattern, text) for pattern in STRUCTURED_FACT_QUERY_PATTERNS)


def parse_memory_date(timestamp: str) -> Optional[date]:
    text = str(timestamp or "")
    match = re.search(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return None

    match = re.search(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?"
        r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?\b",
        text,
        flags=re.IGNORECASE,
    )
    if match and match.group(3):
        month_key = match.group(1).lower()
        month = MONTH_NAMES.get(month_key[:3], MONTH_NAMES.get(month_key))
        if month:
            try:
                return date(int(match.group(3)), month, int(match.group(2)))
            except ValueError:
                return None
    return None


def normalize_question_date(value: Any) -> str:
    parsed = parse_memory_date(str(value or ""))
    return parsed.isoformat() if parsed is not None else ""


def shift_months(anchor: date, months: int) -> date:
    month_index = anchor.month - 1 + months
    year = anchor.year + month_index // 12
    month = month_index % 12 + 1
    day = min(anchor.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def shift_years(anchor: date, years: int) -> date:
    try:
        return anchor.replace(year=anchor.year + years)
    except ValueError:
        return anchor.replace(year=anchor.year + years, day=28)


def parse_small_number(text: str) -> Optional[int]:
    normalized = str(text or "").strip().lower()
    if normalized.isdigit():
        return int(normalized)
    return NUMBER_WORDS.get(normalized)


def normalize_relative_time_expressions(text: str, anchor: date) -> List[Dict[str, str]]:
    normalized_text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized_text:
        return []

    rows: List[Dict[str, str]] = []
    seen: set[Tuple[str, str]] = set()

    def add(expression: str, normalized_date: date) -> None:
        expr = re.sub(r"\s+", " ", expression).strip()
        key = (expr.lower(), normalized_date.isoformat())
        if not expr or key in seen:
            return
        seen.add(key)
        rows.append(
            {
                "expression": expr,
                "normalized_date": normalized_date.isoformat(),
                "anchor_date": anchor.isoformat(),
            }
        )

    for match in re.finditer(r"\b(today|yesterday|tomorrow)\b", normalized_text, flags=re.IGNORECASE):
        word = match.group(1).lower()
        if word == "today":
            add(match.group(0), anchor)
        elif word == "yesterday":
            add(match.group(0), anchor - timedelta(days=1))
        else:
            add(match.group(0), anchor + timedelta(days=1))

    ago_pattern = re.compile(
        r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
        r"(day|week|month|year)s?\s+ago\b",
        flags=re.IGNORECASE,
    )
    for match in ago_pattern.finditer(normalized_text):
        amount = parse_small_number(match.group(1))
        unit = match.group(2).lower()
        if amount is None:
            continue
        if unit == "day":
            target = anchor - timedelta(days=amount)
        elif unit == "week":
            target = anchor - timedelta(weeks=amount)
        elif unit == "month":
            target = shift_months(anchor, -amount)
        else:
            target = shift_years(anchor, -amount)
        add(match.group(0), target)

    for match in re.finditer(r"\blast\s+(day|week|month|year)\b", normalized_text, flags=re.IGNORECASE):
        unit = match.group(1).lower()
        if unit == "day":
            target = anchor - timedelta(days=1)
        elif unit == "week":
            target = anchor - timedelta(weeks=1)
        elif unit == "month":
            target = shift_months(anchor, -1)
        else:
            target = shift_years(anchor, -1)
        add(match.group(0), target)

    month_day_pattern = re.compile(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?"
        r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?\b",
        flags=re.IGNORECASE,
    )
    for match in month_day_pattern.finditer(normalized_text):
        month_key = match.group(1).lower()
        month = MONTH_NAMES.get(month_key[:3], MONTH_NAMES.get(month_key))
        if not month:
            continue
        year = int(match.group(3)) if match.group(3) else anchor.year
        try:
            add(match.group(0), date(year, month, int(match.group(2))))
        except ValueError:
            continue

    return rows


def inline_rewrite_relative_time_expressions(text: str, anchor: date) -> Tuple[str, List[Dict[str, str]]]:
    original = str(text or "")
    if not original.strip():
        return original, []

    matches: List[Dict[str, Any]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < int(row["end"]) and int(row["start"]) < end for row in matches)

    def add(match: Any, normalized_date: date, *, approximate: bool = False) -> None:
        start, end = match.span()
        if overlaps(start, end):
            return
        expression = match.group(0)
        normalized = normalized_date.isoformat()
        label = f"about {normalized}" if approximate else normalized
        matches.append(
            {
                "start": start,
                "end": end,
                "expression": expression,
                "normalized_date": normalized,
                "anchor_date": anchor.isoformat(),
                "approximate": approximate,
                "replacement": f"{expression} [{label}]",
            }
        )

    ago_pattern = re.compile(
        r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
        r"(day|week|month|year)s?\s+ago\b",
        flags=re.IGNORECASE,
    )
    for match in ago_pattern.finditer(original):
        amount = parse_small_number(match.group(1))
        unit = match.group(2).lower()
        if amount is None:
            continue
        if unit == "day":
            target = anchor - timedelta(days=amount)
            approximate = False
        elif unit == "week":
            target = anchor - timedelta(weeks=amount)
            approximate = False
        elif unit == "month":
            target = shift_months(anchor, -amount)
            approximate = True
        else:
            target = shift_years(anchor, -amount)
            approximate = True
        add(match, target, approximate=approximate)

    for match in re.finditer(r"\b(today|yesterday|tomorrow)\b", original, flags=re.IGNORECASE):
        word = match.group(1).lower()
        if word == "today":
            add(match, anchor)
        elif word == "yesterday":
            add(match, anchor - timedelta(days=1))
        else:
            add(match, anchor + timedelta(days=1))

    for match in re.finditer(r"\blast\s+(day|week|month|year)\b", original, flags=re.IGNORECASE):
        unit = match.group(1).lower()
        if unit == "day":
            target = anchor - timedelta(days=1)
            approximate = False
        elif unit == "week":
            target = anchor - timedelta(weeks=1)
            approximate = False
        elif unit == "month":
            target = shift_months(anchor, -1)
            approximate = True
        else:
            target = shift_years(anchor, -1)
            approximate = True
        add(match, target, approximate=approximate)

    month_day_pattern = re.compile(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?"
        r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?\b",
        flags=re.IGNORECASE,
    )
    for match in month_day_pattern.finditer(original):
        month_key = match.group(1).lower()
        month = MONTH_NAMES.get(month_key[:3], MONTH_NAMES.get(month_key))
        if not month:
            continue
        year = int(match.group(3)) if match.group(3) else anchor.year
        try:
            add(match, date(year, month, int(match.group(2))))
        except ValueError:
            continue

    if not matches:
        return original, []

    matches.sort(key=lambda row: int(row["start"]))
    rewritten_parts: List[str] = []
    cursor = 0
    for row in matches:
        start = int(row["start"])
        end = int(row["end"])
        rewritten_parts.append(original[cursor:start])
        rewritten_parts.append(str(row["replacement"]))
        cursor = end
    rewritten_parts.append(original[cursor:])

    rows = [
        {
            "expression": str(row["expression"]),
            "normalized_date": str(row["normalized_date"]),
            "anchor_date": str(row["anchor_date"]),
            "approximate": bool(row["approximate"]),
            "replacement": str(row["replacement"]),
        }
        for row in matches
    ]
    return "".join(rewritten_parts), rows


def direct_replace_relative_time_expressions(text: str, anchor: date) -> Tuple[str, List[Dict[str, str]]]:
    original = str(text or "")
    if not original.strip():
        return original, []

    matches: List[Dict[str, Any]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < int(row["end"]) and int(row["start"]) < end for row in matches)

    def add(match: Any, normalized_date: date, *, approximate: bool = False, prefix: str = "on") -> None:
        start, end = match.span()
        if overlaps(start, end):
            return
        expression = match.group(0)
        normalized = normalized_date.isoformat()
        if approximate:
            replacement = f"around {normalized}"
        elif prefix:
            replacement = f"{prefix} {normalized}"
        else:
            replacement = normalized
        matches.append(
            {
                "start": start,
                "end": end,
                "expression": expression,
                "normalized_date": normalized,
                "anchor_date": anchor.isoformat(),
                "approximate": approximate,
                "replacement": replacement,
            }
        )

    ago_pattern = re.compile(
        r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
        r"(day|week|month|year)s?\s+ago\b",
        flags=re.IGNORECASE,
    )
    for match in ago_pattern.finditer(original):
        amount = parse_small_number(match.group(1))
        unit = match.group(2).lower()
        if amount is None:
            continue
        if unit == "day":
            add(match, anchor - timedelta(days=amount))
        elif unit == "week":
            add(match, anchor - timedelta(weeks=amount))
        elif unit == "month":
            add(match, shift_months(anchor, -amount), approximate=True)
        else:
            add(match, shift_years(anchor, -amount), approximate=True)

    for match in re.finditer(r"\b(today|yesterday|tomorrow)\b", original, flags=re.IGNORECASE):
        word = match.group(1).lower()
        if word == "today":
            add(match, anchor)
        elif word == "yesterday":
            add(match, anchor - timedelta(days=1))
        else:
            add(match, anchor + timedelta(days=1))

    for match in re.finditer(r"\blast\s+(day|week|month|year)\b", original, flags=re.IGNORECASE):
        unit = match.group(1).lower()
        if unit == "day":
            add(match, anchor - timedelta(days=1))
        elif unit == "week":
            add(match, anchor - timedelta(weeks=1), approximate=True)
        elif unit == "month":
            add(match, shift_months(anchor, -1), approximate=True)
        else:
            add(match, shift_years(anchor, -1), approximate=True)

    month_day_pattern = re.compile(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?"
        r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?\b",
        flags=re.IGNORECASE,
    )
    for match in month_day_pattern.finditer(original):
        month_key = match.group(1).lower()
        month = MONTH_NAMES.get(month_key[:3], MONTH_NAMES.get(month_key))
        if not month:
            continue
        year = int(match.group(3)) if match.group(3) else anchor.year
        try:
            add(match, date(year, month, int(match.group(2))), prefix="")
        except ValueError:
            continue

    if not matches:
        return original, []

    matches.sort(key=lambda row: int(row["start"]))
    rewritten_parts: List[str] = []
    cursor = 0
    for row in matches:
        start = int(row["start"])
        end = int(row["end"])
        rewritten_parts.append(original[cursor:start])
        rewritten_parts.append(str(row["replacement"]))
        cursor = end
    rewritten_parts.append(original[cursor:])

    rows = [
        {
            "expression": str(row["expression"]),
            "normalized_date": str(row["normalized_date"]),
            "anchor_date": str(row["anchor_date"]),
            "approximate": bool(row["approximate"]),
            "replacement": str(row["replacement"]),
        }
        for row in matches
    ]
    return "".join(rewritten_parts), rows

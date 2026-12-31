"""Token F1 for LongMemEval and exported predictions."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def normalize_tokens(text: Any) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", str(text or "").lower())


def token_f1(prediction: Any, gold: Any) -> float:
    pred_tokens = normalize_tokens(prediction)
    gold_tokens = normalize_tokens(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    overlap = sum((pred_counts & gold_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: Any, gold: Any) -> int:
    norm_pred = " ".join(normalize_tokens(prediction))
    norm_gold = " ".join(normalize_tokens(gold))
    return int(bool(norm_gold) and norm_pred == norm_gold)


def score(path: Path) -> dict:
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            gold = (
                row["gold_answer"] if "gold_answer" in row else row["reference_answer"]
            )
            groups[row["category"]].append(token_f1(row["prediction"], gold))
    values = [x for v in groups.values() for x in v]
    if not values:
        raise ValueError("No predictions to score")
    return {
        "questions": len(values),
        "mean_token_f1": mean(values),
        "by_category": {cat: mean(v) for cat, v in sorted(groups.items())},
    }

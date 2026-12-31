"""Summarize one LGMem run from its provider usage log."""

import argparse
import json
from pathlib import Path


def summarize(path):
    phases = {
        "memory_build": "memory_construction",
        "retrieve_reflect": "retrieval_and_reasoning",
        "answer": "answer_generation",
        "judge": "evaluation",
    }
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    out = {name: dict(calls=0, **dict.fromkeys(keys, 0)) for name in phases.values()}
    seen = set()
    with path.open() as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            phase = row["phase"]
            if phase not in phases:
                raise ValueError(f"Unknown phase at line {n}: {phase}")
            if row.get("call_id"):
                if row["call_id"] in seen:
                    continue
                seen.add(row["call_id"])
            if not row["has_usage"] or any(row.get(k) is None for k in keys):
                raise ValueError(f"Missing usage at line {n}")
            if row["prompt_tokens"] + row["completion_tokens"] != row["total_tokens"]:
                raise ValueError(f"Inconsistent token counts at line {n}")
            group = out[phases[phase]]
            group["calls"] += 1
            for k in keys:
                group[k] += row[k]

    def add(left, right):
        return {k: left[k] + right[k] for k in left}

    out["paper_reported_total"] = add(
        out["memory_construction"], out["retrieval_and_reasoning"]
    )
    out["including_answers"] = add(
        out["paper_reported_total"], out["answer_generation"]
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    print(json.dumps(summarize(p.parse_args().log), indent=2))

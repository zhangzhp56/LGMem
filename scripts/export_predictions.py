#!/usr/bin/env python3
"""Export LGMem answers for a benchmark judge."""

import argparse
import json
from pathlib import Path

from lgmem.evaluation.predictions import ExportOptions, export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = parser.add_subparsers(dest="benchmark", required=True)
    for name in ("longmemeval", "beam"):
        command = datasets.add_parser(name)
        beam = name == "beam"
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output-jsonl", type=Path, required=True)
        command.add_argument("--summary-json", type=Path)
        command.add_argument("--method", default=ExportOptions.method)
        command.add_argument("--gen-model", help="Override the model recorded in resolved_config.yaml.")
        command.add_argument("--max-evidence-items", type=int, default=ExportOptions.max_evidence_items)
        command.add_argument("--max-evidence-chars", type=int, default=ExportOptions.max_evidence_chars)
        command.add_argument("--protocol")
        command.add_argument("--answer-prompt-id")
        command.add_argument("--judge-prompt-id")
        if beam:
            command.add_argument(
                "--data", "--dataset", dest="dataset", type=Path, required=True, help="Prepared BEAM JSON with rubrics."
            )
            command.add_argument("--chat-size", "--beam-size", type=str.upper, choices=["100K", "500K", "1M"], default="100K")
            command.add_argument("--dataset-name")
        else:
            command.add_argument("--dataset-name", "--dataset", dest="dataset_name")
    options = ExportOptions(**vars(parser.parse_args()))
    print(json.dumps(export(options), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

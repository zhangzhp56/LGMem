"""Evaluate an LGMem run or previously exported predictions."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from lgmem.evaluation import beam, beam_setup, longmemeval, metrics, predictions


def prepare_evaluation(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    is_beam = args.command == "beam"
    profile = args.command
    if is_beam:
        size = args.chat_size.lower()
        if args.dataset and args.dataset != f"beam{size}":
            parser.error("--dataset-name must match --chat-size")
        args.dataset = f"beam{size}"
        profile = f"beam_{size}"
        if args.input_jsonl and args.data:
            parser.error("--data is only used when exporting a generation result")

    source = args.input_jsonl or args.input or Path("outputs") / profile / "result.json"
    if not source.is_file():
        parser.error(f"Missing {source}. Run generation first or provide --input or --input-jsonl.")
    out = args.output_dir = args.output_dir or source.parent
    if not is_beam:
        args.output_jsonl = args.output_jsonl or out / "judge_results.jsonl"
        args.summary_json = args.summary_json or out / "judge_summary.json"

    if args.input_jsonl:
        return

    args.input_jsonl = out / "predictions.jsonl"
    options = predictions.ExportOptions(
        benchmark=args.command,
        input=source,
        output_jsonl=args.input_jsonl,
        summary_json=out / "predictions_summary.json",
        method=args.method if is_beam else "lgmem",
        chat_size=args.chat_size if is_beam else "100K",
        dataset=args.data if is_beam else None,
        judge_prompt_id=None if is_beam else args.judge_prompt_id,
    )
    paths = [source, args.input_jsonl, options.summary_json]
    if is_beam:
        if not options.dataset.is_file():
            parser.error(f"Missing {options.dataset}. Pass --data with the prepared BEAM JSON.")
        paths.append(options.dataset)
        paths.extend(
            out / name
            for name in (
                "judge_results.jsonl",
                "judge_summary.json",
                "official_results_summary.json",
                "report.md",
            )
        )
        if any((out / "official_results").resolve() in path.resolve().parents for path in paths):
            parser.error("Use --output-dir outside the BEAM input directory.")
    else:
        checkpoint = args.checkpoint_json or args.summary_json.with_suffix(".checkpoint.json")
        paths.extend([args.prompt_file, args.output_jsonl, args.summary_json, checkpoint])
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("Generation, export and evaluation files must have distinct paths.")
    summary = predictions.export(options)
    print(f"Exported {summary['count']} predictions to {args.input_jsonl}", flush=True)


def main():
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, module in (("longmemeval", longmemeval), ("beam", beam), ("setup-beam", beam_setup)):
        command = commands.add_parser(name, help=module.__doc__)
        if name != "setup-beam":
            inputs = command.add_mutually_exclusive_group()
            inputs.add_argument(
                "--input", type=Path, help="Generation result (default: the benchmark's result.json)."
            )
            inputs.add_argument("--input-jsonl", type=Path, help="Use exported predictions and skip export.")
            command.add_argument(
                "--output-dir", type=Path, help="Save outputs here (default: input directory)."
            )
        module.add_arguments(command)
        command.set_defaults(handler=module.execute)
    f1 = commands.add_parser("f1", help="Compute token F1 on an exported JSONL file.")
    f1.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.command == "f1":
        print(json.dumps(metrics.score(args.input), indent=2))
        return
    if args.command in ("longmemeval", "beam"):
        prepare_evaluation(args, parser)
    args.handler(args)


if __name__ == "__main__":
    main()

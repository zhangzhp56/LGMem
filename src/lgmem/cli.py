"""Command-line entry point for the released LGMem benchmark pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from .config import load_config, resolve_runtime_config
from .runner import run_lgmem

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
if not CONFIG_DIR.is_dir():
    CONFIG_DIR = Path.cwd() / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "longmemeval.yaml"


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run LGMem on a prepared benchmark dataset.")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--config", type=Path, help="YAML configuration (default: configs/longmemeval.yaml).")
    preset.add_argument(
        "--chat-size", "--beam-size", dest="beam_size", type=str.upper, choices=("100K", "500K", "1M"),
        help="Use the corresponding BEAM configuration, including its data and output paths.",
    )
    parser.add_argument("--model", type=str.strip, help="Generator name, overriding MODEL_NAME and YAML.")
    parser.add_argument("--data", type=Path, help="Prepared dataset JSON file.")
    parser.add_argument("--output", type=Path, help="Result JSON file. Logs go in the same directory.")
    parser.add_argument("--limit", type=int, default=0, help="Run the first N histories (0 uses the configured range).")
    args = parser.parse_args()
    if args.model == "":
        parser.error("--model requires a non-empty model name")
    if args.limit < 0:
        parser.error("--limit cannot be negative")

    config_path = args.config or DEFAULT_CONFIG
    if args.beam_size:
        config_path = CONFIG_DIR / f"beam_{args.beam_size.lower()}.yaml"
    config_path = config_path.resolve()
    config = resolve_runtime_config(
        load_config(config_path),
        model=args.model,
        dataset_path=args.data,
        output_path=args.output,
        limit=args.limit,
    )
    output_path = Path(str(config.get("output_path", "")))
    if not output_path.is_absolute():
        output_path = (config_path.parent / output_path).resolve()
    config["output_path"] = str(output_path)
    config.setdefault("token_file", str(output_path.with_name("token_tracker.json")))
    log_path = Path(os.getenv("LGMEM_TOKEN_LOG_PATH") or output_path.with_name("token_usage.jsonl"))
    config["token_log_path"] = str(log_path.resolve())

    run_lgmem(config=config, config_path=str(config_path), save_config=True)


if __name__ == "__main__":
    main()

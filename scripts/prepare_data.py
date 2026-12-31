"""Convert an official benchmark to LGMem dialogue histories."""

import argparse
from pathlib import Path

from lgmem.evaluation import prepare_beam, prepare_longmemeval


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = parser.add_subparsers(dest="benchmark", required=True)
    for name, module in (("longmemeval", prepare_longmemeval), ("beam", prepare_beam)):
        command = datasets.add_parser(name, help=module.__doc__.splitlines()[0])
        module.add_arguments(command)
        command.set_defaults(handler=module.execute)
        if name == "longmemeval":
            command.set_defaults(
                output_dataset=data / "longmemeval_s.json", output_stats=data / "longmemeval_s_stats.json"
            )
        else:
            command.set_defaults(beam_root=root / "external" / "BEAM")
    args = parser.parse_args()
    if args.benchmark == "beam":
        stem = f"beam_{args.chat_size.lower()}"
        args.output_dataset = args.output_dataset or data / f"{stem}.json"
        args.output_stats = args.output_stats or data / f"{stem}_stats.json"
    args.handler(args)


if __name__ == "__main__":
    main()
